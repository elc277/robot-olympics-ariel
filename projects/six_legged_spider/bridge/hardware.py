"""The real driver: PCA9685 servo boards, LSM6DS33 IMU, and optional battery / potentiometer
reads, over I2C and SPI. smbus2 and spidev are imported lazily, inside the classes that
need them, so everything else runs anywhere and the tests run it against ``bridge.fake_hw``.

NOTHING HERE HAS RUN ON THE ROBOT. It is tested against fake chips, written from the
datasheets (NXP PCA9685 Rev. 4, ST LSM6DS33 DocID027423 Rev 4) and robohatlib's main
branch, commit 5203a65 (read 31 Oct). The robot's lid says "FLASHED V.1.2.3", which may
differ. Every line marked (assumption) is something the lab must verify.

What differs from robohatlib, on purpose
----------------------------------------
- One write per tick. ``PCA9685.set_on_time_all_channels`` has its ``i2c_write_bytes``
  inside the channel loop: 16 growing writes, 576 bytes, 13-52 ms. Here: one burst from the
  lowest to the highest channel in use (12 consecutive channels = 50 bytes on the wire).
  The chip's outputs change on the STOP (MODE2 OCH = 0), so all servos change together.
- No read-modify-write of the mode registers. The library's ``PCA9685.__read`` writes
  ``bytes([0x00, reg])``, which also stores ``reg`` in MODE1 on every read. Its end state,
  by arithmetic on the code: MODE1 = 0x20 (AI), MODE2 = 0x14 or 0x15, PRE_SCALE = 121, ALLCALL off.
  Here the same state is written directly, MODE2 = 0x14 (0x15 sets OUTNE, which only
  matters if the board drives /OE, (assumption) it does not).
- 1 ms between clearing SLEEP and the next register access (datasheet: 500 us; the library
  writes RESTART straight away).

What is kept, unverified
------------------------
MODE2 INVRT = 1 and OUTDRV = 1, ON = 0, OFF = 4095 - int(us / tick), tick = 1e6 / 50 / 4095
us, exactly the library's arithmetic. By the datasheet the LED is "on" (pin LOW under
INVRT) from count 0 to OFF, then the pin is HIGH until 4096: a positive pulse of ticks + 1
counts at the end of the period. (assumption) the board passes the pin to the servo
uninverted: the library's numbers only make a 500-2500 us pulse if it does. A generic
PCA9685 driver would send wrong pulses here.

The stop state follows from that. Under INVRT, "full OFF" means pin HIGH: a constant level
on the signal line, not "no signal". So the stop first asserts MODE2 (a chip another driver
left with INVRT = 0 would read full ON as pin HIGH), then writes full ON (ALL_LED_ON_H bit
4), which is pin LOW, then clears full OFF (it takes precedence), waits one PWM period, then
sets SLEEP. The wait is there because the pulse sits at the end of the period, pin HIGH 2.5-
12.5 % of the time, and the datasheet (Rev. 4, MODE1 note 4) says outputs cannot change with
the oscillator off: whether a sleep landing mid-pulse can freeze the line HIGH is not stated,
(assumption) it could, and a period costs nothing in a stop. What a DSS-M15 does on a line
held low is (assumption: it goes limp): the lab must see it (lab README).

Servo power: nothing here enables it
------------------------------------
Read closely, the library does not switch the servo rail by name: pins 0-3 of each
assembly's MCP23008 are INPUTS it reads as the four DC/DC converters' "power good", and the
only pin writes it exposes are the public ``set_io_expander_output`` on user pins 4-6. So
(inference from the code, no more) the rail is on when the power board is on; hardware.dox
also has the power board feeding the assemblies. What keeps this an inference: the library's
init also turns GP4-GP7 from inputs into outputs driven LOW (IODIR = 0x0F below). GP7 is not
user-available and its function is unknown, so "servos move without that init" has never been
shown. Therefore:

- ``ExpanderMonitor`` only READS the expander and reports the bits (``lab check``). Without
  the library's pull-ups (GPPU = 0) those inputs may float (assumption), so the bits prove
  nothing either way until someone has set the chip up.
- ``Robohat`` is never instantiated: it starts ``PowerManagement``, which runs ``sudo
  shutdown -h now`` when the filtered battery reading is under 11.24 V or GPIO 27 falls, on
  thresholds written for 3S while every photographed pack is 2S, 4S or 1S. It would also
  claim GPIOs and share the I2C bus from threads.
- The fallback if no servo moves in ``lab identify``, WHATEVER the power-good bits read:
  ``"expander_init": true`` in robot.json repeats the library's MCP23008 writes
  (``library_expander_init``), no more.

The cost: no software low-battery shutdown. The power board's own cut-off (hardware.dox, 2 %
capacity) stays. The battery is logged and ``battery_min_volts`` can stop a run.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Protocol

import numpy as np

from bridge.gait import JOINT_NAMES, NUM_JOINTS
from bridge.imu import (
    CTRL1_XL,
    CTRL2_G,
    CTRL3_C,
    OUTPUT_BYTES,
    OUTX_L_G,
    WHO_AM_I,
    WHO_AM_I_LSM6DS33,
    WHO_AM_I_LSM6DSO,
    ImuScale,
    scale_from_registers,
)
from bridge.mapping import RobotMap

PWM_HZ = 50
# The chip's nominal internal clock (assumption). Every pulse's real width follows the real
# clock, so every joint swing does; trim cannot fix a scale. `lab sine` cannot see it: its
# potentiometer line absorbs a scale. `lab scale` (protractor) or a scope on the line can.
OSCILLATOR_HZ = 25_000_000

# PCA9685 registers and bits (datasheet tables 4-8).
MODE1 = 0x00
MODE2 = 0x01
LED0_ON_L = 0x06
ALL_LED_ON_L = 0xFA
ALL_LED_ON_H = 0xFB
ALL_LED_OFF_H = 0xFD
PRE_SCALE = 0xFE
MODE1_RESTART = 0x80
MODE1_AI = 0x20
MODE1_SLEEP = 0x10
MODE2_INVRT = 0x10
MODE2_OUTDRV = 0x04
LED_FULL = 0x10  # bit 4 of an _ON_H or _OFF_H register
CHANNEL_PIN_LOW = bytes([0x00, LED_FULL, 0x00, 0x00])  # full ON under INVRT: pin LOW, no pulses
WAKE_SETTLE_S = 0.001  # datasheet: 500 us max for the oscillator
STOP_SETTLE_S = 0.025  # pins low, then more than one 20 ms PWM period, then sleep
CHANNELS = 16

# LSM6DS33 settings: the register values of robohatlib's init (they select +-16 g and
# +-1000 dps, whatever its comments say), plus block data update so a burst cannot mix samples.
CTRL1_XL_VALUE = 0b10000100  # 1.66 kHz, +-16 g, 400 Hz filter
CTRL2_G_VALUE = 0b10001000  # 1.66 kHz, +-1000 dps
CTRL3_C_VALUE = 0x44  # BDU + IF_INC; the library writes 0x04, without BDU
IMU_SETTLE_S = 1.0  # the library's pause after clearing the control registers

# MAX11607 on the top board (bus 5, 0x34), battery on channel 3 (robohatlib: TopboardADC,
# MAX11607, RobohatConfig). Unverified.
BATTERY_ADC_ADDRESS = 0x34
BATTERY_ADC_CHANNEL = 3
BATTERY_ADC_REF_V = 3.3
BATTERY_ADC_COUNTS = 1024
BATTERY_FORMULA_A = 4.85533606358714
BATTERY_FORMULA_B = -0.512839675475041

WRITE_TRIES = 2  # one glitch on a noisy bus survives; a second in a row stops the robot
STOP_TRIES = 3


class HardwareError(RuntimeError):
    """The hardware is not what the configuration says: nothing may move."""


class I2cBus(Protocol):
    """One I2C bus; ``Smbus2Bus`` on the Pi, ``fake_hw.FakeBus`` in tests and ``--fake``."""

    def write(self, address: int, data: bytes) -> None: ...

    def read(self, address: int, count: int) -> bytes: ...

    def read_reg(self, address: int, register: int, count: int) -> bytes: ...

    def close(self) -> None: ...


class Smbus2Bus:
    """I2C through smbus2's ``i2c_rdwr``: a long write stays one transaction (SMBus block
    calls stop at 32 bytes), and a register read uses a repeated start."""

    def __init__(self, number: int) -> None:
        try:
            from smbus2 import SMBus, i2c_msg  # noqa: PLC0415 - only the robot has it
        except ImportError as error:
            msg = "smbus2 is not installed: see bridge/README.md (copy the wheel to the Pi)"
            raise HardwareError(msg) from error
        self._message = i2c_msg
        self._bus = SMBus(number)

    def write(self, address: int, data: bytes) -> None:
        self._bus.i2c_rdwr(self._message.write(address, bytes(data)))

    def read(self, address: int, count: int) -> bytes:
        message = self._message.read(address, count)
        self._bus.i2c_rdwr(message)
        return bytes(list(message))

    def read_reg(self, address: int, register: int, count: int) -> bytes:
        select = self._message.write(address, [register])
        message = self._message.read(address, count)
        self._bus.i2c_rdwr(select, message)
        return bytes(list(message))

    def close(self) -> None:
        self._bus.close()


def i2c_scan(bus: I2cBus) -> list[int]:
    """Addresses that acknowledge a one-byte read (the method of robohatlib's I2CHandler.scan)."""
    found = []
    for address in range(0x08, 0x78):
        try:
            bus.read(address, 1)
        except OSError:
            continue
        found.append(address)
    return found


def i2c_seconds(on_the_wire_bytes: int, bus_hz: float) -> float:
    """Time on the bus: 9 bits per byte, addresses counted in the bytes; start/stop ignored."""
    return on_the_wire_bytes * 9 / bus_hz


def pulse_to_off_ticks(pulse_us: float) -> int:
    """LEDn_OFF for a pulse width: robohatlib's ``__convert_time_us_to_tick`` and off =
    4095 - ticks. At the pin that is ticks + 1 counts of the chip's real tick."""
    time_per_tick = (1.0 / PWM_HZ) / 4095.0 * 1_000_000
    ticks = int(pulse_us / time_per_tick)
    if not 0 < ticks < 4095:
        msg = f"pulse {pulse_us!r} us is outside what the PWM can make"
        raise ValueError(msg)
    return 4095 - ticks


def prescale_value() -> int:
    """Datasheet equation 1 (= the library's floor(x + 0.5) arithmetic): 121 at 50 Hz."""
    return math.floor(OSCILLATOR_HZ / 4096.0 / PWM_HZ - 1 + 0.5)


class Pca9685:
    """One servo board's PWM chip."""

    def __init__(self, bus: I2cBus, address: int, sleep: Callable[[float], None] = time.sleep) -> None:
        self.bus, self.address = bus, address
        self._sleep = sleep

    def _write(self, data: bytes) -> None:
        for attempt in range(WRITE_TRIES):
            try:
                self.bus.write(self.address, data)
            except OSError:
                if attempt == WRITE_TRIES - 1:
                    raise
            else:
                return

    def read_state(self) -> dict[str, int]:
        """MODE1, MODE2, PRE_SCALE, reading only (the library's read would write MODE1)."""
        return {"MODE1": self.bus.read_reg(self.address, MODE1, 1)[0],
                "MODE2": self.bus.read_reg(self.address, MODE2, 1)[0],
                "PRE_SCALE": self.bus.read_reg(self.address, PRE_SCALE, 1)[0]}

    def init_asleep(self) -> None:
        """50 Hz, every pin LOW, oscillator off: no servo sees a pulse. On a chip fresh from
        power-on (INVRT = 0) a pin may read HIGH between the last two LED / MODE2 writes,
        about 100 us, with the oscillator off: by the datasheet outputs do not change then,
        and it would be too short to be a pulse anyway (assumption)."""
        self._write(bytes([MODE1, MODE1_AI | MODE1_SLEEP]))
        self._write(bytes([ALL_LED_ON_H, LED_FULL]))
        self._write(bytes([ALL_LED_OFF_H, 0x00]))
        self._write(bytes([MODE2, MODE2_INVRT | MODE2_OUTDRV]))
        self._write(bytes([PRE_SCALE, prescale_value()]))

    @staticmethod
    def _channel_register(channel: int) -> int:
        """LEDn_ON_L. Past channel 15 the same arithmetic reaches reserved registers and, at
        61, ALL_LED: a typo would drive all 16 outputs."""
        if not 0 <= channel < CHANNELS:
            msg = f"a PCA9685 has channels 0-{CHANNELS - 1}, got {channel!r}"
            raise ValueError(msg)
        return LED0_ON_L + 4 * channel

    def burst_bytes(self, pulses: Mapping[int, float]) -> bytes:
        """The one write of a tick: the register address and 4 bytes per channel, lowest to
        highest channel in use; a channel in between with no pulse stays pin LOW."""
        channels = sorted(pulses)
        data = bytearray([self._channel_register(channels[0])])
        self._channel_register(channels[-1])
        for channel in range(channels[0], channels[-1] + 1):
            if channel in pulses:
                off = pulse_to_off_ticks(pulses[channel])
                data += bytes([0x00, 0x00, off & 0xFF, off >> 8])
            else:
                data += CHANNEL_PIN_LOW
        return bytes(data)

    def set_pulses(self, pulses: Mapping[int, float]) -> None:
        if pulses:
            self._write(self.burst_bytes(pulses))

    def clear_channel(self, channel: int) -> None:
        """Back to no pulses on one channel (``lab identify``)."""
        self._write(bytes([self._channel_register(channel)]) + CHANNEL_PIN_LOW)

    def wake(self) -> None:
        self._write(bytes([MODE1, MODE1_AI]))
        self._sleep(WAKE_SETTLE_S)
        self._write(bytes([MODE1, MODE1_RESTART | MODE1_AI]))  # writing 1 clears RESTART

    def stop_steps(self) -> tuple[tuple[str, bytes], ...]:
        """One byte each, so a block write's auto-increment is not needed, in order of what
        matters most. A later step still runs if an earlier one fails. MODE2 comes first because
        full ON is only pin LOW under INVRT; on a chip that had it clear the outputs flip for the
        two writes in between, under a millisecond, too short to be a servo pulse (assumption).
        ``stop_outputs`` waits one PWM period before the last step, the sleep."""
        return (("assert INVRT and OUTDRV", bytes([MODE2, MODE2_INVRT | MODE2_OUTDRV])),
                ("pins low (ALL_LED full ON under INVRT)", bytes([ALL_LED_ON_H, LED_FULL])),
                ("clear ALL_LED full OFF", bytes([ALL_LED_OFF_H, 0x00])),
                ("sleep", bytes([MODE1, MODE1_AI | MODE1_SLEEP])))


class Lsm6ds33:
    """The IMU's accelerometer and gyro, bus 5, 0x6b (robohatlib: RobohatConfig). Its range
    registers are read back: the scale is what the chip says, not what the code wrote."""

    def __init__(self, bus: I2cBus, address: int = 0x6B, sleep: Callable[[float], None] = time.sleep) -> None:
        self.bus, self.address = bus, address
        self._sleep = sleep
        self.scale: ImuScale | None = None
        self.who_am_i: int | None = None
        self.registers: dict[str, int] = {}

    def init(self) -> ImuScale:
        """Raises ``HardwareError`` if the chip is not the expected one; OSError if absent."""
        self.who_am_i = self.bus.read_reg(self.address, WHO_AM_I, 1)[0]
        if self.who_am_i not in (WHO_AM_I_LSM6DS33, WHO_AM_I_LSM6DSO):
            msg = f"WHO_AM_I at {self.address:#04x} reads {self.who_am_i:#04x}, not an LSM6DS33 (0x69)"
            raise HardwareError(msg)
        for register in (CTRL1_XL, CTRL2_G):
            self.bus.write(self.address, bytes([register, 0x00]))
        self.bus.write(self.address, bytes([CTRL3_C, CTRL3_C_VALUE]))
        self._sleep(IMU_SETTLE_S)
        self.bus.write(self.address, bytes([CTRL1_XL, CTRL1_XL_VALUE]))
        self.bus.write(self.address, bytes([CTRL2_G, CTRL2_G_VALUE]))
        ctrl1 = self.bus.read_reg(self.address, CTRL1_XL, 1)[0]
        ctrl2 = self.bus.read_reg(self.address, CTRL2_G, 1)[0]
        ctrl3 = self.bus.read_reg(self.address, CTRL3_C, 1)[0]
        self.registers = {"CTRL1_XL": ctrl1, "CTRL2_G": ctrl2, "CTRL3_C": ctrl3}
        try:
            self.scale = scale_from_registers(ctrl1, ctrl2)
        except ValueError as error:
            raise HardwareError(str(error)) from error
        return self.scale

    def read_burst(self) -> bytes:
        """Gyro and accelerometer from one read: the same sample (BDU) and little bus time."""
        return self.bus.read_reg(self.address, OUTX_L_G, OUTPUT_BYTES)

    def registers_intact(self) -> bool:
        """Whether the range registers still hold what init read back. A chip that lost power
        for a moment keeps acknowledging, with CTRL = 0 (powered down, outputs zero), and a
        power dip on the IMU's cable could do that (assumption)."""
        return (self.bus.read_reg(self.address, CTRL1_XL, 1)[0] == self.registers["CTRL1_XL"]
                and self.bus.read_reg(self.address, CTRL2_G, 1)[0] == self.registers["CTRL2_G"])


class ExpanderMonitor:
    """A board's MCP23008: read-only. Bits 0-3 are the DC/DC power-good inputs."""

    IODIR, IPOL, GPINTEN, DEFVAL, INTCON, IOCON, GPPU, INTF, INTCAP, GPIO = range(10)

    def __init__(self, bus: I2cBus, address: int) -> None:
        self.bus, self.address = bus, address

    def read(self) -> dict[str, int]:
        return {"IODIR": self.bus.read_reg(self.address, self.IODIR, 1)[0],
                "GPPU": self.bus.read_reg(self.address, self.GPPU, 1)[0],
                "GPIO": self.bus.read_reg(self.address, self.GPIO, 1)[0]}

    def library_expander_init(self) -> None:
        """The writes of robohatlib's ``MCP23008.init_mcp23008`` for an assembly board, only
        with ``"expander_init": true``: for the case that the lab finds a servo needs them."""
        conf = self.bus.read_reg(self.address, self.IOCON, 1)[0]
        for register, value in ((self.IODIR, 0x00), (self.IPOL, 0x00), (self.IOCON, conf | 0x02),
                                (self.IODIR, 0x0F), (self.GPPU, 0xFF), (self.GPINTEN, 0x0F),
                                (self.INTCON, 0x00), (self.DEFVAL, 0x00)):
            self.bus.write(self.address, bytes([register, value]))
        self.bus.read_reg(self.address, self.INTCAP, 1)


class BatteryMonitor:
    """The top board's ADC: the battery voltage for the log. Unverified."""

    def __init__(self, bus: I2cBus, address: int = BATTERY_ADC_ADDRESS) -> None:
        self.bus, self.address = bus, address
        self.bus.write(self.address, bytes([0x82, 0x07]))

    def read_volts(self) -> float:
        self.bus.write(self.address, bytes([0x01 | 0x60 | (BATTERY_ADC_CHANNEL << 1)]))
        raw = self.bus.read(self.address, 2)
        code = (raw[1] | raw[0] << 8) & 0x3FF
        return (BATTERY_ADC_REF_V / BATTERY_ADC_COUNTS * code) * BATTERY_FORMULA_A + BATTERY_FORMULA_B


class Max11137:
    """A board's servo potentiometer ADC over SPI, as robohatlib does it. Whether the fourth
    wires exist on this robot, and how long a read takes, are lab questions."""

    MODE_SCAN_ALL = 0x1F86  # standard internal scan to channel 15, channel id on, software convert
    CONFIG = (0x83D8, 0x9FF8, 0xA7F8, 0xAFF8)  # configuration, range, custom scan 0, custom scan 1
    REF_V = 3.0
    COUNTS = 4095
    GAP_S = 0.0001  # the library's pause between conversions

    def __init__(self, spi, sleep: Callable[[float], None] = time.sleep) -> None:  # noqa: ANN001
        self._spi, self._sleep = spi, sleep
        for word in self.CONFIG:
            self._transfer(word)

    def _transfer(self, word: int) -> int:
        return int.from_bytes(bytes(self._spi.xfer(list(word.to_bytes(2, "big")))), "big")

    def read_volts(self) -> list[float]:
        """16 voltages; -1 where a channel did not answer."""
        volts = [-1.0] * 16
        self._transfer(self.MODE_SCAN_ALL)
        self._sleep(self.GAP_S)
        for _ in range(16):
            answer = self._transfer(0x0000)
            volts[answer >> 12] = self.REF_V / self.COUNTS * (answer & 0x0FFF) + 0.02
            self._sleep(self.GAP_S)
        return volts


def open_spi(bus: int, cs: int):  # noqa: ANN201
    """spidev as robohatlib sets it up: 8 MHz, mode 3."""
    import spidev  # noqa: PLC0415 - only the robot has it

    spi = spidev.SpiDev()
    spi.open(bus, cs)
    spi.max_speed_hz = 8_000_000
    spi.mode = 0b11
    spi.lsbfirst = False
    return spi


class RobotHardware:
    """Every chip the loop talks to, behind what the loop needs. The same class runs on
    the robot (``Smbus2Bus``) and on ``fake_hw.FakeBus``.

    ``spi_factory(bus, cs)`` gives a board's SPI device; ``None`` = no potentiometers.
    """

    def __init__(
        self, robot: RobotMap, buses: Mapping[int, I2cBus],
        spi_factory: Callable[[int, int], object] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.robot, self.buses = robot, buses
        self._spi_factory, self._sleep = spi_factory, sleep
        self.pwm = {name: Pca9685(buses[board.i2c_bus], board.pwm_address, sleep)
                    for name, board in robot.boards.items() if board.i2c_bus in buses}
        self.present: list[str] = []
        self.imu: Lsm6ds33 | None = None
        self.imu_error: str | None = None
        self.battery: BatteryMonitor | None = None
        self.pots: dict[str, Max11137] = {}
        self.optional_failures = {"battery": 0, "pots": 0}
        self.stop_answered: dict[str, bool] = {}  # board -> did it acknowledge the last stop

    def _find_boards(self) -> None:
        self.present = []
        for name, chip in self.pwm.items():
            try:
                chip.read_state()
            except OSError:
                continue
            self.present.append(name)
        absent = [name for name in self.robot.used_boards() if name not in self.present]
        if absent:
            msg = f"the map uses board {', '.join(absent)}, but no PCA9685 answers there"
            raise HardwareError(msg)

    def init_pwm(self) -> None:
        """Every board that answers: 50 Hz, pins low, asleep."""
        self._find_boards()
        for name in self.present:
            self.pwm[name].init_asleep()
            if self.robot.expander_init:
                board = self.robot.boards[name]
                ExpanderMonitor(self.buses[board.i2c_bus], board.expander_address).library_expander_init()

    def init_imu(self) -> ImuScale | None:
        """The IMU, or ``None`` with ``imu_error`` set; the caller decides if that may stop it."""
        bus = self.buses.get(self.robot.imu.i2c_bus)
        if bus is None:
            self.imu_error = f"no I2C bus {self.robot.imu.i2c_bus}"
            return None
        chip = Lsm6ds33(bus, self.robot.imu.address, self._sleep)
        try:
            scale = chip.init()
        except (OSError, HardwareError) as error:
            self.imu_error = repr(error)
            return None
        self.imu = chip
        return scale

    def init_optional(self) -> None:
        """Battery and potentiometers. Failure only means blank log columns."""
        bus = self.buses.get(self.robot.imu.i2c_bus)
        if bus is not None:
            try:
                self.battery = BatteryMonitor(bus)
            except OSError:
                self.optional_failures["battery"] += 1
        if self.robot.pots and self._spi_factory is not None:
            for name in self.robot.used_boards():
                board = self.robot.boards[name]
                try:
                    self.pots[name] = Max11137(self._spi_factory(board.spi_bus, board.spi_cs), self._sleep)
                except (OSError, ImportError):
                    self.optional_failures["pots"] += 1

    def hold(
        self, pulses: Mapping[str, Mapping[int, float]], stagger_s: float = 0.0,
        on_step: Callable[[], None] | None = None,
    ) -> None:
        """Wake the chips and start the pulses. Without feedback each servo jumps to its
        pulse at full speed from wherever it is; ``stagger_s`` starts them one at a time, so
        12 starting currents do not add up (the doc gives each DC/DC group 5 A). ``on_step``
        runs after each write: the guard's heartbeat, from the first pulse on."""
        for name in self.present:
            self.pwm[name].wake()
        for name, channels in pulses.items():
            if stagger_s > 0:
                for channel, pulse in channels.items():
                    self.pwm[name].set_pulses({channel: pulse})
                    if on_step is not None:
                        on_step()
                    self._sleep(stagger_s)
            else:
                self.pwm[name].set_pulses(channels)
                if on_step is not None:
                    on_step()

    def send(self, pulses: Mapping[str, Mapping[int, float]]) -> None:
        """One burst per board. An I2C failure raises after one retry: it stops the robot."""
        for name, channels in pulses.items():
            self.pwm[name].set_pulses(channels)

    def read_imu(self) -> bytes:
        if self.imu is None:
            msg = "no IMU"
            raise OSError(msg)
        return self.imu.read_burst()

    def imu_registers_intact(self) -> bool | None:
        """``None`` = no IMU, or this read failed (the burst's own count sees a dead bus)."""
        if self.imu is None:
            return None
        try:
            return self.imu.registers_intact()
        except OSError:
            return None

    def read_battery(self) -> float | None:
        """Volts, or ``None``: a failed read must not stop the loop."""
        if self.battery is None:
            return None
        try:
            return self.battery.read_volts()
        except OSError:
            self.optional_failures["battery"] += 1
            return None

    def read_pots(self) -> np.ndarray | None:
        """Volts per joint in canonical order (NaN where none), or ``None``."""
        if not self.pots:
            return None
        volts = np.full(NUM_JOINTS, np.nan)
        try:
            readings = {name: adc.read_volts() for name, adc in self.pots.items()}
        except (OSError, ValueError, IndexError):
            self.optional_failures["pots"] += 1
            return None
        for i, name in enumerate(JOINT_NAMES):
            joint = self.robot.joints.get(name)
            if joint is not None and joint.board in readings:
                volts[i] = readings[joint.board][joint.channel]
        return volts

    def stop_outputs(self) -> list[str]:
        """All outputs off and asleep, every step on every board tried even if others fail.
        Returns what failed: on a board the map uses, that answered at init or that
        acknowledged part of this stop. A spare board that answers nothing is no failure, and
        ``stop_answered`` names it, but a stop that NO chip acknowledged is one: a dead bus and
        an empty map must not read as success."""
        used = {*self.robot.used_boards(), *self.present}
        errors: dict[str, list[str]] = {name: [] for name in self.pwm}
        answered = dict.fromkeys(self.pwm, False)

        def run(name: str, chip: Pca9685, label: str, data: bytes) -> None:
            for attempt in range(STOP_TRIES):
                try:
                    chip.bus.write(chip.address, data)
                except OSError as error:
                    if attempt == STOP_TRIES - 1:
                        errors[name].append(f"{name}: {label}: {error!r}")
                else:
                    answered[name] = True
                    return

        for name, chip in self.pwm.items():
            for label, data in chip.stop_steps()[:-1]:
                run(name, chip, label, data)
        self._sleep(STOP_SETTLE_S)
        for name, chip in self.pwm.items():
            label, data = chip.stop_steps()[-1]
            run(name, chip, label, data)

        failures = [line for name, lines in errors.items() if name in used or answered[name] for line in lines]
        failures += [f"{name}: no I2C bus {self.robot.boards[name].i2c_bus} to reach it"
                     for name in sorted(used - set(self.pwm))]
        if not failures and not any(answered.values()):
            failures.append("no PWM chip acknowledged anything: if servo boards are connected, they were not stopped")
        self.stop_answered = answered
        return failures

    def close(self) -> None:
        for bus in self.buses.values():
            try:
                bus.close()
            except OSError:
                pass


def bus_numbers(robot: RobotMap) -> list[int]:
    """Every bus the robot file names."""
    numbers = {board.i2c_bus for board in robot.boards.values()}  # also with an empty map: identify
    numbers.add(robot.imu.i2c_bus)
    return sorted(numbers)


def open_buses(robot: RobotMap) -> dict[int, I2cBus]:
    """The real buses. Raises ``HardwareError`` / OSError off the Pi."""
    return {number: Smbus2Bus(number) for number in bus_numbers(robot)}


def open_pwm_buses(robot: RobotMap) -> tuple[dict[int, I2cBus], dict[int, str]]:
    """The buses the PWM chips are on, each on its own: what ``lab stop`` needs. A bus that
    will not open is an entry in the second dict, never an exception, and the IMU's bus is
    not touched: a stop must not depend on it."""
    buses: dict[int, I2cBus] = {}
    errors: dict[int, str] = {}
    for number in sorted({board.i2c_bus for board in robot.boards.values()}):
        try:
            buses[number] = Smbus2Bus(number)
        except (OSError, HardwareError) as error:
            errors[number] = repr(error)
    return buses, errors


def i2c_clock_hz(number: int) -> int | None:
    """The bus clock the device tree asks for, if the file exists."""
    path = f"/sys/class/i2c-adapter/i2c-{number}/of_node/clock-frequency"
    try:
        with open(path, "rb") as file:  # noqa: PTH123
            return int.from_bytes(file.read(), "big")
    except (OSError, ValueError):
        return None


def other_bus_users(buses: Iterable[int] = (1, 5), proc: str | os.PathLike = "/proc") -> list[str]:
    """Other processes on the robot's I2C buses. Definitive for a process whose file
    descriptors can be read (any of the same user, or all under root): it has /dev/i2c-N open.
    Another user's process cannot be read (assumption: the lab's programs run as `robo`), so
    the names of the known programs are looked for too. robohatlib's ServoDriver thread would
    overwrite the pulses. Empty off Linux."""
    root = Path(proc)
    wanted = {f"/dev/i2c-{number}" for number in buses}
    found = []
    own = os.getpid()
    try:
        pids = [entry.name for entry in root.iterdir() if entry.name.isdigit() and int(entry.name) != own]
    except OSError:
        return found
    for pid in pids:
        try:
            line = (root / pid / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        held = set()
        try:
            for entry in (root / pid / "fd").iterdir():
                try:
                    held.add(os.readlink(entry))
                except OSError:
                    continue
        except OSError:
            pass
        open_buses_here = sorted(held & wanted)
        if open_buses_here:
            found.append(f"{pid}: {line} (has {', '.join(open_buses_here)} open)")
        elif any(word in line for word in ("robohat", "Robohat", "SerTest")):
            found.append(f"{pid}: {line}")
    return found
