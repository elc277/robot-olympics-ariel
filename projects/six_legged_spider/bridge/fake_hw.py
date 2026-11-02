"""Fake chips: a fake I2C bus that records every write and models the PCA9685, LSM6DS33,
MCP23008 and MAX11607 from their datasheets, for the tests and ``--fake``.

A pass against this file says the code does what the datasheets, as read here, ask. It does
not say that it works on the robot.

Runs anywhere: standard library and numpy only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from bridge.imu import OUTPUT_BYTES, OUTX_L_G, ImuScale, scale_from_registers
from bridge.mapping import DEFAULT_BOARDS, JointMap, RobotMap, pulse_us_to_angle


class FakeDevice:
    """A register file behind an I2C address."""

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read(self, count: int) -> bytes:
        raise NotImplementedError


class FakeBus:
    """Records every write as ``(address, bytes)``; fails on request with OSError, like an
    I2C NACK. ``wire_hz`` also spends the time the bytes would take on the wire."""

    def __init__(self, number: int = 1, wire_hz: float | None = None, record: Path | None = None) -> None:
        self.number = number
        self.devices: dict[int, FakeDevice] = {}
        self.writes: list[tuple[int, bytes]] = []
        self.wire_hz = wire_hz
        self.record = record
        self.fail_writes = 0  # the next n writes fail
        self.fail_reads = 0  # the next n reads fail
        self.fail_all_writes = False
        self.fail_all_reads = False
        self.closed = False

    def _device(self, address: int) -> FakeDevice:
        device = self.devices.get(address)
        if device is None:
            msg = f"no device at {address:#04x} on fake bus {self.number}"
            raise OSError(121, msg)
        return device

    def _spend(self, on_the_wire_bytes: int) -> None:
        if self.wire_hz:
            time.sleep(on_the_wire_bytes * 9 / self.wire_hz)

    def write(self, address: int, data: bytes) -> None:
        if self.fail_all_writes or self.fail_writes > 0:
            self.fail_writes = max(0, self.fail_writes - 1)
            raise OSError(121, "fake write failure")
        data = bytes(data)
        self._device(address).write(data)
        self.writes.append((address, data))
        self._spend(1 + len(data))
        if self.record is not None:
            with self.record.open("a") as file:
                file.write(f"{self.number} {address:#04x} {data.hex()}\n")

    def read(self, address: int, count: int) -> bytes:
        if self.fail_all_reads or self.fail_reads > 0:
            self.fail_reads = max(0, self.fail_reads - 1)
            raise OSError(121, "fake read failure")
        out = self._device(address).read(count)
        self._spend(1 + count)
        return out

    def read_reg(self, address: int, register: int, count: int) -> bytes:
        if self.fail_all_reads or self.fail_reads > 0:
            self.fail_reads = max(0, self.fail_reads - 1)
            raise OSError(121, "fake read failure")
        device = self._device(address)
        device.write(bytes([register]))
        out = device.read(count)
        self._spend(3 + count)
        return out

    def close(self) -> None:
        self.closed = True


class FakePca9685(FakeDevice):
    """Registers, auto-increment, sleep and output logic of NXP's PCA9685 (Rev. 4, section 7.3)."""

    def __init__(self) -> None:
        self.regs = bytearray(256)
        self.regs[0x00] = 0x11  # SLEEP, ALLCALL
        self.regs[0x01] = 0x04  # OUTDRV
        self.regs[0xFE] = 0x1E
        for channel in range(16):
            self.regs[0x06 + 4 * channel + 3] = 0x10  # LEDn_OFF_H: full OFF
        self.pointer = 0
        self.prescale_writes_blocked = 0

    def _store(self, register: int, value: int) -> None:
        if register == 0x00:
            restart = self.regs[0] & 0x80
            self.regs[0] = (value & 0x7F) | (0 if value & 0x80 else restart)
        elif register == 0xFE:
            if self.regs[0] & 0x10:
                self.regs[0xFE] = value
            else:
                self.prescale_writes_blocked += 1
        elif 0xFA <= register <= 0xFD:
            for channel in range(16):
                self.regs[0x06 + 4 * channel + register - 0xFA] = value
        else:
            self.regs[register] = value

    def _advance(self) -> None:
        if not self.regs[0] & 0x20:
            return
        if self.pointer in (0x45, 0xFE):
            self.pointer = 0
        else:
            self.pointer = (self.pointer + 1) & 0xFF

    def write(self, data: bytes) -> None:
        self.pointer = data[0]
        for value in data[1:]:
            self._store(self.pointer, value)
            self._advance()

    def read(self, count: int) -> bytes:
        out = bytearray()
        for _ in range(count):
            out.append(0 if 0xFA <= self.pointer <= 0xFD else self.regs[self.pointer])
            self._advance()
        return bytes(out)

    @property
    def asleep(self) -> bool:
        return bool(self.regs[0] & 0x10)

    @property
    def tick_us(self) -> float:
        return 1e6 * (self.regs[0xFE] + 1) / 25e6

    def _channel(self, channel: int) -> tuple[int, int, bool, bool]:
        base = 0x06 + 4 * channel
        on_l, on_h, off_l, off_h = self.regs[base:base + 4]
        return on_l | (on_h & 0x0F) << 8, off_l | (off_h & 0x0F) << 8, bool(on_h & 0x10), bool(off_h & 0x10)

    def pin_constant(self, channel: int) -> str | None:
        """``"low"`` / ``"high"`` for a pin without pulses (full OFF wins over full ON,
        INVRT swaps the level), ``None`` for a pulsing channel; ignores sleep, so it cannot show
        what a sleep landing mid-pulse does to the real pin."""
        _, _, full_on, full_off = self._channel(channel)
        if not full_on and not full_off:
            return None
        logical_on = full_on and not full_off
        inverted = bool(self.regs[1] & 0x10)
        return "high" if logical_on != inverted else "low"

    def pulse_us(self, channel: int) -> float | None:
        """Width of the pin's HIGH pulse, ``None`` when asleep or constant."""
        if self.asleep or self.pin_constant(channel) is not None:
            return None
        on, off, _, _ = self._channel(channel)
        logical = (off - on) % 4096
        high = 4096 - logical if self.regs[1] & 0x10 else logical
        return high * self.tick_us

    def any_pulses(self) -> bool:
        return any(self.pulse_us(channel) is not None for channel in range(16))


def encode_counts(values: np.ndarray, per_lsb: float) -> np.ndarray:
    """Physical values to the chip's saturated 16-bit integers."""
    return np.clip(np.rint(np.asarray(values, dtype=float) / per_lsb), -32768, 32767).astype(int)


def encode_burst(gyro_rad_s: np.ndarray, accel_g: np.ndarray, scale: ImuScale) -> bytes:
    """The 12 output bytes for chip-frame values: the inverse of ``imu.decode_counts``."""
    counts = np.concatenate([encode_counts(gyro_rad_s, scale.rad_s_per_lsb),
                             encode_counts(accel_g, scale.g_per_lsb)])
    return counts.astype("<i2").tobytes()


class FakeLsm6ds33(FakeDevice):
    """Registers of ST's LSM6DS33. ``source()`` gives (gyro rad/s, accel g) in the chip frame;
    the bytes served follow the chip's own range registers at the time of the read. A live
    chip's noise never serves the same 12 bytes twice, so with ``dither`` a repeat flips one
    accelerometer LSB (0.5 mg at +-16 g): the only noise here. RAW's measurements turn it off.
    ``frozen`` = the output registers stop changing while the chip still acknowledges; clearing
    CTRL1_XL and CTRL2_G = the power-on state."""

    def __init__(self, source: Callable[[], tuple[np.ndarray, np.ndarray]], who_am_i: int = 0x69, *, dither: bool = True) -> None:
        self.source = source
        self.dither = dither
        self.regs = bytearray(256)
        self.regs[0x0F] = who_am_i
        self.regs[0x12] = 0x04  # IF_INC, its default
        self.pointer = 0
        self.frozen = False
        self._last_burst = bytes(OUTPUT_BYTES)

    def write(self, data: bytes) -> None:
        self.pointer = data[0]
        for value in data[1:]:
            self.regs[self.pointer] = value
            self.pointer = self.pointer + 1 if self.regs[0x12] & 0x04 else self.pointer

    def read(self, count: int) -> bytes:
        if OUTX_L_G <= self.pointer < OUTX_L_G + OUTPUT_BYTES and not self.frozen:
            try:
                scale = scale_from_registers(self.regs[0x10], self.regs[0x11])
            except ValueError:  # powered down
                self.regs[OUTX_L_G:OUTX_L_G + OUTPUT_BYTES] = bytes(OUTPUT_BYTES)
            else:
                gyro, accel = self.source()
                burst = bytearray(encode_burst(gyro, accel, scale))
                if self.dither and burst == self._last_burst:
                    burst[6] ^= 1  # accelerometer x, low byte
                self._last_burst = bytes(burst)
                self.regs[OUTX_L_G:OUTX_L_G + OUTPUT_BYTES] = burst
        out = bytearray()
        for _ in range(count):
            out.append(self.regs[self.pointer])
            if self.regs[0x12] & 0x04:
                self.pointer += 1
        return bytes(out)


class FakeMcp23008(FakeDevice):
    """The expander: all inputs at power on, power-good bits high."""

    def __init__(self) -> None:
        self.regs = bytearray(11)
        self.regs[0x00] = 0xFF
        self.regs[0x09] = 0x0F
        self.pointer = 0

    def write(self, data: bytes) -> None:
        self.pointer = data[0]
        for value in data[1:]:
            if self.pointer != 0x09:
                self.regs[self.pointer] = value

    def read(self, count: int) -> bytes:
        return bytes(self.regs[self.pointer:self.pointer + count])


class FakeMax11607(FakeDevice):
    """The top board's ADC, serving a battery voltage on channel 3 and 0 V elsewhere."""

    def __init__(self, volts: float = 7.8) -> None:
        self.battery_volts = volts
        self.channel = 0

    def write(self, data: bytes) -> None:
        if len(data) == 1 and not data[0] & 0x80:
            self.channel = (data[0] >> 1) & 0x03

    def read(self, count: int) -> bytes:  # noqa: ARG002
        pin = (self.battery_volts + 0.512839675475041) / 4.85533606358714 if self.channel == 3 else 0.0
        code = min(1023, int(pin / 3.3 * 1024))
        return bytes([0xFC | code >> 8, code & 0xFF])


class FakeSpiPots:
    """A MAX11137 on fake SPI: serves the voltage of a first-order servo following the
    fake chip's pulses, with the library's voltage-to-angle line. The servo model is a
    stand-in so the tools have numbers to print; it says nothing about the real servo."""

    def __init__(self, pwm: FakePca9685, tau_s: float = 0.03) -> None:
        self.pwm, self.tau = pwm, tau_s
        self.angles = [90.0] * 16
        self.last = time.monotonic()
        self.next_channel = 0

    def _advance(self) -> None:
        now = time.monotonic()
        follow = 1.0 - math.exp(-(now - self.last) / self.tau)
        self.last = now
        for channel in range(16):
            pulse = self.pwm.pulse_us(channel)
            if pulse is not None:
                self.angles[channel] += follow * (pulse_us_to_angle(pulse) - self.angles[channel])

    def xfer(self, data: list[int]) -> list[int]:
        word = data[0] << 8 | data[1]
        if word & 0x8000:
            return [0, 0]
        if word:
            self._advance()
            self.next_channel = 0
            return [0, 0]
        channel = self.next_channel
        self.next_channel = (channel + 1) % 16
        volts = (self.angles[channel] + 15.294412847106067) / 68.50117096018737 - 0.02
        code = min(4095, max(0, round(volts / 3.0 * 4095)))
        answer = channel << 12 | code
        return [answer >> 8, answer & 0xFF]


# A person moving the core by hand, for the IMU tool under --fake.
_MOTIONS = {
    "nose_up": (np.array([1.0, 0.0, 0.0]), math.radians(20.0)),  # about body x, right-handed
    "right_down": (np.array([0.0, 1.0, 0.0]), math.radians(20.0)),  # about body y
    "turn_left": (np.array([0.0, 0.0, 1.0]), math.radians(90.0)),  # about body z
}
_SECONDS_PER_MOTION = 1.5
SCENE_STEP_S = 0.02


class FakeScene:
    """The body's motion as the fake IMU sees it. Advances ``SCENE_STEP_S`` per read, so it
    runs the same however fast the tools read. ``chip_signs`` flips chip axes after the
    mount, to show what a wrong sign looks like."""

    def __init__(self, body_from_chip: np.ndarray | None = None) -> None:
        self.body_from_chip = np.eye(3) if body_from_chip is None else np.asarray(body_from_chip, dtype=float)
        self.gyro_signs = np.ones(3)
        self.accel_signs = np.ones(3)
        self.gravity_body = np.array([0.0, 0.0, -1.0])
        self._motion: tuple[np.ndarray, float] | None = None
        self._left = 0.0

    def play(self, motion: str | None) -> None:
        """Start a motion, or go back to level with ``None``."""
        if motion is None:
            self.gravity_body = np.array([0.0, 0.0, -1.0])
            self._motion = None
            return
        axis, angle = _MOTIONS[motion]
        self._motion = (axis, angle / _SECONDS_PER_MOTION)
        self._left = _SECONDS_PER_MOTION

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        gyro = np.zeros(3)
        if self._motion is not None and self._left > 0:
            gyro = self._motion[0] * self._motion[1]
            self._left -= SCENE_STEP_S
            self.gravity_body = self.gravity_body + SCENE_STEP_S * np.cross(self.gravity_body, gyro)
            self.gravity_body /= np.linalg.norm(self.gravity_body)
        chip_from_body = self.body_from_chip.T
        return self.gyro_signs * (chip_from_body @ gyro), self.accel_signs * (chip_from_body @ -self.gravity_body)


class FakeRig:
    """The whole fake robot: bus 1 with one servo board, bus 5 with the IMU and battery ADC.
    With ``wire_hz`` the buses also spend the wire time, to exercise the timing."""

    def __init__(
        self, scene: FakeScene | None = None, *, wire_hz: float | None = None,
        record: Path | None = None, boards: tuple[str, ...] = ("P3",),
    ) -> None:
        self.scene = scene or FakeScene()
        self.pwm_bus = FakeBus(1, wire_hz, record)
        self.imu_bus = FakeBus(5, wire_hz)
        self.buses = {1: self.pwm_bus, 5: self.imu_bus}
        self.pwm: dict[str, FakePca9685] = {}
        self.expander: dict[str, FakeMcp23008] = {}
        for name in boards:
            board = DEFAULT_BOARDS[name]
            self.pwm[name] = FakePca9685()
            self.pwm_bus.devices[board.pwm_address] = self.pwm[name]
            self.expander[name] = FakeMcp23008()
            self.pwm_bus.devices[board.expander_address] = self.expander[name]
        self.imu = FakeLsm6ds33(self.scene.sample)
        self.imu_bus.devices[0x6B] = self.imu
        self.adc = FakeMax11607()
        self.imu_bus.devices[0x34] = self.adc
        self.spi: dict[int, FakeSpiPots] = {}

    def spi_factory(self, bus: int, cs: int) -> FakeSpiPots:  # noqa: ARG002
        name = next(n for n, b in DEFAULT_BOARDS.items() if b.spi_cs == cs)
        return self.spi.setdefault(cs, FakeSpiPots(self.pwm[name]))


def fake_robot_map(*, pots: bool = False) -> RobotMap:
    """A complete map for the fake rig, on channels 0-11 of P3. "Verified" here means only
    that the fake chip cannot disagree: it is built by ``--fake`` and never read from a file."""
    from bridge.gait import JOINT_NAMES  # noqa: PLC0415

    joints = {name: JointMap(name, "P3", channel, 1, verified=True) for channel, name in enumerate(JOINT_NAMES)}
    from bridge.mapping import ImuConfig  # noqa: PLC0415

    return RobotMap(joints, imu=ImuConfig(verified=True), pots=pots, notes=("fake rig",))
