"""Mapping and drivers against fake chips. Fake chip passes are not robot passes."""

from __future__ import annotations

import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from bridge import fake_hw, hardware, imu as imu_module
from bridge.fake_hw import FakeBus, FakeLsm6ds33, FakeMax11607, FakePca9685, FakeRig, encode_burst
from bridge.gait import JOINT_NAMES, NUM_JOINTS
from bridge.hardware import (
    ExpanderMonitor,
    HardwareError,
    Lsm6ds33,
    Max11137,
    Pca9685,
    RobotHardware,
    Smbus2Bus,
    i2c_scan,
    i2c_seconds,
    prescale_value,
    pulse_to_off_ticks,
)
from bridge.imu import decode_counts, scale_from_registers
from bridge.mapping import (
    DEFAULT_BOARDS,
    BoardConfig,
    ImuConfig,
    JointMap,
    RobotFileError,
    RobotMap,
    UnverifiedRobot,
    angle_to_pulse_us,
    power_group_clashes,
    pulse_us_to_angle,
    target_from_angle,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "bridge" / "robot.example.json"
ADDRESS = DEFAULT_BOARDS["P3"].pwm_address


def full_map(**changes) -> RobotMap:
    joints = {}
    for channel, name in enumerate(JOINT_NAMES):
        joints[name] = JointMap(name, "P3", channel, 1, verified=True, **changes)
    return RobotMap(joints, imu=ImuConfig(verified=True))


# --- mapping ---------------------------------------------------------------------- #

def test_the_formula() -> None:
    robot = RobotMap({"L1_hip": JointMap("L1_hip", "P3", 3, -1, 2.5, verified=True)})
    target = np.zeros(NUM_JOINTS)
    target[0] = math.radians(10.0)
    out = robot.outputs(target)
    assert out.angles_deg[0] == pytest.approx(90.0 - 10.0 + 2.5)
    assert out.pulses_us == {"P3": {3: pytest.approx(500.0 + 2000.0 * 82.5 / 180.0)}}
    assert np.isnan(out.angles_deg[1])  # a joint without an entry gets no pulse
    assert not out.clipped.any()


def test_angle_pulse_endpoints_are_the_librarys() -> None:
    assert angle_to_pulse_us(0.0) == 500.0
    assert angle_to_pulse_us(90.0) == 1500.0
    assert angle_to_pulse_us(180.0) == 2500.0
    assert pulse_us_to_angle(1500.0) == 90.0


@pytest.mark.parametrize(("target_deg", "limits", "expected", "flag"), [
    (120.0, (0.0, 180.0), 180.0, True),  # 90 + 120 > 180: would drop the library's whole list
    (-120.0, (0.0, 180.0), 0.0, True),
    (30.0, (60.0, 100.0), 100.0, True),  # the joint's own mechanical limit first
    (-40.0, (60.0, 100.0), 60.0, True),
    (5.0, (60.0, 100.0), 95.0, False),
])
def test_clipped_before_any_driver_call(target_deg, limits, expected, flag) -> None:  # noqa: ANN001
    robot = RobotMap({"R2_knee": JointMap("R2_knee", "P3", 0, 1, 0.0, *limits, verified=True)})
    target = np.zeros(NUM_JOINTS)
    target[JOINT_NAMES.index("R2_knee")] = math.radians(target_deg)
    out = robot.outputs(target)
    index = JOINT_NAMES.index("R2_knee")
    assert out.angles_deg[index] == pytest.approx(expected)
    assert out.clipped[index] == flag
    assert 500.0 <= out.pulses_us["P3"][0] <= 2500.0


def test_trim_cannot_push_a_full_command_out_of_range() -> None:
    robot = full_map(trim_deg=20.0)
    out = robot.outputs(np.full(NUM_JOINTS, np.pi / 2))
    assert (out.angles_deg == 180.0).all()
    assert out.clipped.all()


def test_a_non_finite_target_raises_instead_of_reaching_a_servo() -> None:
    target = np.zeros(NUM_JOINTS)
    target[4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        full_map().outputs(target)


def test_inverse_of_the_map() -> None:
    joint = JointMap("L1_hip", "P3", 0, -1, 7.0)
    robot = RobotMap({"L1_hip": joint})
    target = np.zeros(NUM_JOINTS)
    target[0] = 0.3
    assert target_from_angle(robot.outputs(target).angles_deg[0], joint) == pytest.approx(0.3)


@pytest.mark.parametrize("entry", [
    {"board": "P3", "channel": 16, "sign": 1},
    {"board": "P3", "channel": 1, "sign": 2},
    {"board": "P3", "channel": True, "sign": 1},
    {"board": "P3", "channel": 1, "sign": 1, "trim_deg": 90.0},
    {"board": "P3", "channel": 1, "sign": 1, "min_deg": -5.0},
    {"board": "P3", "channel": 1, "sign": 1, "max_deg": 200.0},
    {"board": "P3", "channel": 1, "sign": 1, "min_deg": 100.0, "max_deg": 120.0},  # zero pose outside
    {"board": "P3", "channel": 1, "sign": 1, "wat": 1},
    {"board": "P9", "channel": 1, "sign": 1},
    {"channel": 1, "sign": 1},
])
def test_a_bad_joint_entry_is_refused(entry) -> None:  # noqa: ANN001
    with pytest.raises(RobotFileError):
        RobotMap.from_dict({"joints": {"L1_hip": entry}})


def test_two_joints_on_one_channel_are_refused() -> None:
    with pytest.raises(RobotFileError, match="both on"):
        RobotMap.from_dict({"joints": {"L1_hip": {"board": "P3", "channel": 1, "sign": 1},
                                       "L1_knee": {"board": "P3", "channel": 1, "sign": 1}}})


def test_a_left_handed_or_bad_mount_is_refused() -> None:
    with pytest.raises(RobotFileError, match="proper rotation"):
        RobotMap.from_dict({"imu": {"body_from_chip": [[1, 0, 0], [0, -1, 0], [0, 0, 1]]}})
    with pytest.raises(RobotFileError, match="3 x 3"):
        RobotMap.from_dict({"imu": {"body_from_chip": [[1, 0], [0, 1]]}})


def test_the_example_is_all_guesses_and_loads() -> None:
    robot = RobotMap.load(EXAMPLE)
    data = json.loads(EXAMPLE.read_text())
    assert set(data["joints"]) == set(JOINT_NAMES)
    assert all(entry["verified"] is False for entry in data["joints"].values())
    assert data["imu"]["verified"] is False
    assert len(robot.unverified()) == NUM_JOINTS


def test_the_example_wiring_keeps_each_power_group_light() -> None:
    robot = RobotMap.load(EXAMPLE)
    assert power_group_clashes(robot) == []
    tripods = (("L1", "R2", "L3"), ("R1", "L2", "R3"))
    for group_of in (lambda c: c % 4, lambda c: c // 4):
        for legs in tripods:
            groups = [group_of(robot.joints[f"{leg}_knee"].channel) for leg in legs]
            assert len(set(groups)) == 3, "a tripod's knees carry the body together"
        count = {}
        for joint in robot.joints.values():
            count[group_of(joint.channel)] = count.get(group_of(joint.channel), 0) + 1
        assert max(count.values()) == 3


def test_three_knees_in_a_group_are_reported() -> None:
    assert power_group_clashes(full_map())  # consecutive channels: 3 knees at channel % 4


def test_a_walking_run_refuses_any_unverified_joint() -> None:
    with pytest.raises(UnverifiedRobot, match="12 of 12"):
        RobotMap.load(EXAMPLE).require_verified()
    robot = full_map()
    robot.require_verified()
    one_off = robot.with_joint(JointMap("R3_knee", "P3", 11, 1, verified=False))
    with pytest.raises(UnverifiedRobot, match="R3_knee"):
        one_off.require_verified()
    partial = RobotMap({name: robot.joints[name] for name in JOINT_NAMES[:-1]})
    with pytest.raises(UnverifiedRobot, match="R3_knee"):
        partial.require_verified()


def test_a_motion_refuses_a_joint_without_an_entry() -> None:
    robot = RobotMap({"L1_hip": JointMap("L1_hip", "P3", 0, 1)})
    robot.require_entries(("L1_hip",))
    with pytest.raises(UnverifiedRobot, match="L2_knee"):
        robot.require_entries(("L1_hip", "L2_knee"))


def test_the_file_round_trips(tmp_path: Path) -> None:
    robot = RobotMap.load(EXAMPLE).with_joint(
        JointMap("L1_hip", "P3", 2, -1, 3.5, 10.0, 170.0, verified=True, pot_per_volt=70.0, pot_offset=-10.0))
    path = tmp_path / "robot.json"
    robot.save(path)
    again = RobotMap.load(path)
    assert again.to_dict() == robot.to_dict()
    assert again.joints["L1_hip"].sign == -1
    assert not (tmp_path / "robot.json.tmp").exists()


# --- PCA9685 ----------------------------------------------------------------------- #

def chip_on_bus(wire: FakePca9685 | None = None) -> tuple[Pca9685, FakePca9685, FakeBus, list[float]]:
    bus, device = FakeBus(1), wire or FakePca9685()
    bus.devices[ADDRESS] = device
    sleeps: list[float] = []
    return Pca9685(bus, ADDRESS, sleeps.append), device, bus, sleeps


def test_prescale_is_the_librarys_121() -> None:
    assert prescale_value() == 121
    assert round(25e6 / (4096 * 50)) - 1 == 121  # datasheet equation 1


def test_init_leaves_the_librarys_end_state_asleep_with_pins_low() -> None:
    chip, device, _, _ = chip_on_bus()
    chip.init_asleep()
    assert device.regs[0x00] == 0x30  # AI + SLEEP
    assert device.regs[0x01] == 0x14  # INVRT + OUTDRV
    assert device.regs[0xFE] == 121
    assert device.prescale_writes_blocked == 0
    assert device.asleep
    assert [device.pin_constant(c) for c in range(16)] == ["low"] * 16
    assert not device.any_pulses()


def test_wake_waits_for_the_oscillator_and_clears_restart() -> None:
    chip, device, bus, sleeps = chip_on_bus()
    chip.init_asleep()
    device.regs[0] |= 0x80  # RESTART, as the chip sets it after a sleep
    mark = len(bus.writes)
    chip.wake()
    assert not device.asleep
    assert device.regs[0] == 0x20  # RESTART cleared, AI on
    assert sleeps == [hardware.WAKE_SETTLE_S]
    assert sleeps[0] >= 0.0005
    assert bus.writes[mark] == (ADDRESS, bytes([0x00, 0x20]))
    assert bus.writes[mark + 1] == (ADDRESS, bytes([0x00, 0xA0]))


def test_off_ticks_are_the_librarys_arithmetic() -> None:
    tick = (1.0 / 50) / 4095.0 * 1e6
    for pulse in (500.0, 1234.5, 1500.0, 2500.0):
        assert pulse_to_off_ticks(pulse) == 4095 - int(pulse / tick)
    with pytest.raises(ValueError, match="outside"):
        pulse_to_off_ticks(-1.0)


def test_one_burst_of_12_channels_is_one_write_of_50_bytes_on_the_wire() -> None:
    chip, device, bus, _ = chip_on_bus()
    chip.init_asleep()
    chip.wake()
    mark = len(bus.writes)
    chip.set_pulses({channel: 1000.0 + 50 * channel for channel in range(12)})
    new = bus.writes[mark:]
    assert len(new) == 1, "the library sends 16 growing writes, 576 bytes"
    assert len(new[0][1]) + 1 == 50
    assert new[0][1][0] == 0x06


@pytest.mark.parametrize("pulse", [500.0, 1000.0, 1500.0, 2000.0, 2500.0])
def test_the_pin_makes_the_pulse_the_library_would(pulse: float) -> None:
    chip, device, _, _ = chip_on_bus()
    chip.init_asleep()
    chip.wake()
    chip.set_pulses({5: pulse})
    # ON = 0, OFF = 4095 - ticks, INVRT: HIGH for ticks + 1 counts, inside one chip tick + rounding
    assert abs(device.pulse_us(5) - pulse) < 2 * device.tick_us


def test_a_channel_between_two_in_use_stays_low() -> None:
    chip, device, bus, _ = chip_on_bus()
    chip.init_asleep()
    chip.wake()
    chip.set_pulses({2: 1500.0, 7: 1500.0})
    assert device.pulse_us(2) is not None
    assert device.pulse_us(7) is not None
    for channel in (0, 1, 3, 4, 5, 6, 8, 15):
        assert device.pin_constant(channel) == "low"


def test_invert_makes_full_off_a_high_pin_so_the_stop_uses_full_on() -> None:
    """Datasheet: full OFF wins, INVRT swaps the level. A naive 'full OFF' leaves the signal
    line HIGH, a constant level, not 'no signal'."""
    device = FakePca9685()
    device.write(bytes([0x00, 0x20]))
    device.write(bytes([0x01, 0x14]))
    device.write(bytes([0xFD, 0x10]))  # ALL_LED full OFF
    assert device.pin_constant(0) == "high"
    device.write(bytes([0xFB, 0x10]))  # full ON as well: full OFF still wins
    assert device.pin_constant(0) == "high"
    device.write(bytes([0xFD, 0x00]))
    assert device.pin_constant(0) == "low"


def test_stop_ends_with_pins_low_and_asleep_from_running() -> None:
    rig = FakeRig()
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_pwm()
    hw.hold(full_map().outputs(np.zeros(NUM_JOINTS)).pulses_us)
    assert rig.pwm["P3"].any_pulses()
    assert hw.stop_outputs() == []
    device = rig.pwm["P3"]
    assert device.asleep
    assert not device.any_pulses()
    assert [device.pin_constant(c) for c in range(16)] == ["low"] * 16


@pytest.mark.parametrize("failing_write", [0, 1, 2, 3])
def test_stop_tries_every_step_whichever_fails(failing_write: int) -> None:
    rig = FakeRig()
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_pwm()
    hw.hold(full_map().outputs(np.zeros(NUM_JOINTS)).pulses_us)
    steps = hw.pwm["P3"].stop_steps()
    failing = steps[failing_write][1]
    real_write = rig.pwm_bus.write

    def write(address: int, data: bytes) -> None:
        if data == failing:
            raise OSError(121, "nack")
        real_write(address, data)

    rig.pwm_bus.write = write
    failures = hw.stop_outputs()
    assert len(failures) == 1
    assert steps[failing_write][0] in failures[0]
    written = [data for _, data in rig.pwm_bus.writes[-3:]]
    assert written == [step[1] for i, step in enumerate(steps) if i != failing_write]


def test_stop_survives_a_glitch_by_retrying() -> None:
    rig = FakeRig()
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_pwm()
    hw.hold(full_map().outputs(np.zeros(NUM_JOINTS)).pulses_us)
    rig.pwm_bus.fail_writes = hardware.STOP_TRIES - 1
    assert hw.stop_outputs() == []
    assert rig.pwm["P3"].asleep


def test_send_retries_one_glitch_and_raises_on_two() -> None:
    rig = FakeRig()
    robot = full_map()
    hw = RobotHardware(robot, rig.buses, sleep=lambda _s: None)
    hw.init_pwm()
    pulses = robot.outputs(np.zeros(NUM_JOINTS)).pulses_us
    hw.hold(pulses)
    rig.pwm_bus.fail_writes = 1
    hw.send(pulses)
    rig.pwm_bus.fail_writes = 2
    with pytest.raises(OSError, match="fake write failure"):
        hw.send(pulses)


def test_the_map_needs_its_board_to_answer() -> None:
    robot = RobotMap({"L1_hip": JointMap("L1_hip", "P4", 0, 1)})
    with pytest.raises(HardwareError, match="P4"):
        RobotHardware(robot, FakeRig().buses).init_pwm()


def test_a_spare_board_that_answers_is_also_stopped() -> None:
    rig = FakeRig(boards=("P3", "P4"))
    robot = full_map()
    hw = RobotHardware(robot, rig.buses, sleep=lambda _s: None)
    hw.init_pwm()
    assert hw.present == ["P3", "P4"]
    hw.stop_outputs()
    assert rig.pwm["P4"].asleep


# --- the wire: smbus2, lazily ---------------------------------------------------------- #

class Message:
    def __init__(self, kind: str, address: int, data: bytes) -> None:
        self.kind, self.address, self.data = kind, address, bytes(data)

    def __iter__(self):  # noqa: ANN204
        return iter(self.data)


def fake_smbus2(monkeypatch: pytest.MonkeyPatch) -> list:
    log: list = []

    class SMBus:
        def __init__(self, number: int) -> None:
            self.number = number

        def i2c_rdwr(self, *messages) -> None:  # noqa: ANN002
            log.append(messages)

        def close(self) -> None:
            log.append("closed")

    module = types.ModuleType("smbus2")
    module.SMBus = SMBus
    module.i2c_msg = types.SimpleNamespace(
        write=lambda address, data: Message("write", address, bytes(data)),
        read=lambda address, count: Message("read", address, bytes(range(count))),
    )
    monkeypatch.setitem(sys.modules, "smbus2", module)
    return log


def test_smbus2_a_burst_is_one_message_and_a_register_read_one_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    log = fake_smbus2(monkeypatch)
    bus = Smbus2Bus(1)
    bus.write(0x40, bytes(49))
    assert len(log) == 1
    assert len(log[0]) == 1
    assert log[0][0].kind == "write"
    assert len(log[0][0].data) == 49
    log.clear()
    assert bus.read_reg(0x6B, 0x22, 12) == bytes(range(12))
    assert [m.kind for m in log[0]] == ["write", "read"]  # repeated start
    assert log[0][0].data == bytes([0x22])
    log.clear()
    assert bus.read(0x34, 2) == bytes(range(2))
    assert log[0][0].kind == "read"


def test_no_smbus2_is_a_clear_error_only_when_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "smbus2", None)
    with pytest.raises(HardwareError, match="smbus2"):
        Smbus2Bus(1)


def test_scan_finds_what_answers() -> None:
    rig = FakeRig()
    assert i2c_scan(rig.pwm_bus) == [0x20, 0x40]
    assert i2c_scan(rig.imu_bus) == [0x34, 0x6B]


def test_timing_arithmetic_matches_the_review() -> None:
    assert i2c_seconds(576, 100_000) == pytest.approx(0.05184)
    assert i2c_seconds(576, 400_000) == pytest.approx(0.01296)
    assert i2c_seconds(50, 100_000) == pytest.approx(0.0045)
    assert i2c_seconds(50, 400_000) == pytest.approx(0.001125)


# --- LSM6DS33 ------------------------------------------------------------------------ #

@pytest.mark.parametrize(("ctrl1", "ctrl2", "mg", "mdps"), [
    (0b10000100, 0b10001000, 0.488, 35.0),  # what the library writes, whatever its comments say
    (0b10000000, 0b10000000, 0.061, 8.75),  # what its comments claim
    (0b10001000, 0b10000100, 0.122, 17.5),
    (0b10001100, 0b10001100, 0.244, 70.0),
    (0b10000000, 0b10000010, 0.061, 4.375),  # FS_125
])
def test_the_scale_comes_from_the_range_registers(ctrl1: int, ctrl2: int, mg: float, mdps: float) -> None:
    scale = scale_from_registers(ctrl1, ctrl2)
    assert scale.g_per_lsb == pytest.approx(mg * 1e-3)
    assert scale.rad_s_per_lsb == pytest.approx(math.radians(mdps * 1e-3))


def test_a_powered_down_sensor_is_refused() -> None:
    with pytest.raises(ValueError, match="powered down"):
        scale_from_registers(0x04, 0x88)
    with pytest.raises(ValueError, match="powered down"):
        scale_from_registers(0x84, 0x08)


def test_decode_is_signed_little_endian() -> None:
    """The library builds int(lo | hi << 8) with no sign: a small negative reads about 65535."""
    burst = bytes([0xFF, 0xFF, 0x00, 0x80, 0xFF, 0x7F, 0x01, 0x00, 0xFE, 0xFF, 0x34, 0x12])
    gyro, accel = decode_counts(burst)
    assert gyro.tolist() == [-1.0, -32768.0, 32767.0]
    assert accel.tolist() == [1.0, -2.0, 0x1234]
    with pytest.raises(ValueError, match="12 IMU bytes"):
        decode_counts(bytes(11))


def test_encode_inverts_decode_and_saturates() -> None:
    scale = imu_module.ImuScale(0.488e-3, math.radians(0.035))
    gyro, accel = np.array([0.5, -0.25, 3.0]), np.array([0.01, -0.02, 1.0])
    decoded_gyro, decoded_accel = decode_counts(encode_burst(gyro, accel, scale))
    np.testing.assert_allclose(decoded_gyro * scale.rad_s_per_lsb, gyro, atol=scale.rad_s_per_lsb)
    np.testing.assert_allclose(decoded_accel * scale.g_per_lsb, accel, atol=scale.g_per_lsb)
    big = decode_counts(encode_burst(np.array([1e3, -1e3, 0.0]), np.array([100.0, -100.0, 0.0]), scale))
    assert big[0][:2].tolist() == [32767.0, -32768.0]
    assert big[1][:2].tolist() == [32767.0, -32768.0]


def imu_on_bus(source=None, who_am_i: int = 0x69):  # noqa: ANN001, ANN201
    bus = FakeBus(5)
    device = FakeLsm6ds33(source or (lambda: (np.array([0.1, -0.2, 0.3]), np.array([0.0, 0.01, 1.0]))), who_am_i)
    bus.devices[0x6B] = device
    sleeps: list[float] = []
    return Lsm6ds33(bus, 0x6B, sleeps.append), device, bus, sleeps


def test_imu_init_keeps_the_library_ranges_and_adds_block_update() -> None:
    chip, device, _, sleeps = imu_on_bus()
    scale = chip.init()
    assert device.regs[0x10] == 0b10000100
    assert device.regs[0x11] == 0b10001000
    assert device.regs[0x12] == 0x44
    assert chip.registers == {"CTRL1_XL": 0x84, "CTRL2_G": 0x88, "CTRL3_C": 0x44}
    assert scale.g_per_lsb == pytest.approx(0.488e-3)
    assert sleeps == [hardware.IMU_SETTLE_S]


def test_imu_reads_one_coherent_burst_in_real_units() -> None:
    chip, _, _, _ = imu_on_bus()
    scale = chip.init()
    gyro, accel = decode_counts(chip.read_burst())
    np.testing.assert_allclose(gyro * scale.rad_s_per_lsb, [0.1, -0.2, 0.3], atol=scale.rad_s_per_lsb)
    np.testing.assert_allclose(accel * scale.g_per_lsb, [0.0, 0.01, 1.0], atol=scale.g_per_lsb)


def test_imu_scale_follows_the_chip_not_the_code() -> None:
    """If a flashed version or a stuck write leaves the chip on another range, the read-back
    scale still gives the right physical value."""
    chip, device, bus, _ = imu_on_bus()
    real_write = bus.write

    def stuck(address: int, data: bytes) -> None:
        if data[0] == 0x10 and data[1] != 0:
            data = bytes([0x10, 0b10001000])  # +-4 g, not +-16 g
        real_write(address, data)

    bus.write = stuck
    scale = chip.init()
    assert scale.g_per_lsb == pytest.approx(0.122e-3)
    _, accel = decode_counts(chip.read_burst())
    assert accel[2] * scale.g_per_lsb == pytest.approx(1.0, abs=2e-4)


def test_imu_refuses_another_chip_accepts_the_dso() -> None:
    with pytest.raises(HardwareError, match="WHO_AM_I"):
        imu_on_bus(who_am_i=0x42)[0].init()
    assert imu_on_bus(who_am_i=0x6C)[0].init() is not None


def test_hardware_reports_a_missing_imu_without_raising() -> None:
    rig = FakeRig()
    del rig.imu_bus.devices[0x6B]
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    assert hw.init_imu() is None
    assert "0x6b" in hw.imu_error
    with pytest.raises(OSError, match="no IMU"):
        hw.read_imu()


# --- power, battery, potentiometers ---------------------------------------------------- #

def test_the_default_never_writes_the_expander() -> None:
    rig = FakeRig()
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_pwm()
    ExpanderMonitor(rig.pwm_bus, 0x20).read()
    assert not [w for w in rig.pwm_bus.writes if w[0] == 0x20 and len(w[1]) > 1]


def test_power_good_is_read() -> None:
    rig = FakeRig()
    assert ExpanderMonitor(rig.pwm_bus, 0x20).read()["GPIO"] & 0x0F == 0x0F


def test_the_expander_fallback_repeats_the_library_only_when_asked() -> None:
    rig = FakeRig()
    robot = RobotMap(full_map().joints, expander_init=True)
    RobotHardware(robot, rig.buses, sleep=lambda _s: None).init_pwm()
    device = rig.expander["P3"]
    assert device.regs[0x00] == 0x0F  # bits 0-3 inputs, the power-good lines
    assert device.regs[0x06] == 0xFF
    assert device.regs[0x02] == 0x0F
    writes = [w[1] for w in rig.pwm_bus.writes if w[0] == 0x20 and len(w[1]) > 1]
    assert not [w for w in writes if w[0] == 0x09], "the library writes no pin of the power-good port"


def test_robohat_is_not_instantiated_anywhere() -> None:
    """Its PowerManagement runs `sudo shutdown -h now` under 11.24 V, and every pack
    photographed is 2S, 4S or 1S."""
    for path in (ROOT / "bridge").glob("*.py"):
        code = "\n".join(line for line in path.read_text().splitlines()
                         if not line.lstrip().startswith(("#", "-", "``")))
        assert "Robohat(" not in code, path
        assert "import robohatlib" not in code, path


def test_battery_scale_is_the_librarys() -> None:
    rig = FakeRig()
    rig.adc.battery_volts = 7.8
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_optional()
    assert hw.read_battery() == pytest.approx(7.8, abs=0.02)
    assert rig.imu_bus.writes[0] == (0x34, bytes([0x82, 0x07]))
    assert rig.imu_bus.writes[1] == (0x34, bytes([0x67]))


def test_a_failed_battery_read_is_none_and_counted() -> None:
    rig = FakeRig()
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_optional()
    rig.imu_bus.fail_reads = 1
    assert hw.read_battery() is None
    assert hw.optional_failures["battery"] == 1
    assert hw.read_battery() is not None


def test_no_battery_adc_is_no_problem() -> None:
    rig = FakeRig()
    del rig.imu_bus.devices[0x34]
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda _s: None)
    hw.init_optional()
    assert hw.read_battery() is None


def test_pots_follow_the_library_protocol_and_the_map() -> None:
    rig = FakeRig()
    robot = RobotMap(full_map().joints, imu=ImuConfig(verified=True), pots=True)
    hw = RobotHardware(robot, rig.buses, rig.spi_factory, sleep=lambda _s: None)
    hw.init_pwm()
    hw.init_optional()
    rig.spi_factory(0, 0).angles = [100.0 + c for c in range(16)]
    volts = hw.read_pots()
    assert volts.shape == (NUM_JOINTS,)
    measured = robot.pot_targets(volts)
    expected = np.radians(np.arange(12) + 100.0 - 90.0)
    np.testing.assert_allclose(measured, expected, atol=math.radians(0.2))


def test_failed_pots_are_none_and_counted() -> None:
    class Dead:
        def xfer(self, data: list[int]) -> list[int]:  # noqa: ARG002
            raise OSError("spi")

    rig = FakeRig()
    robot = RobotMap(full_map().joints, pots=True)
    hw = RobotHardware(robot, rig.buses, lambda _b, _c: Dead(), sleep=lambda _s: None)
    hw.init_optional()
    assert hw.pots == {}
    assert hw.read_pots() is None
    assert hw.optional_failures["pots"] == 1


def test_max11137_commands_are_the_librarys() -> None:
    class Spi:
        def __init__(self) -> None:
            self.words: list[int] = []

        def xfer(self, data: list[int]) -> list[int]:
            self.words.append(data[0] << 8 | data[1])
            return [len(self.words) % 16 << 4, 0x10]

    spi = Spi()
    adc = Max11137(spi, sleep=lambda _s: None)
    assert spi.words == [0x83D8, 0x9FF8, 0xA7F8, 0xAFF8]
    spi.words.clear()
    assert len(adc.read_volts()) == 16
    assert spi.words[0] == 0x1F86
    assert spi.words[1:] == [0] * 16


def test_fake_battery_adc_answers_a_multi_write() -> None:
    assert isinstance(FakeMax11607(9.0).read(2), bytes)
    assert fake_hw.fake_robot_map().unverified() == []


# --- the stop, as reviewed 31 Oct: fake chips, the real chip's timing is the lab's -------- #

def test_the_stop_asserts_mode2_first_and_waits_a_pwm_period_before_sleep() -> None:
    rig = FakeRig()
    events: list[object] = []
    hw = RobotHardware(full_map(), rig.buses, sleep=lambda s: events.append(("sleep", s)))
    real_write = rig.pwm_bus.write

    def write(address: int, data: bytes) -> None:
        if address == ADDRESS:
            events.append(bytes(data))
        real_write(address, data)

    rig.pwm_bus.write = write
    assert hw.stop_outputs() == []
    assert events[0] == bytes([0x01, 0x14])
    assert events[1:3] == [bytes([0xFB, 0x10]), bytes([0xFD, 0x00])]
    assert events[3][0] == "sleep"
    assert events[3][1] > 0.020, "one 20 ms PWM period between pins low and sleep"
    assert events[4] == bytes([0x00, 0x30])


def test_the_stop_leaves_pins_low_on_a_chip_another_driver_left_without_invrt() -> None:
    rig = FakeRig()
    device = rig.pwm["P3"]
    device.regs[0x00], device.regs[0x01] = 0x20, 0x04
    assert RobotHardware(RobotMap({}), rig.buses, sleep=lambda _s: None).stop_outputs() == []
    assert [device.pin_constant(c) for c in range(16)] == ["low"] * 16


def test_a_stop_no_chip_acknowledged_is_a_failure_without_a_map() -> None:
    rig = FakeRig()
    rig.pwm_bus.fail_all_writes = True
    hw = RobotHardware(RobotMap({}), rig.buses, sleep=lambda _s: None)
    failures = hw.stop_outputs()
    assert failures
    assert "no PWM chip acknowledged" in failures[0]
    assert hw.stop_answered == {"P3": False, "P4": False}


def test_a_spare_board_that_is_not_there_is_no_failure_but_is_named() -> None:
    hw = RobotHardware(RobotMap({}), FakeRig().buses, sleep=lambda _s: None)
    assert hw.stop_outputs() == []
    assert hw.stop_answered == {"P3": True, "P4": False}


def test_a_spare_board_that_answers_part_of_the_stop_is_a_failure() -> None:
    rig = FakeRig(boards=("P3", "P4"))
    real_write = rig.pwm_bus.write

    def write(address: int, data: bytes) -> None:
        if address == 0x41 and data[0] == 0x00:
            raise OSError(121, "nack")
        real_write(address, data)

    rig.pwm_bus.write = write
    failures = RobotHardware(RobotMap({}), rig.buses, sleep=lambda _s: None).stop_outputs()
    assert len(failures) == 1
    assert failures[0].startswith("P4: sleep")


def test_a_mapped_board_on_a_bus_that_is_not_open_is_a_failure() -> None:
    rig = FakeRig()
    robot = RobotMap({"L1_hip": JointMap("L1_hip", "P4", 0, 1)},
                     boards={"P3": DEFAULT_BOARDS["P3"], "P4": BoardConfig("P4", i2c_bus=3, pwm_address=0x41, expander_address=0x21)})
    failures = RobotHardware(robot, rig.buses, sleep=lambda _s: None).stop_outputs()
    assert failures == ["P4: no I2C bus 3 to reach it"]


def test_only_the_pwm_buses_are_opened_for_a_stop_and_a_failure_is_not_an_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    opened = []

    def smbus(number: int) -> str:
        opened.append(number)
        if number == 7:
            raise FileNotFoundError(2, "/dev/i2c-7")
        return f"bus {number}"

    monkeypatch.setattr(hardware, "Smbus2Bus", smbus)
    buses, errors = hardware.open_pwm_buses(RobotMap({}))
    assert opened == [1]
    assert buses == {1: "bus 1"}
    assert errors == {}
    boards = {"P3": DEFAULT_BOARDS["P3"], "P4": BoardConfig("P4", i2c_bus=7, pwm_address=0x41, expander_address=0x21)}
    buses, errors = hardware.open_pwm_buses(RobotMap({}, boards=boards))
    assert list(buses) == [1]
    assert "i2c-7" in errors[7]


# --- what is on the bus ----------------------------------------------------------------- #

@pytest.mark.parametrize("channel", [16, 60, 61, -1])
def test_a_channel_outside_the_chip_never_reaches_a_register(channel: int) -> None:
    """Channel 61 would be ALL_LED: all 16 outputs."""
    chip, _, bus, _ = chip_on_bus()
    bus.writes.clear()
    with pytest.raises(ValueError, match="channels 0-15"):
        chip.set_pulses({channel: 1500.0})
    with pytest.raises(ValueError, match="channels 0-15"):
        chip.set_pulses({0: 1500.0, channel: 1500.0} if channel > 0 else {channel: 1500.0})
    with pytest.raises(ValueError, match="channels 0-15"):
        chip.clear_channel(channel)
    assert bus.writes == []


def fake_proc(root: Path, pid: int, cmdline: str, holds: tuple[str, ...] = ()) -> None:
    folder = root / str(pid)
    (folder / "fd").mkdir(parents=True)
    (folder / "cmdline").write_bytes(cmdline.replace(" ", "\0").encode() + b"\0")
    for number, target in enumerate(holds):
        (folder / "fd" / str(number)).symlink_to(target)


def test_another_program_on_the_bus_is_found_by_its_open_file_under_any_name(tmp_path: Path) -> None:
    fake_proc(tmp_path, 100, "python3 my_script.py", ("/dev/null", "/dev/i2c-1"))
    fake_proc(tmp_path, 101, "python3 other.py", ("/dev/null", "/dev/i2c-9"))
    fake_proc(tmp_path, 102, "python3 robohat_demo.py")
    fake_proc(tmp_path, 103, "vim notes.txt", ("/dev/null",))
    (tmp_path / "self").mkdir()
    found = sorted(hardware.other_bus_users((1, 5), tmp_path))
    assert len(found) == 2
    assert "my_script.py" in found[0]
    assert "/dev/i2c-1" in found[0]
    assert "robohat_demo" in found[1]


def test_no_proc_means_nobody_found(tmp_path: Path) -> None:
    assert hardware.other_bus_users((1, 5), tmp_path / "absent") == []


@pytest.mark.parametrize("register", [0x10, 0x11], ids=["CTRL1_XL", "CTRL2_G"])
def test_the_imu_registers_are_read_back(register: int) -> None:
    chip, device = imu_on_bus()[:2]
    chip.init()
    assert chip.registers_intact()
    device.regs[register] = 0
    assert not chip.registers_intact()


def test_this_process_is_not_another_program_on_the_bus(tmp_path: Path) -> None:
    """The tools hold the buses themselves when they look."""
    fake_proc(tmp_path, os.getpid(), "python3 -m bridge.lab check", ("/dev/i2c-1",))
    assert hardware.other_bus_users((1, 5), tmp_path) == []
    fake_proc(tmp_path, os.getpid() + 1, "python3 other.py", ("/dev/i2c-1",))
    assert len(hardware.other_bus_users((1, 5), tmp_path)) == 1


# --- the robot file: boards that are not where the library's defaults say ---------------------- #

def robot_with_boards(boards: dict) -> RobotMap:
    return RobotMap.from_dict({"boards": boards})


def test_a_partial_entry_keeps_that_boards_own_defaults() -> None:
    """P3 and P4 swapped by their DIP switches: one key each, the rest stays each board's own."""
    robot = robot_with_boards({"P3": {"pwm_address": 0x41}, "P4": {"pwm_address": 0x40}})
    assert (robot.boards["P3"].pwm_address, robot.boards["P4"].pwm_address) == (0x41, 0x40)
    assert (robot.boards["P3"].expander_address, robot.boards["P4"].expander_address) == (0x20, 0x21)
    assert (robot.boards["P3"].spi_cs, robot.boards["P4"].spi_cs) == (0, 1)


def test_a_one_board_robot_at_the_other_address_says_what_to_write() -> None:
    with pytest.raises(RobotFileError, match=r'both at 0x41.*"P4": null'):
        robot_with_boards({"P3": {"pwm_address": 0x41}})
    robot = robot_with_boards({"P3": {"pwm_address": 0x41}, "P4": None})
    assert list(robot.boards) == ["P3"]
    assert robot.boards["P3"].pwm_address == 0x41


def test_a_disabled_board_stays_disabled_through_a_save(tmp_path: Path) -> None:
    """`identify` and `imu` save the file: a board taken out must not come back on the next load."""
    path = tmp_path / "robot.json"
    robot_with_boards({"P3": {"pwm_address": 0x41}, "P4": None}).save(path)
    again = RobotMap.load(path)
    assert list(again.boards) == ["P3"]
    assert again.boards["P3"].pwm_address == 0x41
    assert again.to_dict() == RobotMap.load(path).to_dict()


def test_an_ordinary_robot_file_loads_as_before() -> None:
    plain = RobotMap.from_dict({})
    assert plain.boards == DEFAULT_BOARDS
    assert RobotMap.from_dict(plain.to_dict()).boards == DEFAULT_BOARDS
    assert "null" not in json.dumps(plain.to_dict()["boards"])
    assert RobotMap.load(EXAMPLE).boards == DEFAULT_BOARDS


@pytest.mark.parametrize(("boards", "word"), [
    ({"P5": {"pwm_address": 0x40}}, "both at 0x40"),  # a new board has no defaults of its own to fall back on
    ({"P3": None, "P4": None}, "at least one board"),
    ({"P9": None}, "no default"),
])
def test_what_the_boards_section_still_refuses(boards: dict, word: str) -> None:
    with pytest.raises(RobotFileError, match=word):
        robot_with_boards(boards)


def test_a_joint_on_a_disabled_board_is_refused() -> None:
    with pytest.raises(RobotFileError, match="unknown board"):
        RobotMap.from_dict({"boards": {"P4": None}, "joints": {"L1_hip": {"board": "P4", "channel": 0, "sign": 1}}})


def test_a_new_board_can_replace_a_disabled_one() -> None:
    robot = robot_with_boards({"P3": None, "P5": {"pwm_address": 0x40}})
    assert sorted(robot.boards) == ["P4", "P5"]


# --- the robot file ------------------------------------------------------------------- #

@pytest.mark.parametrize(("change", "word"), [
    ({"imu": {"verified": "false"}}, "verified"),
    ({"imu": {"address": "0x6b"}}, "address"),
    ({"imu": {"i2c_bus": 5.5}}, "i2c_bus"),
    ({"imu": []}, "imu must be"),
    ({"expander_init": "false"}, "expander_init"),
    ({"pots": "no"}, "pots"),
    ({"boards": []}, "boards must be"),
    ({"boards": {"P3": 7}}, "must be an object"),
    ({"boards": {"P3": {"pwm_address": 999}}}, "pwm_address"),
    ({"boards": {"P3": {"i2c_bus": "1"}}}, "i2c_bus"),
    ({"boards": {"P3": {"spi_cs": True}}}, "spi_cs"),
    ({"boards": {"P3": {"nonsense": 1}}}, "nonsense"),
    ({"boards": {"P4": {"pwm_address": 64}}}, "both at 0x40"),
    ({"boards": {"P3": {"expander_address": 64}}}, "both at 0x40"),
    ({"boards": {"P3": {"i2c_bus": 5, "pwm_address": 107}}}, "the IMU"),
    ({"battery_min_volts": float("nan")}, "battery_min_volts"),
    ({"notes": "a note"}, "notes"),
    ({"joints": {"L1_hip": {"board": [], "channel": 0, "sign": 1}}}, "board must be"),
    ({"joints": {"L1_hip": {"board": "P3", "channel": 0, "sign": 1, "pot_per_volt": "x"}}}, "pot_per_volt"),
])
def test_only_what_the_robot_file_means_is_accepted(change: dict, word: str, tmp_path: Path) -> None:
    path = tmp_path / "robot.json"
    path.write_text(json.dumps(change))
    with pytest.raises(RobotFileError, match=word):
        RobotMap.load(path)


def test_two_boards_on_one_address_are_refused_even_with_joints_on_different_names() -> None:
    boards = {"P3": BoardConfig("P3", pwm_address=0x40, expander_address=0x20),
              "P4": BoardConfig("P4", pwm_address=0x40, expander_address=0x21)}
    with pytest.raises(RobotFileError, match="both at 0x40"):
        RobotMap({}, boards=boards)


def test_the_same_address_on_another_bus_is_fine() -> None:
    boards = {"P3": BoardConfig("P3", pwm_address=0x40, expander_address=0x20),
              "P4": BoardConfig("P4", i2c_bus=3, pwm_address=0x40, expander_address=0x20)}
    assert RobotMap({}, boards=boards).boards["P4"].i2c_bus == 3


def test_a_new_joint_replaces_a_guess_on_its_channel_but_not_a_verified_one() -> None:
    robot = RobotMap({"L2_hip": JointMap("L2_hip", "P3", 3, 1), "R1_knee": JointMap("R1_knee", "P3", 8, 1)})
    robot = robot.with_joint(JointMap("R1_knee", "P3", 3, 1, verified=True))
    assert list(robot.joints) == ["R1_knee"]
    assert robot.joints["R1_knee"].channel == 3
    assert robot.on_channel("P3", 3).name == "R1_knee"
    assert robot.on_channel("P3", 8) is None
    with pytest.raises(RobotFileError, match="both on P3 channel 3"):
        robot.with_joint(JointMap("L2_hip", "P3", 3, 1))
