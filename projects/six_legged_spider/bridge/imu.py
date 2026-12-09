"""From the LSM6DS33's registers to what the gait reads, in the simulator's conventions.

Conventions (``NeuralController.observe``, ``PerLegController.observe``, ``_rollout``):
body x = right, y = forward, z = up.

- gravity: the unit gravity DIRECTION in the body frame, (0, 0, -1) when level. Nose up
  makes its y negative; right side down makes its x positive.
- gyro: the turning rate in the body frame, right-handed, rad/s. Nose up is +x, right side
  down is +y, a left turn is +z.
- heading: rad turned since the start, left positive: gyro z integrated after a rest
  average, zero at the start pose.

An accelerometer reads specific force, +1 g on its up axis at rest, so tilt = MINUS the
accelerometer's direction. The tilt is fused, not the raw accelerometer: while walking the
body's own accelerations are 1-4 x ``TILT_SCALE`` (``NeuralController.observe``).

The registers: ST LSM6DS33 datasheet DocID027423 Rev 4 (FS encodings table 43 / 47,
sensitivities table 3, read 31 Oct). The library's ``get_acceleration`` / ``get_gyro`` have
no sign handling and return counts x 0.1; none of that is used here. The ranges are read
back from the chip, not taken from anybody's comments.

The IMU's mount in the head unit, its noise on the walking robot and the filter's real
performance are (assumption) until the lab: tested against the simulator only.

Runs on the Pi: standard library and numpy only.
"""

from __future__ import annotations

import itertools
import math
from typing import NamedTuple

import numpy as np

from bridge.gait import Sensors

# LSM6DS33 registers (library and datasheet agree on these addresses).
WHO_AM_I = 0x0F
WHO_AM_I_LSM6DS33 = 0x69
WHO_AM_I_LSM6DSO = 0x6C  # the library's register table also names this chip; same output map
CTRL1_XL = 0x10
CTRL2_G = 0x11
CTRL3_C = 0x12
OUTX_L_G = 0x22  # gyro x, y, z then accelerometer x, y, z: 12 consecutive bytes, one coherent read
OUTPUT_BYTES = 12

ACCEL_MG_PER_LSB = {0b00: 0.061, 0b01: 0.488, 0b10: 0.122, 0b11: 0.244}  # by FS_XL: 2, 16, 4, 8 g
GYRO_MDPS_PER_LSB = {0b00: 8.75, 0b01: 17.50, 0b10: 35.0, 0b11: 70.0}  # by FS_G: 245, 500, 1000, 2000 dps
GYRO_125_MDPS_PER_LSB = 4.375


class ImuScale(NamedTuple):
    """What one count means, from the chip's own range registers."""

    g_per_lsb: float
    rad_s_per_lsb: float


def scale_from_registers(ctrl1_xl: int, ctrl2_g: int) -> ImuScale:
    """The units the chip is actually set to.

    Raises
    ------
    ValueError
        If either sensor is powered down (ODR = 0): its outputs mean nothing.
    """
    if ctrl1_xl >> 4 == 0 or ctrl2_g >> 4 == 0:
        msg = f"IMU powered down: CTRL1_XL = {ctrl1_xl:#04x}, CTRL2_G = {ctrl2_g:#04x}"
        raise ValueError(msg)
    accel = ACCEL_MG_PER_LSB[(ctrl1_xl >> 2) & 0b11]
    gyro = GYRO_125_MDPS_PER_LSB if ctrl2_g & 0b10 else GYRO_MDPS_PER_LSB[(ctrl2_g >> 2) & 0b11]
    return ImuScale(accel * 1e-3, math.radians(gyro * 1e-3))


def decode_counts(burst: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Signed gyro and accelerometer counts from the 12 bytes at ``OUTX_L_G``:
    little-endian two's complement (BLE = 0)."""
    if len(burst) != OUTPUT_BYTES:
        msg = f"expected {OUTPUT_BYTES} IMU bytes, got {len(burst)}"
        raise ValueError(msg)
    counts = np.frombuffer(bytes(burst), dtype="<i2").astype(float)
    return counts[:3], counts[3:]


class ImuReading(NamedTuple):
    """One sample in the body frame, with the raw counts for the log."""

    gyro_counts: np.ndarray  # chip frame
    accel_counts: np.ndarray  # chip frame
    accel_g: np.ndarray  # body frame, specific force in g
    gyro_rad_s: np.ndarray  # body frame


class ImuConverter:
    """Raw bytes to body-frame units through the configured mount."""

    def __init__(self, body_from_chip: np.ndarray, scale: ImuScale) -> None:
        self.body_from_chip = np.asarray(body_from_chip, dtype=float)
        self.scale = scale

    def convert(self, burst: bytes) -> ImuReading:
        gyro, accel = decode_counts(burst)
        return ImuReading(
            gyro, accel,
            self.body_from_chip @ (accel * self.scale.g_per_lsb),
            self.body_from_chip @ (gyro * self.scale.rad_s_per_lsb),
        )


# The filter: a slow pull towards the accelerometer, none while the body is far from 1 g.
# Chosen on race-ds-legs on the simulated race course (nominal + 2 random, RAW mode): gravity
# x, y error rms 0.037 / 0.024 / 0.012 / 0.018 / 0.032 at 0.3 / 1 / 3 / 10 / 30 s. The real
# robot's vibration is not in that (assumption): the lab's logs can re-pick it.
TILT_TIME_CONSTANT_S = 3.0
ACCEL_TRUST_FULL_G = 0.05  # |specific force| within this of 1 g: full correction
ACCEL_TRUST_NONE_G = 0.35  # beyond this: gyro only
REST_MIN_UP = 0.5  # cos of 60 deg: a start pose further from level than this is a wrong mount


class ImuFilter:
    """Complementary filter of gyro and accelerometer, plus the integrated heading.

    ``calibrate`` takes the rest samples: their mean gyro is the bias, their mean
    accelerometer the start tilt. With ``zero_tilt`` the start pose reads level, which
    also removes a small mount error (lever 6: zero on the mat at the start pose); the
    floor there is assumed level (assumption).
    """

    def __init__(self, time_constant: float = TILT_TIME_CONSTANT_S, *, zero_tilt: bool = True) -> None:
        self.time_constant = time_constant
        self.zero_tilt = zero_tilt
        self.reset()

    def reset(self) -> None:
        self.gravity = np.array([0.0, 0.0, -1.0])
        self.bias = np.zeros(3)
        self.heading = 0.0
        self._tilt_zero = np.zeros(2)
        self._last_gyro: np.ndarray | None = None
        self._unintegrated = 0.0  # s since the last good sample, across failed reads

    def calibrate(self, readings: list[ImuReading]) -> None:
        """Start from the rest pose: heading 0, gravity from the mean accelerometer.

        Raises
        ------
        ValueError
            No samples, or a mean that cannot be gravity (dead sensor, wrong scale).
        """
        if not readings:
            msg = "no rest samples"
            raise ValueError(msg)
        accel = np.mean([r.accel_g for r in readings], axis=0)
        norm = float(np.linalg.norm(accel))
        if not 0.5 < norm < 1.5:
            msg = f"rest accelerometer reads {norm:.3f} g, not about 1 g: {accel.tolist()}"
            raise ValueError(msg)
        if accel[2] / norm < REST_MIN_UP:
            msg = (f"at rest the body's z axis is not up (specific force {accel.tolist()} g): "
                   "the mount is wrong, or the robot is not standing level")
            raise ValueError(msg)
        self.reset()
        self.bias = np.mean([r.gyro_rad_s for r in readings], axis=0)
        self.gravity = -accel / norm
        self._tilt_zero = self.gravity[:2].copy() if self.zero_tilt else np.zeros(2)

    def update(self, reading: ImuReading | None, dt: float) -> Sensors:
        """One tick, ``dt`` s after the last one. ``None`` (a failed read) holds the state and
        reports no rotation; its time is not lost: the next good sample integrates over the
        whole gap, so heading and tilt do not fall behind by rate x dt per failed read."""
        if reading is None:
            self._unintegrated += dt
            return self.sensors(np.zeros(3))
        gyro = reading.gyro_rad_s - self.bias
        dt += self._unintegrated
        self._unintegrated = 0.0
        if dt > 0:
            # Trapezoid over the interval when the previous sample exists.
            mean = gyro if self._last_gyro is None else 0.5 * (gyro + self._last_gyro)
            # A world-fixed vector seen from the rotating body: d/dt g = g x w.
            self.gravity = self.gravity + dt * np.cross(self.gravity, mean)
            self.heading += dt * float(mean[2])
            self.gravity = self._corrected(self.gravity, reading.accel_g, dt)
        self._last_gyro = gyro
        return self.sensors(gyro)

    def _corrected(self, gravity: np.ndarray, accel: np.ndarray, dt: float) -> np.ndarray:
        norm = float(np.linalg.norm(accel))
        off = abs(norm - 1.0)
        trust = float(np.clip((ACCEL_TRUST_NONE_G - off) / (ACCEL_TRUST_NONE_G - ACCEL_TRUST_FULL_G), 0.0, 1.0))
        if trust > 0.0:
            gravity = gravity + min(1.0, trust * dt / self.time_constant) * (-accel / norm - gravity)
        return gravity / np.linalg.norm(gravity)

    def sensors(self, gyro: np.ndarray) -> Sensors:
        return Sensors(self.gravity[:2] - self._tilt_zero, gyro, self.heading)

    def tilt_deg(self) -> float:
        """The body's angle from level, by the fused gravity (not zeroed)."""
        return math.degrees(math.acos(float(np.clip(-self.gravity[2], -1.0, 1.0))))


def rest_quality(readings: list[ImuReading]) -> tuple[float, float, float]:
    """(mean |accel| in g, accel std in g, gyro std in rad/s) over rest samples."""
    accel = np.array([r.accel_g for r in readings])
    gyro = np.array([r.gyro_rad_s for r in readings])
    return (float(np.linalg.norm(accel.mean(axis=0))), float(accel.std(axis=0).max()),
            float(gyro.std(axis=0).max()))


REST_MAX_ACCEL_STD_G = 0.03
REST_MAX_GYRO_STD_RAD_S = 0.03
REST_MAX_GYRO_MEAN_RAD_S = 0.5  # a steady turn has no std; the chip's zero level is about 0.17 (table 3)
ONE_G_TOLERANCE = 0.08  # the zero-g offset alone is typically +-40 mg per axis (table 3)


def is_frozen(readings: list[ImuReading]) -> bool:
    """Not one count changed: a chip with noise does not do that, so its registers are stale."""
    if len(readings) < 2:
        return False
    counts = np.array([np.concatenate([r.gyro_counts, r.accel_counts]) for r in readings])
    return bool((counts == counts[0]).all())


def is_at_rest(readings: list[ImuReading]) -> bool:
    """Whether these samples look like a robot nobody is touching: thresholds (assumption)
    well above the chip's noise density, to be checked against the lab's rest values. A frozen
    window is not rest: its zero std says the chip stopped, not the robot."""
    if is_frozen(readings):
        return False
    norm, accel_std, gyro_std = rest_quality(readings)
    gyro_mean = float(np.abs(np.mean([r.gyro_rad_s for r in readings], axis=0)).max())
    return (abs(norm - 1.0) < ONE_G_TOLERANCE and accel_std < REST_MAX_ACCEL_STD_G
            and gyro_std < REST_MAX_GYRO_STD_RAD_S and gyro_mean < REST_MAX_GYRO_MEAN_RAD_S)


def estimate_mount(rest_accel_chip: np.ndarray, nose_up_accel_chip: np.ndarray) -> np.ndarray:
    """``body_from_chip`` from two static poses, in chip-frame specific force: level, and
    with the nose lifted. Level says which chip direction is up; lifting the nose moves
    the reading towards forward (y of specific force = +sin(pitch)). A hand lift is not pure
    pitch, and this turns its sideways share into yaw (20 deg nose + 7 deg sideways = 18.5 deg
    of yaw): use ``snap_mount`` before believing it.

    Raises
    ------
    ValueError
        If the two poses are too close to tell a direction (under about 5 degrees).
    """
    up = np.asarray(rest_accel_chip, dtype=float)
    up = up / np.linalg.norm(up)
    lifted = np.asarray(nose_up_accel_chip, dtype=float)
    lifted = lifted / np.linalg.norm(lifted)
    forward = lifted - (lifted @ up) * up
    size = float(np.linalg.norm(forward))
    if size < math.sin(math.radians(5.0)):
        msg = f"the two poses differ by only {math.degrees(math.asin(min(size, 1.0))):.1f} deg"
        raise ValueError(msg)
    forward = forward / size
    right = np.cross(forward, up)
    return np.vstack([right, forward, up])


def snap_mount(estimate: np.ndarray) -> tuple[np.ndarray, float]:
    """The right-angle mount (a proper rotation with every entry 0 or +-1) nearest to
    ``estimate``, and how many degrees away it is. A board in the head unit at multiples of
    90 degrees is (assumption), which the lab must confirm; the answer is exact, so it also
    survives ``mapping``'s orthogonality check, which a rounded estimate may not."""
    estimate = np.asarray(estimate, dtype=float)
    best, best_trace = None, -math.inf
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            candidate = np.zeros((3, 3))
            candidate[range(3), order] = signs
            if np.linalg.det(candidate) < 0:
                continue
            trace = float(np.trace(candidate.T @ estimate))
            if trace > best_trace:
                best, best_trace = candidate, trace
    angle = math.degrees(math.acos(min(1.0, max(-1.0, (best_trace - 1.0) / 2.0))))
    return best, angle
