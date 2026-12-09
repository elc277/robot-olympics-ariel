"""Measured robot and floor values: the "Measure & Calibrate" step.

A calibration file is a JSON object; every key is optional and keys starting
with ``_`` are ignored (use them for notes), also inside ``terrain_friction``::

    {
      "servo_kp": 12.0,             # N m/rad, from a step response
      "servo_kv": 0.25,             # N m s/rad
      "servo_torque_limit": 1.32,   # N m, stall torque
      "servo_armature": 0.005,      # kg m^2, gearbox: rotor inertia x ratio^2
      "servo_frictionloss": 0.1,    # N m, gear friction
      "max_joint_speed": 5.8,       # rad/s, no-load speed
      "control_delay": 0.03,        # s, command to motion (2 ms resolution)
      "payload_mass": 0.25,         # kg on the core: battery, electronics
      "terrain_friction": {"linoleum": 0.35, "carpet": 0.8, "rugged_carpet": 0.8}
    }

``terrain_friction`` is the friction of the bare module plastic on each floor;
it applies to every robot/floor contact. Feet of another material are
``foot_friction_scale`` (foot block / plastic block on the same floor). The
``course`` preset has no friction of its own: it is built from the surfaces
of its sections (``linoleum``, ``carpet``, ``flat``), so calibrate those by
name and every course section takes its surface's value.

Every key present overrides the run's own value. ``evolve``, ``replay`` and
``report`` accept the file with ``--calibration FILE``. ``evolve`` stores it in
the run's ``config.json`` and ``best.json``, so a run replays with the
calibration it was evolved with (also on floors it was not evolved on) unless
another one is given, and branches keep it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from hexapod.simulation import SimConfig, _is_number
from hexapod.terrain import TERRAINS, Terrain

SIM_KEYS = (
    "servo_kp",
    "servo_kv",
    "servo_torque_limit",
    "servo_armature",
    "servo_frictionloss",
    "max_joint_speed",
    "control_delay",
    "control_hz",
    "payload_mass",
    "foot_friction_scale",
)
NULLABLE_KEYS = ("servo_torque_limit", "max_joint_speed")  # null = unlimited


@dataclass(frozen=True)
class Calibration:
    sim: dict[str, float | None]
    terrain_friction: dict[str, float]
    source: str

    def apply_to_sim(self, sim: SimConfig) -> SimConfig:
        return replace(sim, **self.sim)

    def apply_to_terrain(self, terrain: Terrain) -> Terrain:
        if terrain.is_course:
            # A course carries its sections' surfaces: calibrate each by name.
            sections = tuple(self.apply_to_terrain(section) for section in terrain.sections)
            return terrain if sections == terrain.sections else terrain.with_sections(sections)
        friction = self.terrain_friction.get(terrain.name)
        return terrain if friction is None else replace(terrain, friction=friction)

    def to_dict(self) -> dict:
        return {**self.sim, "terrain_friction": dict(self.terrain_friction),
                "_source": self.source}

    @classmethod
    def from_dict(cls, data: object, source: str | None = None) -> Calibration:
        """Check and read a calibration (a file's content or ``to_dict()``).

        Raises
        ------
        ValueError
            If it holds unknown keys or invalid values.
        """
        if not isinstance(data, dict):
            msg = f"calibration {source} must hold a JSON object"
            raise ValueError(msg)  # noqa: TRY004 - reported as a bad file
        if source is None:
            source = str(data.get("_source", "stored calibration"))
        data = _without_notes(data)
        frictions = data.pop("terrain_friction", None)
        frictions = {} if frictions is None else frictions
        if not isinstance(frictions, dict):
            msg = f"terrain_friction must be an object of floor: friction, got {frictions!r}"
            raise ValueError(msg)  # noqa: TRY004 - reported as a bad file
        frictions = _without_notes(frictions)
        unknown = sorted(set(data) - set(SIM_KEYS))
        if unknown:
            msg = f"unknown calibration keys {unknown}; known: {sorted(SIM_KEYS)} and terrain_friction"
            raise ValueError(msg)
        for name, terrain in TERRAINS.items():
            if name in frictions and terrain.is_course:
                sections = [section.name for section in terrain.sections]
                msg = (f"terrain_friction[{name!r}]: a course has no friction of its own; "
                       f"calibrate its sections by name ({', '.join(sections)})")
                raise ValueError(msg)
        unknown_terrains = sorted(set(frictions) - calibratable_floors())
        if unknown_terrains:
            msg = f"unknown terrains in terrain_friction: {unknown_terrains}"
            raise ValueError(msg)
        for name, value in frictions.items():
            if not (_is_number(value) and math.isfinite(value) and value > 0):
                msg = f"terrain_friction[{name!r}] must be a positive number, got {value!r}"
                raise ValueError(msg)
        for key, value in data.items():
            if not (_is_number(value) or (value is None and key in NULLABLE_KEYS)):
                allowed = "a number or null" if key in NULLABLE_KEYS else "a number"
                msg = f"calibration {key} must be {allowed}, got {value!r}"
                raise ValueError(msg)

        sim = {key: data[key] for key in SIM_KEYS if key in data}
        replace(SimConfig(), **sim)  # checks the ranges
        return cls(sim=sim, terrain_friction=dict(frictions), source=source)


def calibratable_floors() -> set[str]:
    """The floor names a calibration may list: every single-surface preset
    and the section names of the course presets (today the same set)."""
    names: set[str] = set()
    for name, terrain in TERRAINS.items():
        if terrain.is_course:
            names.update(section.name for section in terrain.sections)
        else:
            names.add(name)
    return names


def _without_notes(data: dict) -> dict:
    return {key: value for key, value in data.items()
            if not (isinstance(key, str) and key.startswith("_"))}


def load_calibration(path: Path) -> Calibration:
    """Read and check a calibration file.

    Raises
    ------
    ValueError
        If the file is unreadable or holds unknown keys or invalid values.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        msg = f"cannot read calibration {path}: {error}"
        raise ValueError(msg) from error
    return Calibration.from_dict(data, source=str(path))
