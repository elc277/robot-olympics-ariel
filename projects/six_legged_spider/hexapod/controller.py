"""Gait genome and CPG controllers for the hexapod.

The evolutionary algorithm works on a flat genome ``x`` in ``[-1, 1]^D``.
``GaitEncoding.decode`` turns it into ``GaitParams``: one frequency, one duty
factor and, per joint, an amplitude, an offset and a phase relationship.
``x = encoding.prior()`` is a plain tripod gait, so evolution starts from a
sensible walking pattern instead of from noise.

Joint targets use *normalised* signs, identical on both sides of the body:

* hip  > 0 : foot swings forward
* knee > 0 : foot lifts up (knee < 0 pushes the foot down / raises the body)

``HexapodSim`` maps these onto the actual servo directions.

Two oscillator backends consume the same ``GaitParams``:

* ``OscillatorController`` - closed-form phase oscillators (fast, stateless).
* ``NaCPGController``      - ARIEL's ``NaCPG`` network of coupled oscillators.

A non-CPG alternative evolves the weights of a small neural network instead
(``NeuralEncoding`` -> ``NeuralParams`` -> ``NeuralController``): it reads
only sensors the real robot can have (the IMU and its own previous commands,
plus a clock unless it is the ``neural-noclock`` variant). Use
``encoding_for(controller, symmetry)`` to get the right encoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from hexapod.morphology import LEG_NAMES, NUM_JOINTS, NUM_LEGS, TRIPOD_A

HIP, KNEE = 0, 1
SYMMETRIES = ("bilateral", "none", "tripod")


class ModularVariant(NamedTuple):
    """What a shared per-leg network (``ModularNeuralController``) reads.

    ``clock``: ``"tripod"`` (each leg's clock at its tripod phase),
    ``"alternate"`` (left legs at 0, right legs half a cycle later, like the
    bilateral CPG; the rows must find their timing), ``"sync"`` (one clock
    for all legs) or ``None``. ``side``: a +-1 input saying which side the
    leg is on. ``contacts``: foot switches. ``leaky``: the commands follow
    the network's output with an evolved time constant instead of jumping to
    it, which gives a clockless network a slow state to build a rhythm from.
    """

    clock: str | None
    side: bool
    contacts: bool
    leaky: bool = False


# Ordered from the most built-in timing to none.
MODULAR_CONTROLLERS: dict[str, ModularVariant] = {
    "neural-legs": ModularVariant("tripod", side=False, contacts=False),
    "neural-legs-alternate": ModularVariant("alternate", side=False, contacts=False),
    "neural-legs-sync": ModularVariant("sync", side=True, contacts=False),
    "neural-legs-noclock": ModularVariant(None, side=True, contacts=False),
    "neural-legs-leaky": ModularVariant(None, side=True, contacts=False, leaky=True),
    "neural-legs-contact": ModularVariant(None, side=True, contacts=True),
}
NEURAL_CONTROLLERS = ("neural", "neural-noclock", *MODULAR_CONTROLLERS)
CONTROLLERS = ("oscillator", "nacpg", *NEURAL_CONTROLLERS)

# Leg-clock phase of each leg in a tripod gait: tripod A at 0, tripod B at pi.
TRIPOD_PHASE = np.array([0.0 if leg in TRIPOD_A else np.pi for leg in LEG_NAMES])
# Left legs at 0, right legs at pi: the bilateral CPG's built-in timing.
ALTERNATE_PHASE = np.array([0.0 if leg.startswith("L") else np.pi for leg in LEG_NAMES])
# Time constant of the leaky network's commands (s), on a log scale: a gene
# of -1, 0, 1 is 0.02 (one control step: no lag), 0.1 and 0.5 s.
TIME_CONSTANT_RANGE = (0.02, 0.5)

# (low, high, prior) of every gene type, in physical units (Hz, rad).
_RANGES: dict[str, tuple[float, float, float]] = {
    "frequency": (0.2, 2.0, 0.8),
    # Fraction of the cycle a foot spends in stance (on the ground).
    "duty": (0.35, 0.8, 0.55),
    # Deviation of a leg's clock from its tripod phase.
    "phase": (-np.pi, np.pi, 0.0),
    # Phase of the knee relative to its leg clock; pi = lifted during swing.
    "knee_lag": (0.0, 2 * np.pi, np.pi),
    "hip_amp": (0.0, 1.3, 0.5),
    "knee_amp": (0.0, 1.5, 0.7),
    "hip_offset": (-0.8, 0.8, 0.0),
    "knee_offset": (-np.pi / 2, 0.4, -0.9),
}


@dataclass(frozen=True)
class GaitParams:
    """Decoded gait. Per-leg arrays follow ``LEG_NAMES`` order."""

    frequency: float  # Hz
    duty: float  # stance fraction of the cycle
    leg_phase: np.ndarray  # (6,) rad
    knee_lag: np.ndarray  # (6,) rad
    amplitude: np.ndarray  # (6, 2) rad, columns [hip, knee]
    offset: np.ndarray  # (6, 2) rad, columns [hip, knee]

    def to_dict(self) -> dict[str, float | dict[str, dict[str, float]]]:
        legs = {
            leg: {
                "leg_phase": float(self.leg_phase[i]),
                "knee_lag": float(self.knee_lag[i]),
                "hip_amplitude": float(self.amplitude[i, HIP]),
                "knee_amplitude": float(self.amplitude[i, KNEE]),
                "hip_offset": float(self.offset[i, HIP]),
                "knee_offset": float(self.offset[i, KNEE]),
            }
            for i, leg in enumerate(LEG_NAMES)
        }
        return {"frequency_hz": self.frequency, "duty": self.duty, "legs": legs}


class GaitEncoding:
    """Maps a genome in ``[-1, 1]^D`` to ``GaitParams`` and back for the prior.

    Parameters
    ----------
    symmetry
        ``"bilateral"``: the left and right leg of a row share their genes and
        run half a cycle apart (19 genes). A mirror-symmetric gait cannot spin
        or crab on a symmetric body, which removes the main failure mode of
        badly coordinated phases.
        ``"none"``: every leg has its own genes (37 genes).
        ``"tripod"``: one set of genes for all six legs and fixed tripod
        phases (7 genes: frequency, duty, knee lag, hip and knee amplitude
        and offset). Few enough to fine-tune by hand on the real robot.
    """

    def __init__(self, symmetry: str = "bilateral") -> None:
        if symmetry not in SYMMETRIES:
            msg = f"symmetry must be one of {SYMMETRIES}, got {symmetry!r}"
            raise ValueError(msg)
        self.symmetry = symmetry

        if symmetry == "bilateral":
            units = ("row1", "row2", "row3")
            self._unit_of_leg = [int(leg[1]) - 1 for leg in LEG_NAMES]
        elif symmetry == "tripod":
            units = ("all",)
            self._unit_of_leg = [0] * NUM_LEGS
        else:
            units = LEG_NAMES
            self._unit_of_leg = list(range(NUM_LEGS))

        # (gene name, gene type); the first unit's clock is the phase reference.
        genes: list[tuple[str, str]] = [("frequency", "frequency"), ("duty", "duty")]
        genes += [(f"phase_{u}", "phase") for u in units[1:]]
        for kind in ("knee_lag", "hip_amp", "knee_amp", "hip_offset", "knee_offset"):
            genes += [(f"{kind}_{u}", kind) for u in units]
        self.gene_names = [name for name, _ in genes]
        self._index = {name: i for i, name in enumerate(self.gene_names)}
        self._units = units
        self._low = np.array([_RANGES[kind][0] for _, kind in genes])
        self._high = np.array([_RANGES[kind][1] for _, kind in genes])
        self._prior = np.array([_RANGES[kind][2] for _, kind in genes])

    @property
    def size(self) -> int:
        return len(self.gene_names)

    def prior(self) -> np.ndarray:
        """Genome of the hand-designed tripod gait (the CMA-ES start point)."""
        return 2 * (self._prior - self._low) / (self._high - self._low) - 1

    def values(self, x: np.ndarray) -> np.ndarray:
        """Genome -> gene values in physical units (genes clipped to [-1, 1])."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.size,):
            msg = f"Genome must have shape ({self.size},), got {x.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(x)):
            msg = "Genome contains non-finite values"
            raise ValueError(msg)
        x = np.clip(x, -1.0, 1.0)
        return self._low + (x + 1) / 2 * (self._high - self._low)

    def decode(self, x: np.ndarray) -> GaitParams:
        values = self.values(x)

        def per_leg(kind: str) -> np.ndarray:
            return np.array([
                values[self._index[f"{kind}_{self._units[u]}"]]
                for u in self._unit_of_leg
            ])

        phase_dev = np.array([
            0.0 if u == 0 else values[self._index[f"phase_{self._units[u]}"]]
            for u in self._unit_of_leg
        ])
        return GaitParams(
            frequency=float(values[self._index["frequency"]]),
            duty=float(values[self._index["duty"]]),
            leg_phase=TRIPOD_PHASE + phase_dev,
            knee_lag=per_leg("knee_lag"),
            amplitude=np.stack([per_leg("hip_amp"), per_leg("knee_amp")], axis=1),
            offset=np.stack([per_leg("hip_offset"), per_leg("knee_offset")], axis=1),
        )


class GaitController(Protocol):
    """Produces the 12 normalised joint targets, in ``joint_names()`` order."""

    def reset(self) -> None: ...

    def __call__(self, t: float) -> np.ndarray: ...


def stance_swing_warp(theta: np.ndarray, duty: float) -> np.ndarray:
    """Stretch a uniform clock so stance takes ``duty`` of the cycle.

    Maps ``theta`` to a phase in ``[0, 2 pi)`` whose first half ``[0, pi)`` is
    stance and whose second half is swing.
    """
    theta = np.mod(theta, 2 * np.pi)
    split = 2 * np.pi * duty
    stance = theta / (2 * duty)
    swing = np.pi + (theta - split) / (2 * (1 - duty))
    return np.where(theta < split, stance, swing)


class OscillatorController:
    """Closed-form CPG: one clock per leg, hip and knee locked to it.

    ``hip  = offset + amplitude * cos(psi)``            (forward -> back in stance)
    ``knee = offset + amplitude * sin(psi + knee_lag)`` (lifted in swing at lag pi)
    with ``psi = warp(2 pi f t + leg_phase, duty)``.
    """

    def __init__(self, params: GaitParams) -> None:
        self.params = params

    def reset(self) -> None:
        """Stateless: the output depends on ``t`` only."""

    def __call__(self, t: float) -> np.ndarray:
        p = self.params
        psi = stance_swing_warp(2 * np.pi * p.frequency * t + p.leg_phase, p.duty)
        wave = np.stack([np.cos(psi), np.sin(psi + p.knee_lag)], axis=1)
        return (p.offset + p.amplitude * wave).reshape(NUM_JOINTS)


def nacpg_adjacency() -> dict[int, list[int]]:
    """Sparse coupling graph over the 12 joints (node = 2 * leg + joint).

    Hips form a ring around the body (L1-L2-L3-R3-R2-R1-L1) and every knee is
    coupled to its own hip. ARIEL's fully connected default adds a growth rate
    of n - 1 = 11 to every oscillator, which blows the radius up far beyond 1.
    """
    ring = [0, 1, 2, 5, 4, 3]  # leg indices around the body
    adjacency: dict[int, list[int]] = {}
    for k, leg in enumerate(ring):
        neighbours = (ring[k - 1], ring[(k + 1) % NUM_LEGS])
        adjacency[2 * leg + HIP] = [2 * n + HIP for n in neighbours] + [2 * leg + KNEE]
        adjacency[2 * leg + KNEE] = [2 * leg + HIP]
    return dict(sorted(adjacency.items()))


class NaCPGController:
    """ARIEL's ``NaCPG`` driven by the same ``GaitParams``.

    * ``phase``  : hip ``leg_phase + pi/2``, knee ``leg_phase + knee_lag``
    * ``w``      : ``2 pi frequency`` for every node, capped at ``MAX_LOCKED_HZ``
    * ``ha``     : ``2 duty - 1`` (rising half-cycle faster when duty > 0.5)
    * amplitudes : divided by each node's steady-state radius
    * offsets    : added here, because ``NaCPG.forward`` never reads ``b``

    The network integrates one fixed ``dt`` per call, so ``__call__`` must be
    called once per control step with increasing ``t``; ``reset`` restarts it
    on the phase-locked limit cycle.

    It is not waveform-identical to ``OscillatorController``. Measured on the
    tripod prior: amplitudes and the tripod phase lock match, and the stance
    fraction only roughly follows ``duty``. ARIEL clamps the oscillator
    derivative, which slows the (larger-radius) hip nodes more than the knee
    nodes: above about 1.5 Hz hips and knees run at different frequencies and
    the gait stops being periodic. The frequency gene is therefore capped at
    ``MAX_LOCKED_HZ``, where all twelve nodes still share one frequency.
    """

    ALPHA = 1.0
    SUBSTEPS = 2  # Euler steps per control step
    MAX_LOCKED_HZ = 1.2

    def __init__(self, params: GaitParams, control_dt: float) -> None:
        import torch  # noqa: PLC0415 - heavy import, only needed for this backend
        from ariel.simulation.controllers.na_cpg import NaCPG  # noqa: PLC0415

        self._torch = torch
        self.params = params
        self.frequency = min(params.frequency, self.MAX_LOCKED_HZ)  # Hz, as run
        adjacency = nacpg_adjacency()
        self._cpg = NaCPG(
            adjacency,
            alpha=self.ALPHA,
            dt=control_dt / self.SUBSTEPS,
            hard_bounds=None,
            seed=0,
        )

        phase = np.stack(
            [params.leg_phase + np.pi / 2, params.leg_phase + params.knee_lag],
            axis=1,
        ).reshape(NUM_JOINTS)
        # Each neighbour adds a growth rate of 1, balanced by alpha * (1 - r^4).
        degree = np.array([len(adjacency[i]) for i in range(NUM_JOINTS)])
        self._radius = (1 + degree / self.ALPHA) ** 0.25
        self._phase = phase
        self._offset = params.offset.reshape(NUM_JOINTS)
        self._cpg.set_param_with_dict({
            "phase": phase,
            "w": np.full(NUM_JOINTS, 2 * np.pi * self.frequency),
            "amplitudes": params.amplitude.reshape(NUM_JOINTS) / self._radius,
            "ha": np.full(NUM_JOINTS, 2 * params.duty - 1),
            "b": self._offset,
        })
        self.reset()

    def reset(self) -> None:
        torch = self._torch
        locked = self._radius[:, None] * np.stack(
            [np.cos(self._phase), np.sin(self._phase)], axis=1,
        )
        state = torch.as_tensor(locked, dtype=torch.float32)
        self._cpg.xy.data = state.clone()
        self._cpg.xy_dot_old.data = state.clone()
        self._cpg.angle_history = []

    def __call__(self, t: float) -> np.ndarray:  # noqa: ARG002 - clock is internal
        for _ in range(self.SUBSTEPS):
            angles = self._cpg.forward()
        return angles.numpy().astype(float) + self._offset


# --- neural network controller (not a CPG) ----------------------------------- #

NEURAL_HIDDEN = 16
NEURAL_WEIGHT_SCALE = 1.0  # a gene in [-1, 1] is a weight in [-scale, scale]
# Sensors (see NeuralController.observe): body tilt (2, accelerometer),
# turning rate in the body frame (3, gyroscope), heading change since the
# start (1, integrated gyroscope) and the previous command (12, known to the
# controller). No joint angles: hobby servos do not report them. Each sensor
# is scaled so that what it typically reads while walking spans about +-1
# (measured on walking gaits) and clipped there; unscaled, they would be
# 10-100x smaller than the other inputs and the network would barely feel
# them.
NEURAL_SENSORS = 2 + 3 + 1 + NUM_JOINTS
TILT_SCALE = 0.05  # sideways/fore-aft gravity component (about 3 degrees of tilt)
GYRO_SCALE = 0.5  # rad/s
HEADING_SCALE = 0.25  # rad of heading change
STANDING_KNEE = -0.9  # rad, the prior's knee angle (body raised)
# The tripod starts fit the CPG prior's targets after clipping them to this
# fraction of +-pi/2: 0.95 keeps the stance knee near -pi/2 like the CPG (0.89
# capped it at 1.42 rad and walked ~20% worse) and every gene below 0.9.
TRIPOD_FIT_CLIP = 0.95


@dataclass(frozen=True)
class NeuralParams:
    """Weights of a one-hidden-layer network, plus the clock frequency."""

    w_in: np.ndarray  # (hidden, inputs)
    b_in: np.ndarray  # (hidden,)
    w_out: np.ndarray  # (12, hidden)
    b_out: np.ndarray  # (12,)
    frequency: float | None  # Hz of the clock input; None = no clock
    time_constant: float | None = None  # s, leaky commands only

    def to_dict(self) -> dict[str, float | int | None]:
        record = {
            "frequency_hz": self.frequency,
            "inputs": int(self.w_in.shape[1]),
            "hidden": int(self.w_in.shape[0]),
            "outputs": int(self.w_out.shape[0]),
        }
        if self.time_constant is not None:
            record["time_constant_s"] = self.time_constant
        return record


class NeuralEncoding:
    """Maps a genome in ``[-1, 1]^D`` to ``NeuralParams``.

    The prior is a network whose output is the standing pose (hips centred,
    knees at ``STANDING_KNEE``) whatever the sensors say: CMA-ES starts from
    a robot that stands still, not from a walking pattern.
    """

    def __init__(self, clock: bool = True, hidden: int = NEURAL_HIDDEN) -> None:
        self.clock = clock
        self.hidden = hidden
        self.inputs = NEURAL_SENSORS + (2 if clock else 0)
        names = [f"w_in[{h},{i}]" for h in range(hidden) for i in range(self.inputs)]
        names += [f"b_in[{h}]" for h in range(hidden)]
        names += [f"w_out[{j},{h}]" for j in range(NUM_JOINTS) for h in range(hidden)]
        names += [f"b_out[{j}]" for j in range(NUM_JOINTS)]
        if clock:
            names.append("frequency")
        self.gene_names = names

    @property
    def size(self) -> int:
        return len(self.gene_names)

    def prior(self) -> np.ndarray:
        x = np.zeros(self.size)
        start = self.hidden * self.inputs + self.hidden + NUM_JOINTS * self.hidden
        knee_bias = np.arctanh(STANDING_KNEE / (np.pi / 2)) / NEURAL_WEIGHT_SCALE
        x[start + KNEE : start + NUM_JOINTS : 2] = knee_bias
        if self.clock:
            low, high, prior = _RANGES["frequency"]
            x[-1] = 2 * (prior - low) / (high - low) - 1
        return x

    def tripod_prior(self) -> np.ndarray:
        """A start genome that walks like the CPG's tripod prior, so the
        network does not start at a disadvantage (clocked network only).

        Two pairs of hidden units copy the clock (``tanh(0.6 sin)``,
        ``tanh(0.6 cos)``); the output weights are a least-squares fit, over
        one cycle, of the CPG prior's joint targets (before the output
        ``tanh``). Every weight stays well inside the gene bounds.
        """
        if not self.clock:
            msg = "a tripod start needs the clock input (controller 'neural')"
            raise ValueError(msg)
        gait = GaitEncoding("bilateral")
        cpg = OscillatorController(gait.decode(gait.prior()))
        frequency = _RANGES["frequency"][2]
        t = np.arange(0.0, 1.0 / frequency, 0.002)
        targets = np.array([np.clip(cpg(x), -np.pi / 2, np.pi / 2) for x in t])
        before_tanh = np.arctanh(np.clip(targets / (np.pi / 2), -TRIPOD_FIT_CLIP, TRIPOD_FIT_CLIP))
        gain = 0.6
        units = np.stack([np.tanh(gain * np.sin(2 * np.pi * frequency * t)),
                          np.tanh(gain * np.cos(2 * np.pi * frequency * t)),
                          np.ones_like(t)], axis=1)
        fit, *_ = np.linalg.lstsq(units, before_tanh, rcond=None)  # (3, 12)

        w_in = np.zeros((self.hidden, self.inputs))
        w_out = np.zeros((NUM_JOINTS, self.hidden))
        sin_input, cos_input = self.inputs - 2, self.inputs - 1
        for pair in (0, 2):  # units 0-1 and 2-3 share the load
            w_in[pair, sin_input] = w_in[pair + 1, cos_input] = gain
            w_out[:, pair] = fit[0] / 2
            w_out[:, pair + 1] = fit[1] / 2
        x = np.concatenate([w_in.ravel(), np.zeros(self.hidden), w_out.ravel(), fit[2]])
        x = x / NEURAL_WEIGHT_SCALE
        low, high, prior = _RANGES["frequency"]
        x = np.append(x, 2 * (prior - low) / (high - low) - 1)
        assert np.all(np.abs(x) < 1.0), "tripod start must lie inside the gene bounds"
        return x

    def decode(self, x: np.ndarray) -> NeuralParams:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.size,):
            msg = f"Genome must have shape ({self.size},), got {x.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(x)):
            msg = "Genome contains non-finite values"
            raise ValueError(msg)
        x = np.clip(x, -1.0, 1.0)
        h, n = self.hidden, self.inputs
        cuts = np.cumsum([h * n, h, NUM_JOINTS * h, NUM_JOINTS])
        w = x[: cuts[3]] * NEURAL_WEIGHT_SCALE
        frequency = None
        if self.clock:
            low, high, _ = _RANGES["frequency"]
            frequency = float(low + (x[-1] + 1) / 2 * (high - low))
        return NeuralParams(
            w_in=w[: cuts[0]].reshape(h, n),
            b_in=w[cuts[0] : cuts[1]],
            w_out=w[cuts[1] : cuts[2]].reshape(NUM_JOINTS, h),
            b_out=w[cuts[2] : cuts[3]],
            frequency=frequency,
        )


class NeuralController:
    """Joint targets from a small neural network reading the robot's sensors.

    ``HexapodSim`` calls ``observe(sim)`` before every control step; the
    network then maps (tilt, turning rate, heading change, previous
    command[, sin and cos of the clock]) through ``tanh`` hidden units to 12
    targets in +-pi/2. The previous command makes it recurrent, so in
    principle it can produce a rhythm without a clock; random networks near
    the prior do not (the loop is contracting), so evolution has to find one
    from a standing start.
    """

    def __init__(self, params: NeuralParams) -> None:
        self.neural_params = params
        self.frequency = params.frequency
        self.reset()

    def reset(self) -> None:
        self._command = np.zeros(NUM_JOINTS)
        self._sensors = np.zeros(NEURAL_SENSORS - NUM_JOINTS)
        self._start_heading: float | None = None
        self._last_heading = 0.0
        self._turned = 0.0

    def observe(self, sim) -> None:  # noqa: ANN001 - a HexapodSim
        """Read the IMU: tilt and turning rate in the body frame, and the
        heading change since the start (integrated like a gyroscope).

        Tilt is the exact gravity direction in the body frame (x, y
        components). On the robot it must come from a fused gravity estimate
        (a complementary or Kalman filter of gyro and accelerometer, or the
        IMU's own gravity-vector output), not the raw accelerometer: while
        walking, the body's own accelerations are 1-4x ``TILT_SCALE``.
        """
        data, body = sim.data, sim.core_body
        rotation = data.xmat[body].reshape(3, 3)
        gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
        turning = rotation.T @ data.cvel[body][:3]
        forward = rotation[:2, 1]
        heading = float(np.arctan2(forward[1], forward[0]))
        if self._start_heading is None:
            self._start_heading = self._last_heading = heading
        step = (heading - self._last_heading + np.pi) % (2 * np.pi) - np.pi
        self._turned += step
        self._last_heading = heading
        self._sensors = np.clip(np.concatenate([
            gravity[:2] / TILT_SCALE, turning / GYRO_SCALE, [self._turned / HEADING_SCALE],
        ]), -1.0, 1.0)

    def __call__(self, t: float) -> np.ndarray:
        p = self.neural_params
        inputs = [self._sensors, self._command / (np.pi / 2)]
        if p.frequency is not None:
            angle = 2 * np.pi * p.frequency * t
            inputs.append([np.sin(angle), np.cos(angle)])
        hidden = np.tanh(p.w_in @ np.concatenate(inputs) + p.b_in)
        self._command = (np.pi / 2) * np.tanh(p.w_out @ hidden + p.b_out)
        return self._command.copy()


# --- modular neural controller: one small network shared by all six legs ---- #

MODULAR_HIDDEN = 8
# Per leg: IMU (6, mirrored for right legs), own previous command (2), the
# previous commands of the leg in front, the leg behind and the opposite leg
# (6, zero where there is none) and which row it is in (3); then, depending on
# the variant, which side it is on (1: +1 left, -1 right), the foot switches
# of the leg itself and of its front, rear and opposite neighbours (4: +1 on
# the floor, -1 in the air, 0 where there is no neighbour) and the clock
# (2: sin, cos), shifted to the leg's tripod phase or the same for all legs.
_LEG_BASE_INPUTS = ("imu_tilt_x", "imu_tilt_y", "imu_gyro_x", "imu_gyro_y", "imu_gyro_z",
                    "imu_heading", "own_hip", "own_knee", "front_hip", "front_knee",
                    "rear_hip", "rear_knee", "opposite_hip", "opposite_knee",
                    "row_1", "row_2", "row_3")
LEG_INPUTS = len(_LEG_BASE_INPUTS) + 2  # the original "neural-legs" network
# Mirroring the IMU across the body's midplane (x -> -x): tilt x and the
# heading change flip; for the turning rate (a pseudovector) y and z flip.
_IMU_MIRROR = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, -1.0])


def _leg_index(side: str, row: int) -> int:
    return LEG_NAMES.index(f"{side}{row}") if 1 <= row <= 3 else -1


class ModularNeuralEncoding:
    """Genome of ``ModularNeuralController``: one network of
    ``MODULAR_HIDDEN`` tanh units with 2 outputs (hip, knee), shared by all
    six legs, plus the clock frequency when it has a clock and the time
    constant when it is leaky.

    ``clock``, ``side``, ``contacts`` and ``leaky`` are a ``ModularVariant``'s
    fields; the defaults are the original ``neural-legs`` (179 genes: each leg
    reads the clock at its tripod phase). Without a tripod clock nothing tells
    the rows when to step relative to each other: the network has to evolve
    that.
    """

    def __init__(
        self,
        hidden: int = MODULAR_HIDDEN,
        clock: str | None = "tripod",
        side: bool = False,
        contacts: bool = False,
        leaky: bool = False,
    ) -> None:
        if clock not in ("tripod", "alternate", "sync", None):
            msg = f"clock must be 'tripod', 'alternate', 'sync' or None, got {clock!r}"
            raise ValueError(msg)
        self.hidden = hidden
        self.clock = clock
        self.side = side
        self.contacts = contacts
        self.leaky = leaky
        names = list(_LEG_BASE_INPUTS)
        if side:
            names.append("side")
        if contacts:
            names += ["own_foot", "front_foot", "rear_foot", "opposite_foot"]
        if clock is not None:
            names += ["clock_sin", "clock_cos"]
        self.input_names = tuple(names)
        self.inputs = len(names)
        self.outputs = 2
        names = [f"w_in[{h},{i}]" for h in range(hidden) for i in range(self.inputs)]
        names += [f"b_in[{h}]" for h in range(hidden)]
        names += [f"w_out[{j},{h}]" for j in range(self.outputs) for h in range(hidden)]
        names += [f"b_out[{j}]" for j in range(self.outputs)]
        if clock is not None:
            names.append("frequency")
        if leaky:
            names.append("time_constant")
        self.gene_names = names

    @property
    def size(self) -> int:
        return len(self.gene_names)

    @property
    def _weights(self) -> int:
        """Number of genes before the frequency and time-constant genes."""
        h, n, m = self.hidden, self.inputs, self.outputs
        return h * n + h + m * h + m

    def input_index(self, name: str) -> int:
        """Column of ``w_in`` that reads the named input."""
        return self.input_names.index(name)

    def _frequency_gene(self) -> float:
        low, high, prior = _RANGES["frequency"]
        return 2 * (prior - low) / (high - low) - 1

    def prior(self) -> np.ndarray:
        """Standing still: every leg's knee at ``STANDING_KNEE`` (a leaky
        network gets there with its time constant, 0.1 s at the prior)."""
        x = np.zeros(self.size)
        b_out = self._weights - self.outputs
        x[b_out + KNEE] = np.arctanh(STANDING_KNEE / (np.pi / 2)) / NEURAL_WEIGHT_SCALE
        if self.clock is not None:
            x[self._weights] = self._frequency_gene()
        return x  # the time-constant gene stays 0: 0.1 s

    def tripod_prior(self) -> np.ndarray:
        """Walks like the CPG's tripod prior: two pairs of hidden units copy
        the leg's clock and the output weights fit the prior's hip and knee
        targets over one cycle (every leg gets its tripod phase from its clock).
        Only the ``"tripod"`` clock has that timing built in."""
        if self.clock != "tripod" or self.leaky:
            msg = ("a tripod start needs the tripod clock (controller 'neural-legs'); "
                   "the other modular networks find their own timing from standing")
            raise ValueError(msg)
        gait = GaitEncoding("bilateral")
        cpg = OscillatorController(gait.decode(gait.prior()))
        frequency = _RANGES["frequency"][2]
        t = np.arange(0.0, 1.0 / frequency, 0.002)
        leg = LEG_NAMES.index("L1")  # tripod phase 0, like the clock it reads
        targets = np.array([np.clip(cpg(x)[2 * leg : 2 * leg + 2], -np.pi / 2, np.pi / 2)
                            for x in t])
        before_tanh = np.arctanh(np.clip(targets / (np.pi / 2), -TRIPOD_FIT_CLIP, TRIPOD_FIT_CLIP))
        gain = 0.6
        units = np.stack([np.tanh(gain * np.sin(2 * np.pi * frequency * t)),
                          np.tanh(gain * np.cos(2 * np.pi * frequency * t)),
                          np.ones_like(t)], axis=1)
        fit, *_ = np.linalg.lstsq(units, before_tanh, rcond=None)  # (3, 2)
        w_in = np.zeros((self.hidden, self.inputs))
        w_out = np.zeros((self.outputs, self.hidden))
        for pair in (0, 2):
            w_in[pair, self.inputs - 2] = w_in[pair + 1, self.inputs - 1] = gain
            w_out[:, pair] = fit[0] / 2
            w_out[:, pair + 1] = fit[1] / 2
        x = np.concatenate([w_in.ravel(), np.zeros(self.hidden), w_out.ravel(), fit[2]])
        x = np.append(x / NEURAL_WEIGHT_SCALE, self._frequency_gene())
        assert np.all(np.abs(x) < 1.0), "tripod start must lie inside the gene bounds"
        return x

    def decode(self, x: np.ndarray) -> NeuralParams:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.size,):
            msg = f"Genome must have shape ({self.size},), got {x.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(x)):
            msg = "Genome contains non-finite values"
            raise ValueError(msg)
        x = np.clip(x, -1.0, 1.0)
        h, n, m = self.hidden, self.inputs, self.outputs
        cuts = np.cumsum([h * n, h, m * h, m])
        w = x[: cuts[3]] * NEURAL_WEIGHT_SCALE
        extra = list(x[cuts[3] :])
        frequency = time_constant = None
        if self.clock is not None:
            low, high, _ = _RANGES["frequency"]
            frequency = float(low + (extra.pop(0) + 1) / 2 * (high - low))
        if self.leaky:
            low, high = TIME_CONSTANT_RANGE
            time_constant = float(low * (high / low) ** ((extra.pop(0) + 1) / 2))
        return NeuralParams(
            w_in=w[: cuts[0]].reshape(h, n),
            b_in=w[cuts[0] : cuts[1]],
            w_out=w[cuts[1] : cuts[2]].reshape(m, h),
            b_out=w[cuts[2] : cuts[3]],
            frequency=frequency,
            time_constant=time_constant,
        )


class PerLegController(NeuralController):
    """The robot's sensors seen from each leg, and each leg's two joint
    targets: the base of every controller that runs one network per leg
    (shared by all six legs). Subclasses provide ``network``.

    Each leg sees the IMU mirrored to its side, its own and its neighbours'
    previous commands and its row; then, depending on the variant, its side,
    the foot switches of itself and its neighbours, and a clock (see
    ``ModularVariant`` and ``ModularNeuralEncoding.input_names`` for the
    order). With ``clock="tripod"`` each leg reads the clock at its tripod
    phase, so like the bilateral CPG it is mirror-symmetric and has tripod
    timing built in. ``"alternate"`` keeps only the CPG's left/right half
    cycle; with ``"sync"`` every leg reads the same clock and with ``None``
    there is none: the timing between the legs is then up to the network
    (the side input lets it treat the two sides differently). A leaky
    controller moves each command towards the network's output by
    ``control_dt / time_constant`` of the way per control step.
    """

    def __init__(
        self,
        frequency: float | None,
        time_constant: float | None = None,
        clock: str | None = "tripod",
        side: bool = False,
        contacts: bool = False,
        leaky: bool = False,
        control_dt: float = 0.02,
    ) -> None:
        if (clock is None) != (frequency is None):
            msg = "a network with a clock needs a frequency, one without a clock must have none"
            raise ValueError(msg)
        if leaky != (time_constant is not None):
            msg = "a leaky network needs a time constant, any other network must have none"
            raise ValueError(msg)
        self._clock_mode = clock
        self._contacts = contacts
        self._follow = 1.0 if not leaky else min(1.0, control_dt / time_constant)
        self.frequency = frequency
        self.reset()
        right = np.array([leg.startswith("R") for leg in LEG_NAMES])
        self._mirror = np.where(right[:, None], _IMU_MIRROR, 1.0)
        self._side = np.where(right, -1.0, 1.0)[:, None] if side else None
        self._leg_phase = {"tripod": TRIPOD_PHASE, "alternate": ALTERNATE_PHASE}.get(
            clock, np.zeros(len(LEG_NAMES)))
        rows = [int(leg[1]) for leg in LEG_NAMES]
        sides = [leg[0] for leg in LEG_NAMES]
        other = {"L": "R", "R": "L"}
        self._front = np.array([_leg_index(s, r - 1) for s, r in zip(sides, rows, strict=True)])
        self._rear = np.array([_leg_index(s, r + 1) for s, r in zip(sides, rows, strict=True)])
        self._opposite = np.array([_leg_index(other[s], r) for s, r in zip(sides, rows, strict=True)])
        self._rows = np.eye(3)[np.array(rows) - 1]

    def reset(self) -> None:
        super().reset()
        self._feet = np.zeros(len(LEG_NAMES))  # until the first observe()
        self._landed = False

    def observe(self, sim) -> None:  # noqa: ANN001 - a HexapodSim
        """Read the IMU and, for the contact variant, the foot switches
        (``HexapodSim.foot_switches``: +1 foot on the floor, -1 in the air;
        the ideal ``foot_contacts`` unless the rollout's scenario sets the
        switch fields of surface_design.md 6).

        The simulated robot is dropped from just above the floor and lands
        within a few control steps; the real one starts on the floor. So the
        switches read "down" until the first foot touches: otherwise every
        rollout would start with the same sim-only "all feet up, then landing"
        signal for the network to time itself from.
        """
        super().observe(sim)
        if self._contacts:
            touching = sim.foot_switches()
            self._landed = self._landed or bool(touching.any())
            self._feet = np.where(touching | (not self._landed), 1.0, -1.0)

    def leg_inputs(self, t: float) -> np.ndarray:
        """Each leg's inputs at time ``t``, shape (6, inputs), legs in
        ``LEG_NAMES`` order."""
        command = self._command.reshape(len(LEG_NAMES), 2) / (np.pi / 2)

        def of(legs: np.ndarray, values: np.ndarray) -> np.ndarray:
            return np.where(legs[:, None] >= 0, values[np.maximum(legs, 0)], 0.0)

        parts = [self._mirror * self._sensors, command, of(self._front, command),
                 of(self._rear, command), of(self._opposite, command), self._rows]
        if self._side is not None:
            parts.append(self._side)
        if self._contacts:
            feet = self._feet[:, None]
            parts += [feet, of(self._front, feet), of(self._rear, feet), of(self._opposite, feet)]
        if self._clock_mode is not None:
            angle = 2 * np.pi * self.frequency * t + self._leg_phase
            parts += [np.sin(angle)[:, None], np.cos(angle)[:, None]]
        return np.concatenate(parts, axis=1)

    def network(self, inputs: np.ndarray) -> np.ndarray:
        """(6, inputs) -> (6, 2) hip and knee outputs in [-1, 1] (pi/2 rad)."""
        raise NotImplementedError

    def __call__(self, t: float) -> np.ndarray:
        output = (np.pi / 2) * self.network(self.leg_inputs(t)).reshape(NUM_JOINTS)
        if self._follow == 1.0:
            self._command = output
        else:
            self._command = self._command + self._follow * (output - self._command)
        return self._command.copy()


class ModularNeuralController(PerLegController):
    """The CMA-ES-evolved per-leg network: one hidden layer of
    ``MODULAR_HIDDEN`` tanh units, weights from ``ModularNeuralEncoding``."""

    def __init__(
        self,
        params: NeuralParams,
        clock: str | None = "tripod",
        side: bool = False,
        contacts: bool = False,
        leaky: bool = False,
        control_dt: float = 0.02,
    ) -> None:
        self.neural_params = params
        super().__init__(params.frequency, params.time_constant, clock, side, contacts, leaky,
                         control_dt)

    def network(self, inputs: np.ndarray) -> np.ndarray:
        p = self.neural_params
        hidden = np.tanh(inputs @ p.w_in.T + p.b_in)
        return np.tanh(hidden @ p.w_out.T + p.b_out)


def encoding_for(
    controller: str, symmetry: str,
) -> GaitEncoding | NeuralEncoding | ModularNeuralEncoding:
    """The genome encoding a controller uses."""
    if controller in MODULAR_CONTROLLERS:
        return ModularNeuralEncoding(**MODULAR_CONTROLLERS[controller]._asdict())
    if controller in NEURAL_CONTROLLERS:
        return NeuralEncoding(clock=controller == "neural")
    return GaitEncoding(symmetry)


def make_controller(
    kind: str, params: GaitParams | NeuralParams, control_dt: float,
) -> GaitController:
    if kind == "oscillator":
        return OscillatorController(params)
    if kind == "nacpg":
        return NaCPGController(params, control_dt)
    if kind in MODULAR_CONTROLLERS:
        return ModularNeuralController(params, **MODULAR_CONTROLLERS[kind]._asdict(),
                                       control_dt=control_dt)
    if kind in NEURAL_CONTROLLERS:
        return NeuralController(params)
    msg = f"controller must be one of {CONTROLLERS}, got {kind!r}"
    raise ValueError(msg)
