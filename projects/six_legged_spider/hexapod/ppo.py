"""PPO (reinforcement learning) for the per-leg network: a comparison baseline.

    .venv/bin/python -m hexapod.ppo --name ppo-tripod --variant tripod --workers 5
    .venv/bin/python -m hexapod.ppo --name ppo-contact --variant contact --forever
    .venv/bin/python -m hexapod.ppo --tuned --variant tripod --workers 2   # see "Tuned settings"
    .venv/bin/python -m hexapod.ppo --resume runs/ppo/ppo-tripod     # continue later
    .venv/bin/python -m hexapod.ppo --race runs/ppo/ppo-tripod       # 3 m on four floors

**PPO is only a comparison.** The project learns with an evolutionary
algorithm (CMA-ES through ARIEL's EA, ``hexapod.evolve``; a hard constraint
of the assignment) and nothing in that pipeline uses this module. It answers
one question for the write-up: how does a standard gradient-based RL method
(Proximal Policy Optimization, Schulman et al. 2017) do with the same per-leg
controller inputs, body, floors and score as the CMA-ES runs ``runs/cvn-*``?

The same as those runs: the body (45 degree knee, 1 thigh brick, 1 spine
spacer), the floors (linoleum, carpet, rugged carpet), the simulator settings
(body >= 2 cm above the floor and legs >= 1 cm apart after the stand-up
second, ARIEL's servo), 15 s rollouts through ``HexapodSim.rollout``, what
each leg reads (``PerLegController``, a variant of ``MODULAR_CONTROLLERS``:
``tripod`` = ``neural-legs``, ``contact`` = ``neural-legs-contact``, ...) and
the score: the mean ``RolloutResult.fitness`` of the deterministic policy over
the three floors (``eval_fitness``, ``best.json``).

Different, as PPO needs it:

* The policy is one network shared by the six legs, but larger than the
  evolved one: per-leg inputs -> 64 -> 64 -> 2 (tanh hidden units) gives the
  mean of a Gaussian over a pre-squash action ``a``; the joint command is
  ``(pi/2) tanh(a)``. A learned log standard deviation (hip, knee) is shared
  by all legs. Training episodes add that noise to every command; the
  evaluation uses the mean. It starts standing (mean command: hips 0, knees
  at ``STANDING_KNEE``), like the CMA-ES networks' prior.
* A critic (value function) reads all six legs' inputs plus the fraction of
  the 15 s elapsed: inputs -> 128 -> 128 -> 1. It is only used for learning;
  the robot would run the policy mean alone.
* Each training episode is one 15 s rollout on one floor, drawn uniformly
  from the three with a seeded RNG (CMA-ES rolls every genome out on all
  three). ``--episodes`` (default 24) episodes make one iteration.
* Dense reward (``FitnessReward``): every control step earns its change in
  ``forward - 0.5 |lateral| - 0.2 |yaw|`` (measured exactly as
  ``RolloutResult`` does, along the heading at t = 0), minus per-step shares
  of the low-body and close-legs penalties after the stand-up second (the
  fixed part on the first offending step). Failures are charged on the step
  they happen: the step the robot goes over (the rollout's upright test)
  brings the episode's sum to ``FAILURE_FITNESS``, steps on its back earn
  nothing and the step that rights it returns the sum to the dense score; a
  step that diverges or leaves the floor ends the rollout and gets the rest. The last step gets a
  correction so that every episode's return is exactly its
  ``RolloutResult.fitness`` (only rounding, unless the rollout broke off).
  So the undiscounted return is the number CMA-ES maximises; PPO maximises
  the return discounted by gamma = 0.99 per 20 ms step (and GAE looks about
  2 s ahead), which is why failures are charged when they happen, not at
  the end where ``RolloutResult`` judges them. With ``action_repeat`` (see
  the tuned settings below) a transition is one decision: the rewards of
  the control steps it holds are summed, so the return is still the fitness.
* Time limit: the critic reads the elapsed fraction, so the end of the 15 s
  is a known event and the last step is treated as terminal (no bootstrap
  from the value). The objective is the fitness of a 15 s episode, so this
  is exact rather than an approximation.
* Standard clipped PPO update: GAE (gamma 0.99, lambda 0.95), advantages
  normalised per minibatch, clip 0.2, 10 epochs, minibatches of about 4096
  steps, Adam (lr 3e-4), value loss coefficient 0.5, no entropy bonus,
  gradient norm clipped at 0.5, rewards divided by a running standard
  deviation of the discounted return.
* The ``tripod`` (and ``alternate``, ``sync``) variants read a clock, which
  PPO cannot tune by gradient: it runs at a fixed ``--frequency`` (default
  0.8 Hz, the CPG prior's). ``neural-legs-leaky`` has an evolved time
  constant and is not offered.

Tuned settings (``--tuned``, ``TUNED``; new runs only, every setting above
stays the default so older runs resume unchanged). With the settings above
PPO only learns a posture (a forward lunge, evaluation ~0.4 after 21,000
episodes; CMA-ES reaches ~3.5 with as many), for two measured reasons, each
needing its own fix (either fix alone stayed on that plateau in a probe):

* ARIEL's soft servo (kp = kv = 1) filters out noise drawn anew every 20 ms:
  a command moves a joint by 8 % of its size at 0.8 Hz and 1.4 % at 1.6 Hz,
  and a step command needs 1.4-2.5 s to reach 63 %. So the exploration never
  reached the joints, and the policy gradient only saw posture directions.
  ``action_repeat=5``: the policy decides every 5 control steps (10 Hz) and
  holds its command in between (the robot is still simulated, and its
  commands still sent, at 50 Hz); ``gamma=0.98`` per decision looks about
  5 s ahead, the time the servo needs to settle (``gae_lambda`` 0.95: ~1.4 s).
* The critic could not see what decides the future reward: the servos'
  lagging joint angles and speeds, the floor, whether a penalty was already
  paid. It explained 12-14 % of the Monte-Carlo return (a time-only lookup
  table: 11 %). ``critic="privileged"`` (an asymmetric actor-critic) also
  gives the critic that state (``privileged_inputs``) and 256 units per
  layer. The actor, and so the evaluated controller, is unchanged, so the
  comparison with CMA-ES still holds.

Also ``minibatch_steps=900`` (150 decisions per episode: 4 minibatches x 10
epochs = 40 Adam steps per iteration, as before), actor and critic gradients
clipped separately (``separate_grad_clip``: the value gradient no longer
uses up the policy's share of the norm) and ``target_kl=0.03`` as a guard
(the epochs stop early once the KL of an epoch exceeds it).

What these settings achieve (15 Oct, tripod variant): a scratch probe with
them (separate code, one seed) reached an evaluation of 2.4 in 200
iterations, taking off around iteration 100. With ``hexapod.ppo --tuned``,
seed 42 (``runs/ppo/ppo-tuned-tripod``) took off around iteration 160 and
was at 3.2 by iteration 400; seed 1 had not taken off by iteration 250
(0.30-0.37, exploration still shrinking), nor had the contact variant
(0.33 at iteration 224). So the take-off is real but not reliable per
seed. The original settings stay at about 0.4 for good (1,600+
iterations).

Budget: one iteration is ``--episodes`` rollouts of 15 s (``rollouts`` in
``history.csv``, evaluation rollouts not counted, like CMA-ES's
``evaluations`` x floors). The default 900 iterations x 24 episodes is the
rollout budget of a 300-generation CMA-ES run (300 x 24 genomes x 3 floors).

Outputs in ``runs/ppo/<name>/`` (``--out`` changes ``runs/ppo``): a folder of
their own, because ``hexapod.report`` reads every ``runs/*/best.json`` as a
CMA-ES champion. ``config.json`` (everything needed to resume and race),
``history.csv`` (one row per iteration, rebuilt from the checkpoint on
resume), ``best.json`` (best evaluated policy: per-floor results, settings)
with its weights in ``policy_best.pt``, ``checkpoint.pt`` (policy, Adam,
reward normaliser, RNG state, history; saved after every iteration),
``fitness.png`` and, after ``--race``, ``race.json``. The checkpoint keeps
the history rows in the first runs' columns and the two newer ones
(``DIAGNOSTIC_COLUMNS``) apart, so the ``ppo.py`` from before the tuned
settings can still resume a run with the original settings that this one has
continued (those two columns are then empty for the iterations it adds, and
lost for the earlier ones). It cannot run the newer settings: it refuses a
privileged critic's checkpoint and would silently drop the others.

Resume is exact: every episode's floor and noise come from seeds drawn by the
run's RNG, the minibatch order from the same RNG, and the checkpoint holds
the RNG state with the policy and Adam's moments. A run stopped and resumed
(with any number of workers) ends with the same weights, bit for bit, as one
that ran straight through, on the same machine and torch version
(``tests/test_ppo.py`` checks it). A stop loses at most the iteration in
progress.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hexapod.controller import (
    _RANGES,
    MODULAR_CONTROLLERS,
    STANDING_KNEE,
    ModularNeuralEncoding,
    PerLegController,
)
from hexapod.evolve import (
    STOP_SIGNALS,
    EvalSpec,
    _default_workers,
    _exit_when_orphaned,
    _stop_signals_ignored,
    _write_atomic,
    graceful_stops,
)
from hexapod.morphology import NUM_LEGS, HexapodConfig
from hexapod.replay import RACE_SECONDS
from hexapod.simulation import (
    FAILURE_FITNESS,
    LATERAL_WEIGHT,
    LEG_GAP_PENALTY,
    LEG_GAP_WEIGHT,
    LOW_BODY_PENALTY,
    LOW_BODY_WEIGHT,
    MIN_EVAL_SECONDS,
    STAND_UP_SECONDS,
    YAW_WEIGHT,
    HexapodSim,
    RolloutResult,
    SimConfig,
)
from hexapod.terrain import TERRAINS

# --- the evaluation protocol of the CMA-ES comparison runs (runs/cvn-*) ---- #
BODY = HexapodConfig(upper_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=1)
FLOORS = ("linoleum", "carpet", "rugged_carpet")
RACE_FLOORS = ("flat", *FLOORS)
SIM = SimConfig(min_leg_gap=0.01, leg_gap_from_start=False)

# PPO variant -> the CMA-ES controller whose per-leg inputs it reads.
VARIANTS = {
    "tripod": "neural-legs",  # each leg's clock at its tripod phase
    "alternate": "neural-legs-alternate",  # left legs at 0, right legs half a cycle later
    "sync": "neural-legs-sync",  # one clock for all legs, side input
    "noclock": "neural-legs-noclock",  # no clock, side input
    "contact": "neural-legs-contact",  # no clock, side input, foot switches
}
FREQUENCY_RANGE = _RANGES["frequency"][:2]  # Hz, the CPG's frequency gene range
DEFAULT_FREQUENCY = _RANGES["frequency"][2]  # Hz, the CPG prior's 0.8
# A 300-generation CMA-ES run rolls out 300 x 24 genomes x 3 floors = 900 x 24.
DEFAULT_ITERATIONS = 900
# Pre-tanh bias that makes the knee command STANDING_KNEE.
STANDING_BIAS = float(np.arctanh(STANDING_KNEE / (np.pi / 2)))
# HexapodSim._rollout's literal: upright = the core's z axis has world z > 0.5
# (tilted less than 60 degrees). tests/test_ppo.py pins the two together.
UPRIGHT_MIN_UP_Z = 0.5

CHECKPOINT = "checkpoint.pt"
POLICY_FILE = "policy_best.pt"
DEFAULT_OUT = Path("runs") / "ppo"
STALE_OUTPUTS = ("best.json", "history.csv", "fitness.png", CHECKPOINT, POLICY_FILE, "race.json")
# The keys of a row of PpoState.history (checkpoint.pt): the first runs'
# columns, unchanged, because the ppo.py of those runs writes the rows with a
# csv.DictWriter that refuses any other key. Kept that way so that the older
# ppo.py can still resume a run with the original settings that this one has
# continued.
ROW_COLUMNS = (
    "iteration",
    "env_steps",  # control steps of training episodes so far
    "rollouts",  # training episodes so far (evaluation rollouts not counted)
    "train_return",  # mean episode return = mean fitness of this iteration's noisy episodes
    "train_best",
    "eval_fitness",  # deterministic policy, mean over FLOORS; empty when not evaluated
    "champion",  # best eval_fitness so far
    "log_std",  # mean of the two below
    "log_std_hip",
    "log_std_knee",
    "approx_kl",
    "clip_fraction",
    "policy_loss",
    "value_loss",
    # Of the critic's values when the episodes ran, against the GAE value
    # targets (bootstrapped from those same values, so it flatters the critic;
    # see explained_variance_mc below)
    "explained_variance",
    "reward_scale",  # running std of the discounted return the rewards are divided by
    "seconds",
)
# Columns added with the tuned settings, saved apart from the rows
# (PpoState.diagnostics, by iteration) and merged in when history.csv is
# written; empty for iterations run by an older ppo.py.
DIAGNOSTIC_COLUMNS = (
    # explained_variance against the Monte-Carlo discounted return-to-go (honest)
    "explained_variance_mc",
    "epochs",  # update epochs run (fewer than PpoConfig.epochs when target_kl stopped them)
)
HISTORY_COLUMNS = (*ROW_COLUMNS, *DIAGNOSTIC_COLUMNS)  # history.csv
CRITICS = ("plain", "privileged")
# Simulator state the privileged critic reads besides the actor inputs (see
# privileged_inputs): 12 joint angles, 12 joint speeds, the core's linear and
# angular velocity, its height, the floor (one-hot over FLOORS), the two
# penalty-paid flags, and the clearance and leg-gap margins.
PRIVILEGED_INPUTS = 12 + 12 + 3 + 3 + 1 + len(FLOORS) + 2 + 2
MAX_ACTION_REPEAT = 50  # control steps: one decision per second at most
# --tuned: the settings that took a scratch probe off the posture plateau
# (module docstring, "Tuned settings"; not yet confirmed with this module).
# Everything not listed keeps its default.
TUNED = {
    "action_repeat": 5,  # decide at 10 Hz, hold the command for 5 control steps
    "gamma": 0.98,  # per decision (0.1 s): looks ~5 s ahead
    "gae_lambda": 0.95,  # ~1.4 s
    "critic": "privileged",
    "critic_hidden": 256,
    "minibatch_steps": 900,  # 24 x 150 decisions = 4 minibatches
    "separate_grad_clip": True,
    "target_kl": 0.03,
}


@dataclass(frozen=True)
class PpoConfig:
    """PPO settings (see the module docstring for what they mean).

    ``iterations=None`` trains until stopped with Ctrl-C. ``frequency`` is
    the clock of the clocked variants and must be ``None`` for the others.

    The last four settings came after the first runs. Their defaults are the
    original behaviour, so a ``config.json`` saved without them resumes
    exactly as before; ``TUNED`` holds the values ``--tuned`` uses:
    ``action_repeat`` (control steps per decision), ``critic`` (``"plain"``
    or ``"privileged"``), ``separate_grad_clip`` (clip the actor's and the
    critic's gradient norms each at ``max_grad_norm`` instead of together)
    and ``target_kl`` (stop the epochs once an epoch's mean approximate KL
    exceeds it; ``None``: never).
    """

    variant: str = "tripod"
    frequency: float | None = DEFAULT_FREQUENCY
    iterations: int | None = DEFAULT_ITERATIONS
    episodes: int = 24
    workers: int = 1
    seed: int = 42
    eval_every: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch_steps: int = 4096
    learning_rate: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    # Pre-tanh noise of exp(-1) = 0.37 is about 0.6 rad on a centred hip and
    # 0.4 rad on a standing knee (legged-robot PPO setups often use ~0.25 rad).
    init_log_std: float = -1.0
    hidden: int = 64
    critic_hidden: int = 128
    action_repeat: int = 1
    critic: str = "plain"
    separate_grad_clip: bool = False
    target_kl: float | None = None

    def __post_init__(self) -> None:  # noqa: C901, PLR0912 - one check per setting
        if self.variant not in VARIANTS:
            msg = f"variant must be one of {tuple(VARIANTS)}, got {self.variant!r}"
            raise ValueError(msg)
        if self.has_clock:
            low, high = FREQUENCY_RANGE
            if not (_is_number(self.frequency) and low <= self.frequency <= high):
                msg = (f"the {self.variant} variant reads a clock: frequency must be in "
                       f"[{low:g}, {high:g}] Hz, got {self.frequency!r}")
                raise ValueError(msg)
        elif self.frequency is not None:
            msg = (f"the {self.variant} variant has no clock, so no frequency "
                   f"(got {self.frequency!r})")
            raise ValueError(msg)
        for name in ("episodes", "workers", "eval_every", "epochs", "minibatch_steps",
                     "hidden", "critic_hidden"):
            value = getattr(self, name)
            if not _is_whole(value) or value < 1:
                msg = f"{name} must be a whole number >= 1, got {value!r}"
                raise ValueError(msg)
        if self.iterations is not None and (not _is_whole(self.iterations) or self.iterations < 1):
            msg = ("iterations must be a whole number >= 1 (or None: until stopped), "
                   f"got {self.iterations!r}")
            raise ValueError(msg)
        if not _is_whole(self.seed) or not 0 <= self.seed < 2**32:
            msg = f"seed must be between 0 and 2**32 - 1, got {self.seed!r}"
            raise ValueError(msg)
        for name, low, high in (("gamma", 0.0, 1.0), ("gae_lambda", 0.0, 1.0),
                                ("value_coef", 0.0, 100.0), ("entropy_coef", 0.0, 1.0),
                                ("init_log_std", -5.0, 2.0)):
            value = getattr(self, name)
            if not (_is_number(value) and low <= value <= high):
                msg = f"{name} must be in [{low:g}, {high:g}], got {value!r}"
                raise ValueError(msg)
        for name in ("clip", "learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if not (_is_number(value) and value > 0):
                msg = f"{name} must be a positive number, got {value!r}"
                raise ValueError(msg)
        if (not _is_whole(self.action_repeat)
                or not 1 <= self.action_repeat <= MAX_ACTION_REPEAT):
            msg = (f"action_repeat must be a whole number in [1, {MAX_ACTION_REPEAT}] control "
                   f"steps, got {self.action_repeat!r}")
            raise ValueError(msg)
        if self.critic not in CRITICS:
            msg = f"critic must be one of {CRITICS}, got {self.critic!r}"
            raise ValueError(msg)
        if not isinstance(self.separate_grad_clip, bool):
            msg = f"separate_grad_clip must be true or false, got {self.separate_grad_clip!r}"
            raise ValueError(msg)
        if self.target_kl is not None and not (_is_number(self.target_kl) and self.target_kl > 0):
            msg = f"target_kl must be a positive number or None (off), got {self.target_kl!r}"
            raise ValueError(msg)

    @property
    def critic_inputs(self) -> int:
        """Width of the critic's input: all legs' inputs, the elapsed
        fraction and, for the privileged critic, the simulator state."""
        extra = PRIVILEGED_INPUTS if self.critic == "privileged" else 0
        return NUM_LEGS * len(self.input_names) + 1 + extra

    @property
    def controller(self) -> str:
        """The CMA-ES controller with the same per-leg inputs."""
        return VARIANTS[self.variant]

    @property
    def has_clock(self) -> bool:
        return MODULAR_CONTROLLERS[VARIANTS[self.variant]].clock is not None

    @property
    def input_names(self) -> tuple[str, ...]:
        return leg_input_names(self.variant)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PpoConfig":
        """Settings a run saved; ones it predates get today's defaults."""
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


def _is_number(value: object) -> bool:
    """A finite real number, but not a bool (JSON true would pass as 1)."""
    return (isinstance(value, int | float) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def leg_input_names(variant: str) -> tuple[str, ...]:
    """What each leg reads in a variant, in ``PerLegController.leg_inputs`` order."""
    return ModularNeuralEncoding(**MODULAR_CONTROLLERS[VARIANTS[variant]]._asdict()).input_names


def ppo_spec(variant: str) -> EvalSpec:
    """The CMA-ES comparison runs' evaluation spec, for a variant's inputs."""
    return EvalSpec(
        morphology=BODY,
        terrains=tuple(TERRAINS[name] for name in FLOORS),
        sim=SIM,
        controller=VARIANTS[variant],
        symmetry="none",
        duration=MIN_EVAL_SECONDS,
    )


# --- policy ------------------------------------------------------------------ #


def _gaussian_log_prob(
    mean: torch.Tensor, log_std: torch.Tensor, action: torch.Tensor,
) -> torch.Tensor:
    """Log density of ``action`` under independent Gaussians, summed over the
    last axis (the 12 joints)."""
    z = (action - mean) * torch.exp(-log_std)
    return (-0.5 * z * z - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


class PpoPolicy(nn.Module):
    """Actor shared by the six legs, learned log std, and the critic.

    ``actor``: per-leg inputs (..., 6, n) -> (..., 6, 2) Gaussian means of the
    pre-squash hip and knee actions. ``log_std``: (hip, knee), the same for
    every leg. ``critic``: all six legs' inputs concatenated plus the fraction
    of the episode elapsed (..., 6 n + 1) -> value; ``critic_inputs`` widens
    that for the privileged critic (``PpoConfig.critic_inputs``).

    The actor's last layer starts at zero weights and the standing bias, so
    the mean command is exactly the standing pose whatever the sensors say.
    The other layers are orthogonal with gain sqrt(2) (the critic's output
    gain 1), as in common PPO implementations.
    """

    def __init__(self, inputs: int, hidden: int = 64, critic_hidden: int = 128,
                 init_log_std: float = -1.0, critic_inputs: int | None = None) -> None:
        super().__init__()
        self.inputs = inputs
        self.critic_inputs = NUM_LEGS * inputs + 1 if critic_inputs is None else critic_inputs
        self.actor = nn.Sequential(
            nn.Linear(inputs, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        self.log_std = nn.Parameter(torch.full((2,), float(init_log_std)))
        self.critic = nn.Sequential(
            nn.Linear(self.critic_inputs, critic_hidden), nn.Tanh(),
            nn.Linear(critic_hidden, critic_hidden), nn.Tanh(),
            nn.Linear(critic_hidden, 1),
        )
        for layer in [*self.actor, *self.critic]:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)
        nn.init.zeros_(self.actor[-1].weight)
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.tensor([0.0, STANDING_BIAS]))

    def joint_log_std(self) -> torch.Tensor:
        """(12,) log std in joint order: hip, knee, hip, knee, ..."""
        return self.log_std.repeat(NUM_LEGS)

    def log_prob(self, leg_inputs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Log-probability of (..., 12) pre-squash actions, summed over joints."""
        mean = self.actor(leg_inputs).flatten(-2)
        return _gaussian_log_prob(mean, self.joint_log_std(), actions)

    def value(self, critic_inputs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_inputs).squeeze(-1)

    def entropy(self) -> torch.Tensor:
        """Entropy of the 12-joint action distribution (state-independent)."""
        return (0.5 * (1 + math.log(2 * math.pi)) + self.joint_log_std()).sum()


def new_policy(config: PpoConfig) -> PpoPolicy:
    """A freshly initialised policy, the same for the same seed."""
    with torch.random.fork_rng():  # leave the caller's torch RNG alone
        torch.manual_seed(config.seed)
        return PpoPolicy(len(config.input_names), config.hidden, config.critic_hidden,
                         config.init_log_std, config.critic_inputs)


def numpy_weights(policy: PpoPolicy) -> dict[str, np.ndarray]:
    """The policy's weights as numpy arrays (cheap to send to workers)."""
    return {k: v.detach().cpu().numpy().copy() for k, v in policy.state_dict().items()}


def load_weights(policy: PpoPolicy, weights: dict) -> None:
    policy.load_state_dict({k: torch.as_tensor(np.asarray(v)) for k, v in weights.items()})


# --- reward ------------------------------------------------------------------ #


class FitnessReward:
    """Per-control-step reward whose episode sum is ``RolloutResult.fitness``.

    ``start(sim)`` must see the state at t = 0 (``PpoController.observe``
    calls it before the first step); afterwards call it as ``on_step`` of
    ``HexapodSim.rollout``. Each step earns the change in
    ``forward - LATERAL_WEIGHT |lateral| - YAW_WEIGHT |yaw|``, computed with
    the same operations as ``HexapodSim._rollout`` (course along the heading
    at t = 0, yaw accumulated step by step), so these terms telescope to the
    rollout's own numbers. From the stand-up second on (or t = 0 with
    ``leg_gap_from_start``), a step with the body too low costs
    ``LOW_BODY_WEIGHT / (steps after the stand-up)``, the first one also
    ``LOW_BODY_PENALTY``; legs too close the same with the leg-gap weights.
    Clearance and leg gap are re-measured here (they read the state only):
    ``on_step`` gets nothing but the simulator.

    Flips: ``RolloutResult`` judges ``upright`` on the final state only, but
    a -1 on the last step would barely reach the actions that caused a flip
    seconds earlier (GAE's horizon is about 2 s). So the reward hands out
    the change in a running score: the dense terms so far while the core is
    upright (the rollout's own test, ``UPRIGHT_MIN_UP_Z``), ``FAILURE_FITNESS``
    while it is not. The step the robot goes over pays ``FAILURE_FITNESS``
    minus everything earned so far, steps on its back earn 0 and a step that
    rights it again pays the difference back (the dense score, which may be
    worse than ``FAILURE_FITNESS``). The sum over the episode is unchanged:
    the score of the final state, as in ``RolloutResult.fitness``.

    Raises
    ------
    ValueError
        If ``SimConfig.measure_from`` is set (distance would count from a
        later start point; not supported) or ``SimConfig.rules_until_m`` (its
        fractions are only known when the line is reached; not supported).
    """

    def __init__(self, sim: HexapodSim, duration: float = MIN_EVAL_SECONDS) -> None:
        config = sim.config
        if config.measure_from:
            msg = "FitnessReward does not support SimConfig.measure_from"
            raise ValueError(msg)
        if config.rules_until_m is not None:
            msg = "FitnessReward does not support SimConfig.rules_until_m"
            raise ValueError(msg)
        steps = math.ceil(duration / sim.control_dt - 1e-9)  # as HexapodSim._rollout
        self._stand_up_steps = round(STAND_UP_SECONDS / sim.control_dt)
        self._legs_from = 0 if config.leg_gap_from_start else self._stand_up_steps
        self._min_clearance = config.min_body_clearance
        self._leg_rule = config.min_leg_gap
        self._low_cost = LOW_BODY_WEIGHT / (steps - self._stand_up_steps)
        self._close_cost = LEG_GAP_WEIGHT / (steps - self._legs_from)
        self._core = sim.core_body
        self._step = -1  # start() not called yet

    def start(self, sim: HexapodSim) -> None:
        """Remember where the course starts (the rollout's t = 0 state)."""
        self._origin = sim.data.xpos[self._core][:2].copy()
        self._forward, self._left = sim._heading()  # noqa: SLF001 - the rollout's own definition
        self._heading = math.atan2(self._forward[1], self._forward[0])
        self._yaw = 0.0
        self._score = 0.0
        self._dense = 0.0  # progress and penalties so far: the score if upright
        self._running = 0.0  # the running score, = rewards handed out so far
        self._step = 0
        self._low_seen = self._close_seen = False

    def __call__(self, sim: HexapodSim) -> float:
        """Reward for the control step just simulated."""
        if self._step < 0:
            msg = "FitnessReward.start() must see the t = 0 state first"
            raise RuntimeError(msg)
        moved = sim.data.xpos[self._core][:2] - self._origin
        now_forward, _ = sim._heading()  # noqa: SLF001
        now = math.atan2(now_forward[1], now_forward[0])
        self._yaw += (now - self._heading + math.pi) % (2 * math.pi) - math.pi
        self._heading = now
        score = (float(moved @ self._forward) - LATERAL_WEIGHT * abs(float(moved @ self._left))
                 - YAW_WEIGHT * abs(self._yaw))
        reward = score - self._score
        self._score = score
        if self._step >= self._stand_up_steps and sim.body_clearance() < self._min_clearance:
            reward -= self._low_cost + (0.0 if self._low_seen else LOW_BODY_PENALTY)
            self._low_seen = True
        if (self._leg_rule is not None and self._step >= self._legs_from
                and sim.leg_gap() < self._leg_rule):
            reward -= self._close_cost + (0.0 if self._close_seen else LEG_GAP_PENALTY)
            self._close_seen = True
        self._step += 1
        self._dense += reward
        # The change in the running score: the dense reward itself while the
        # robot stays upright, everything at once when it goes over or back.
        running = self._dense if self.upright(sim) else FAILURE_FITNESS
        reward, self._running = running - self._running, running
        return reward

    def upright(self, sim: HexapodSim) -> bool:
        """``HexapodSim._rollout``'s test of the final state, on the current one."""
        return bool(sim.data.xmat[self._core].reshape(3, 3)[2, 2] > UPRIGHT_MIN_UP_Z)

    @property
    def penalties_paid(self) -> tuple[bool, bool]:
        """Whether the fixed low-body and close-legs penalties were charged
        yet (each is paid once per episode)."""
        if self._step < 0:
            return False, False
        return self._low_seen, self._close_seen


def privileged_inputs(sim: HexapodSim, reward: FitnessReward) -> np.ndarray:
    """What the privileged critic reads besides the actor's inputs: the
    simulator state that decides the future reward but that the actor's
    sensors do not show (``PRIVILEGED_INPUTS`` numbers, each scaled to about
    +-1). Reads the state only; the physics is untouched.

    In order: the 12 joint angles (``joint_names`` order, times
    ``servo_signs`` so they follow the commands' convention, / (pi/2)); the
    12 joint speeds (same signs, / 5 rad/s, clipped to +-3); the core's
    linear and angular velocity in its own frame (/ 0.3 m/s and / 0.5 rad/s,
    clipped to +-3; MuJoCo's ``cvel``, the linear part at the subtree's
    centre of mass); (core height - 0.1 m) x 10; the floor, one-hot over
    ``FLOORS`` (all zero on any other); whether the low-body and close-legs
    penalties were paid yet; and the margins to the two rules, (clearance -
    ``min_body_clearance``) and (leg gap - ``min_leg_gap``), x 20 and
    clipped to +-3. Only training uses it; the robot runs the actor alone.
    """
    model, data = sim.model, sim.data
    actuators = sim._actuators  # noqa: SLF001 - the servos in joint_names() order
    joints = model.actuator_trnid[actuators, 0]
    angles = data.qpos[model.jnt_qposadr[joints]] * sim.servo_signs / (np.pi / 2)
    speeds = np.clip(data.qvel[model.jnt_dofadr[joints]] * sim.servo_signs / 5.0, -3.0, 3.0)
    rotation = data.xmat[sim.core_body].reshape(3, 3)
    velocity = data.cvel[sim.core_body]  # (angular, linear) in the world frame
    linear = np.clip(rotation.T @ velocity[3:] / 0.3, -3.0, 3.0)
    angular = np.clip(rotation.T @ velocity[:3] / 0.5, -3.0, 3.0)
    height = (data.xpos[sim.core_body][2] - 0.1) * 10.0
    floor = np.array([float(sim.terrain.name == name) for name in FLOORS])
    paid = np.array(reward.penalties_paid, dtype=float)
    rule = sim.config.min_leg_gap or 0.0
    margins = np.clip([(sim.body_clearance() - sim.config.min_body_clearance) * 20.0,
                       (sim.leg_gap() - rule) * 20.0], -3.0, 3.0)
    return np.concatenate([angles, speeds, linear, angular, [height], floor, paid, margins])


# --- controller and episodes ------------------------------------------------- #


@dataclass
class Episode:
    """One recorded rollout: per decision (= per control step, unless the
    run has an ``action_repeat``), what PPO learns from.

    ``rewards`` sums to ``result["fitness"]``; ``correction`` is what the last
    decision got added for that (rounding only, unless the rollout diverged
    or left the floor: a flip is charged when it happens).
    """

    leg_inputs: np.ndarray  # (T, 6, n) float32
    critic_inputs: np.ndarray  # (T, PpoConfig.critic_inputs) float32
    actions: np.ndarray  # (T, 12) pre-squash, float32
    log_probs: np.ndarray  # (T,) summed over the 12 joints
    values: np.ndarray  # (T,) critic estimate when the decision was taken
    rewards: np.ndarray  # (T,) float64, summed over the decision's control steps
    result: dict  # RolloutResult.to_dict()
    terrain: str
    correction: float
    control_steps: int  # commands the rollout asked for (T x action_repeat, or fewer at the end)

    @property
    def steps(self) -> int:
        """Decisions (transitions)."""
        return len(self.rewards)


class PpoController(PerLegController):
    """The PPO policy driving the robot: ``network`` returns ``tanh(a)`` per
    leg, with ``a`` the actor's mean (deterministic, for evaluation) or a
    sample around it (``stochastic``, seeded by ``seed``; ``reset`` restarts
    the noise, so a rerun repeats the episode).

    With ``record`` (implied by ``reward``) every decision keeps the per-leg
    inputs, the critic input (all legs' inputs + ``t / duration``, then with
    ``privileged`` the simulator state of ``privileged_inputs``), the
    action, its log-probability summed over the 12 joints and the critic's
    value; with ``reward`` (a ``FitnessReward``) pass ``on_step`` to the
    rollout and ``episode(result)`` returns everything as an ``Episode``.

    ``action_repeat``: the network decides on every ``action_repeat``-th
    control step (from the first) and the command is held on the others, so
    one decision (one sampled action, one log-probability, one value) covers
    that many control steps; the rollout still runs at the control rate.
    """

    def __init__(
        self,
        policy: PpoPolicy,
        variant: str = "tripod",
        frequency: float | None = DEFAULT_FREQUENCY,
        *,
        control_dt: float = 0.02,
        stochastic: bool = False,
        seed: int | None = None,
        record: bool = False,
        reward: FitnessReward | None = None,
        duration: float = MIN_EVAL_SECONDS,
        action_repeat: int = 1,
        privileged: bool = False,
    ) -> None:
        if variant not in VARIANTS:
            msg = f"variant must be one of {tuple(VARIANTS)}, got {variant!r}"
            raise ValueError(msg)
        modular = MODULAR_CONTROLLERS[VARIANTS[variant]]
        if policy.inputs != len(leg_input_names(variant)):
            msg = (f"the policy reads {policy.inputs} inputs per leg, the {variant} variant "
                   f"has {len(leg_input_names(variant))}")
            raise ValueError(msg)
        if not _is_whole(action_repeat) or action_repeat < 1:
            msg = f"action_repeat must be a whole number >= 1, got {action_repeat!r}"
            raise ValueError(msg)
        self.policy = policy
        self.stochastic = stochastic
        self.record = record or reward is not None
        self.reward = reward
        self.duration = duration
        self.action_repeat = action_repeat
        self.privileged = privileged and self.record  # only training reads the critic
        if self.record:
            wanted = (NUM_LEGS * policy.inputs + 1
                      + (PRIVILEGED_INPUTS if self.privileged else 0))
            if policy.critic_inputs != wanted:
                kind = "privileged" if self.privileged else "plain"
                msg = (f"the policy's critic reads {policy.critic_inputs} inputs, a {kind} "
                       f"critic of the {variant} variant {wanted}")
                raise ValueError(msg)
            if self.privileged and reward is None:
                msg = "the privileged critic reads the reward's penalty flags: pass reward"
                raise ValueError(msg)
        self._seed = seed
        self._noise = torch.Generator() if stochastic else None
        super().__init__(frequency, None, modular.clock, modular.side, modular.contacts,
                         False, control_dt)

    def reset(self) -> None:
        super().reset()
        self._t = 0.0
        self._steps = 0  # decisions (network calls)
        self._control_steps = 0  # commands asked for
        self._state: np.ndarray | None = None  # privileged_inputs at the current decision
        self._legs: list[np.ndarray] = []
        self._critic: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._log_probs: list[float] = []
        self._values: list[float] = []
        self._rewards: list[float] = []
        if self._noise is not None:
            if self._seed is None:
                self._noise.seed()
            else:
                self._noise.manual_seed(self._seed)

    def observe(self, sim: HexapodSim) -> None:
        super().observe(sim)
        if self.reward is not None and self._control_steps == 0:
            self.reward.start(sim)  # the rollout's t = 0 state, before any step
        if self.privileged and self._control_steps % self.action_repeat == 0:
            self._state = privileged_inputs(sim, self.reward)

    def __call__(self, t: float) -> np.ndarray:
        self._t = t
        decide = self._control_steps % self.action_repeat == 0
        self._control_steps += 1
        if decide:
            return super().__call__(t)
        return self._command.copy()  # hold the last decision's command

    def network(self, inputs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(inputs, dtype=torch.float32)
        with torch.no_grad():
            mean = self.policy.actor(x)  # (6, 2)
            action = mean
            if self.stochastic:
                noise = torch.randn(mean.shape, generator=self._noise)
                action = mean + torch.exp(self.policy.log_std) * noise
            if self.record:
                flat = action.reshape(-1)
                critic_input = torch.cat([x.reshape(-1), torch.tensor([self._t / self.duration])])
                if self.privileged:
                    critic_input = torch.cat(
                        [critic_input, torch.as_tensor(self._state, dtype=torch.float32)])
                self._legs.append(x.numpy())
                self._critic.append(critic_input.numpy())
                self._actions.append(flat.numpy())
                self._log_probs.append(float(_gaussian_log_prob(
                    mean.reshape(-1), self.policy.joint_log_std(), flat)))
                self._values.append(float(self.policy.value(critic_input)))
        self._steps += 1
        return np.tanh(action.numpy().astype(float))

    def on_step(self, sim: HexapodSim) -> None:
        """``HexapodSim.rollout``'s ``on_step``: the reward of the step."""
        self._rewards.append(self.reward(sim))

    def episode(self, result: RolloutResult, terrain: str = "") -> Episode:
        """The recorded episode, its last reward corrected so that the
        rewards sum to ``result.fitness``.

        A decision's reward is the sum of the rewards of the control steps it
        covers. A rollout that breaks off (diverged, off the terrain) has
        computed the command of its last step but never simulated it, so that
        step has no reward of its own (if it starts a decision, that decision
        gets the correction alone).
        """
        steps, decisions = self._control_steps, len(self._actions)
        if (decisions == 0 or decisions != -(-steps // self.action_repeat)
                or len(self._rewards) not in (steps, steps - 1)):
            msg = (f"recorded {decisions} decisions over {steps} control steps and "
                   f"{len(self._rewards)} rewards: pass on_step=controller.on_step to the rollout")
            raise ValueError(msg)
        rewards = np.zeros(steps)
        rewards[: len(self._rewards)] = self._rewards
        if self.action_repeat > 1:
            rewards = np.add.reduceat(rewards, np.arange(0, steps, self.action_repeat))
        correction = result.fitness - math.fsum(rewards)
        rewards[-1] += correction
        return Episode(
            leg_inputs=np.stack(self._legs),
            critic_inputs=np.stack(self._critic),
            actions=np.stack(self._actions),
            log_probs=np.asarray(self._log_probs),
            values=np.asarray(self._values),
            rewards=rewards,
            result=result.to_dict(),
            terrain=terrain,
            correction=correction,
            control_steps=steps,
        )


def run_episode(
    sim: HexapodSim,
    policy: PpoPolicy,
    config: PpoConfig,
    seed: int | None,
    *,
    stochastic: bool = True,
    duration: float = MIN_EVAL_SECONDS,
) -> Episode:
    """One recorded 15 s training episode (through ``HexapodSim.rollout``),
    with the run's decision rate and critic."""
    controller = PpoController(
        policy, config.variant, config.frequency, control_dt=sim.control_dt,
        stochastic=stochastic, seed=seed, reward=FitnessReward(sim, duration), duration=duration,
        action_repeat=config.action_repeat, privileged=config.critic == "privileged",
    )
    result = sim.rollout(controller, duration, on_step=controller.on_step)
    return controller.episode(result, sim.terrain.name)


# --- learning ---------------------------------------------------------------- #


def gae(
    rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised advantage estimates and value targets of one episode whose
    last step is terminal (nothing is bootstrapped after it).

    ``delta_t = r_t + gamma V_{t+1} - V_t`` (``V_T = 0``) and
    ``A_t = delta_t + gamma lam A_{t+1}``; the value target is ``A_t + V_t``.
    """
    rewards = np.asarray(rewards, dtype=float)
    values = np.asarray(values, dtype=float)
    advantages = np.zeros(len(rewards))
    running = next_value = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values


@dataclass
class RunningStd:
    """Running mean and variance (parallel update of Chan et al.), used for
    the standard deviation of the discounted return."""

    mean: float = 0.0
    var: float = 1.0
    count: float = 1e-4

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return
        batch_mean, batch_var, n = float(values.mean()), float(values.var()), values.size
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + batch_var * n
                    + delta**2 * self.count * n / total) / total
        self.count = total

    @property
    def std(self) -> float:
        return math.sqrt(self.var + 1e-8)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """``R_t = gamma R_{t-1} + r_t`` from the episode start (what reward
    scaling tracks: the return accumulated so far, as in VecNormalize)."""
    out = np.zeros(len(rewards))
    running = 0.0
    for t, reward in enumerate(rewards):
        running = gamma * running + reward
        out[t] = running
    return out


def returns_to_go(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """``G_t = r_t + gamma G_{t+1}`` with nothing after the last step: the
    Monte-Carlo discounted return the critic estimates."""
    out = np.zeros(len(rewards))
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def explained_variance_mc(episodes: list[Episode], scale: float, gamma: float) -> float:
    """``1 - Var(G - V) / Var(G)`` of the critic's recorded values ``V``
    against the Monte-Carlo returns ``G`` of the rewards divided by
    ``scale`` (the units the critic learns in). Unlike ``explained_variance``
    (against GAE targets, which are built from the same values) it does not
    flatter the critic: a critic that only knows the time scores about 0.1
    on the posture plateau."""
    returns = np.concatenate([returns_to_go(e.rewards / scale, gamma) for e in episodes])
    values = np.concatenate([e.values for e in episodes])
    spread = float(np.var(returns))
    return float(1 - np.var(returns - values) / spread) if spread > 0 else 0.0


def make_batch(
    episodes: list[Episode], scale: float, gamma: float, lam: float,
) -> dict[str, torch.Tensor]:
    """Stack episodes into training tensors, with rewards divided by
    ``scale`` and the GAE advantages and value targets computed per episode."""
    advantages, returns = [], []
    for episode in episodes:
        adv, ret = gae(episode.rewards / scale, episode.values, gamma, lam)
        advantages.append(adv)
        returns.append(ret)

    def stack(name: str) -> torch.Tensor:
        return torch.as_tensor(np.concatenate([getattr(e, name) for e in episodes]),
                               dtype=torch.float32)

    return {
        "leg_inputs": stack("leg_inputs"),
        "critic_inputs": stack("critic_inputs"),
        "actions": stack("actions"),
        "log_probs": stack("log_probs"),
        "values": stack("values"),
        "advantages": torch.as_tensor(np.concatenate(advantages), dtype=torch.float32),
        "returns": torch.as_tensor(np.concatenate(returns), dtype=torch.float32),
    }


def make_optimizer(policy: PpoPolicy, config: PpoConfig) -> torch.optim.Adam:
    return torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)


def ppo_update(
    policy: PpoPolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    config: PpoConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Clipped PPO: ``config.epochs`` passes over the batch in random
    minibatches of about ``config.minibatch_steps`` steps (decisions).

    Gradients are clipped to ``max_grad_norm`` together, or with
    ``separate_grad_clip`` the actor's (with ``log_std``) and the critic's
    each on their own. With ``target_kl`` the passes stop after the first
    epoch whose mean approximate KL exceeds it.

    Returns the mean (over all minibatches) policy loss, value loss,
    approximate KL divergence (``(r - 1) - log r``) and fraction of clipped
    ratios, the critic's explained variance before the update (against the
    GAE targets) and the number of epochs run.
    """
    n = len(batch["returns"])
    minibatches = max(1, round(n / config.minibatch_steps))
    returns, values = batch["returns"].numpy(), batch["values"].numpy()
    spread = float(np.var(returns))
    explained = float(1 - np.var(returns - values) / spread) if spread > 0 else 0.0
    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "approx_kl": [],
                                     "clip_fraction": []}
    actor_parameters = [*policy.actor.parameters(), policy.log_std]
    critic_parameters = list(policy.critic.parameters())
    epochs = 0
    for _ in range(config.epochs):
        epochs += 1
        epoch_kl: list[float] = []
        for index in np.array_split(rng.permutation(n), minibatches):
            mb = torch.as_tensor(index)
            advantages = batch["advantages"][mb]
            advantages = (advantages - advantages.mean()) / (advantages.std(correction=0) + 1e-8)
            log_prob = policy.log_prob(batch["leg_inputs"][mb], batch["actions"][mb])
            log_ratio = log_prob - batch["log_probs"][mb]
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1 - config.clip, 1 + config.clip)
            policy_loss = torch.max(-advantages * ratio, -advantages * clipped).mean()
            value = policy.value(batch["critic_inputs"][mb])
            value_loss = ((value - batch["returns"][mb]) ** 2).mean()
            loss = policy_loss + config.value_coef * value_loss
            if config.entropy_coef:
                loss = loss - config.entropy_coef * policy.entropy()
            optimizer.zero_grad()
            loss.backward()
            if config.separate_grad_clip:
                nn.utils.clip_grad_norm_(actor_parameters, config.max_grad_norm)
                nn.utils.clip_grad_norm_(critic_parameters, config.max_grad_norm)
            else:
                nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                stats["policy_loss"].append(float(policy_loss))
                stats["value_loss"].append(float(value_loss))
                stats["approx_kl"].append(float(((ratio - 1) - log_ratio).mean()))
                epoch_kl.append(stats["approx_kl"][-1])
                clipped_share = ((ratio - 1).abs() > config.clip).float().mean()
                stats["clip_fraction"].append(float(clipped_share))
        if config.target_kl is not None and np.mean(epoch_kl) > config.target_kl:
            break
    return {**{k: float(np.mean(v)) for k, v in stats.items()}, "explained_variance": explained,
            "epochs": epochs}


# --- worker processes (top-level so they pickle under macOS "spawn") --------- #


class EpisodeRunner:
    """Runs training episodes and evaluations in one process, with one
    simulator per floor (built on first use) and one policy whose weights are
    replaced for every job."""

    def __init__(self, spec: EvalSpec, config: PpoConfig) -> None:
        self.spec = spec
        self.config = config
        self.policy = PpoPolicy(len(config.input_names), config.hidden, config.critic_hidden,
                                critic_inputs=config.critic_inputs)
        self._sims: dict[str, HexapodSim] = {}

    def sim(self, terrain: str) -> HexapodSim:
        if terrain not in self._sims:
            self._sims[terrain] = HexapodSim(self.spec.morphology, self.spec.terrain(terrain),
                                             self.spec.sim)
        return self._sims[terrain]

    def run(self, job: tuple) -> Episode | dict:
        """``("episode", weights, terrain, seed)`` -> ``Episode``;
        ``("evaluate", weights, terrain, duration, measure_legs)`` ->
        ``RolloutResult.to_dict()`` of the deterministic policy."""
        kind, weights, terrain, *rest = job
        load_weights(self.policy, weights)
        sim = self.sim(terrain)
        if kind == "episode":
            (seed,) = rest
            return run_episode(sim, self.policy, self.config, seed, duration=self.spec.duration)
        duration, measure_legs = rest
        controller = PpoController(self.policy, self.config.variant, self.config.frequency,
                                   control_dt=sim.control_dt,
                                   action_repeat=self.config.action_repeat)
        return sim.rollout(controller, duration, measure_legs=measure_legs).to_dict()


_RUNNER: EpisodeRunner | None = None


def _init_worker(spec: EvalSpec, config: PpoConfig) -> None:
    global _RUNNER  # noqa: PLW0603 - one runner per worker process
    # Ctrl-C reaches the whole process group; the main process handles it and
    # shuts the pool down, so workers must not die mid-task.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_exit_when_orphaned, args=(os.getppid(),), daemon=True).start()
    torch.set_num_threads(1)
    _RUNNER = EpisodeRunner(spec, config)


def _run_job(job: tuple) -> Episode | dict:
    return _RUNNER.run(job)


class Workers:
    """Runs jobs in-process (``workers=1``) or across spawned processes."""

    def __init__(self, spec: EvalSpec, config: PpoConfig, workers: int) -> None:
        self._executor: ProcessPoolExecutor | None = None
        self._local: EpisodeRunner | None = None
        if workers > 1:
            self._executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(spec, config),
            )
        else:
            self._local = EpisodeRunner(spec, config)

    def map(self, jobs: list[tuple]) -> list:
        if self._local is not None:
            return [self._local.run(job) for job in jobs]
        # Workers start while jobs are submitted; starting them with Ctrl-C
        # ignored keeps a stop during their start-up from printing tracebacks.
        with _stop_signals_ignored(signal.SIGINT, signal.SIGHUP):
            results = self._executor.map(_run_job, jobs)
        return list(results)

    def close(self) -> None:
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def evaluate_policy(workers: Workers, spec: EvalSpec, weights: dict) -> dict:
    """The deterministic policy on every floor of the spec (15 s each):
    ``{"fitness": mean, "terrains": {floor: RolloutResult.to_dict()}}``."""
    floors = [t.name for t in spec.terrains]
    results = workers.map([("evaluate", weights, name, spec.duration, False) for name in floors])
    return {
        "fitness": float(np.mean([r["fitness"] for r in results])),
        "terrains": dict(zip(floors, results, strict=True)),
    }


# --- runs -------------------------------------------------------------------- #


@dataclass
class PpoState:
    """Everything besides the policy and Adam that a run needs to continue,
    saved in ``checkpoint.pt`` after every iteration."""

    rng: np.random.Generator
    reward_std: RunningStd = field(default_factory=RunningStd)
    iteration: int = 0  # iterations completed
    env_steps: int = 0
    rollouts: int = 0
    history: list[dict] = field(default_factory=list)  # rows with ROW_COLUMNS
    # iteration -> DIAGNOSTIC_COLUMNS values (not in the rows: see ROW_COLUMNS)
    diagnostics: dict[int, dict] = field(default_factory=dict)
    champion: dict | None = None
    champion_weights: dict | None = None  # state dict of the champion policy
    session: int = 1
    elapsed: float = 0.0


def preflight(spec: EvalSpec, config: PpoConfig) -> None:
    """Fail before anything is written if the run cannot work.

    Raises
    ------
    ValueError
        If the spec's controller does not match the variant, the spec asks
        for something the reward cannot follow, or the body cannot be built.
    """
    if spec.controller != config.controller:
        msg = f"spec controller {spec.controller!r} does not match variant {config.variant!r}"
        raise ValueError(msg)
    if spec.sim.measure_from:
        msg = "PPO's dense reward does not support measure_from"
        raise ValueError(msg)
    if not spec.terrains:
        msg = "Give at least one floor to train on"
        raise ValueError(msg)
    HexapodSim(spec.morphology, spec.terrains[0], spec.sim)


def _state_dict_copy(policy: PpoPolicy) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in policy.state_dict().items()}


def _save_checkpoint(run_dir: Path, state: PpoState, policy: PpoPolicy,
                     optimizer: torch.optim.Optimizer) -> None:
    payload = {
        "format": 1,
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": state.rng.bit_generator.state,
        "reward_std": state.reward_std.to_dict(),
        "iteration": state.iteration,
        "env_steps": state.env_steps,
        "rollouts": state.rollouts,
        "history": state.history,
        "diagnostics": state.diagnostics,  # an older ppo.py ignores (and drops) it
        "champion": state.champion,
        "champion_weights": state.champion_weights,
        "session": state.session,
        "elapsed": state.elapsed,
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    _write_atomic(run_dir / CHECKPOINT, buffer.getvalue())


def _load_checkpoint(
    run_dir: Path, config: PpoConfig,
) -> tuple[PpoState, PpoPolicy, torch.optim.Optimizer]:
    saved = torch.load(run_dir / CHECKPOINT, weights_only=True)
    policy = new_policy(config)
    policy.load_state_dict(saved["policy"])
    optimizer = make_optimizer(policy, config)
    optimizer.load_state_dict(saved["optimizer"])
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = saved["rng"]
    diagnostics = saved.get("diagnostics", {})  # older checkpoints: none
    history = []
    for row in saved["history"]:
        # A first version of the tuned settings kept the diagnostics in the
        # rows: moved out, so the rows have ROW_COLUMNS again.
        moved = {k: row[k] for k in DIAGNOSTIC_COLUMNS if k in row}
        if moved:
            diagnostics.setdefault(row["iteration"], moved)
        history.append({k: v for k, v in row.items() if k not in DIAGNOSTIC_COLUMNS})
    state = PpoState(
        rng=rng,
        reward_std=RunningStd(**saved["reward_std"]),
        iteration=saved["iteration"],
        env_steps=saved["env_steps"],
        rollouts=saved["rollouts"],
        history=history,
        diagnostics=diagnostics,
        champion=saved["champion"],
        champion_weights=saved["champion_weights"],
        session=saved["session"],
        elapsed=saved["elapsed"],
    )
    return state, policy, optimizer


def _csv_row(row: dict, diagnostics: dict[int, dict]) -> dict:
    """A history row with its iteration's diagnostics (none: left empty)."""
    return {**row, **diagnostics.get(row["iteration"], {})}


def _write_history(run_dir: Path, state: PpoState) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(_csv_row(row, state.diagnostics) for row in state.history)
    _write_atomic(run_dir / "history.csv", buffer.getvalue().encode())


def _write_champion(run_dir: Path, state: PpoState, *, in_progress: bool, **extra: object) -> None:
    """``policy_best.pt`` first, then ``best.json`` that points to it."""
    config = PpoConfig.from_dict(state.champion["ppo"])
    buffer = io.BytesIO()
    torch.save({
        "policy": state.champion_weights,
        "variant": config.variant,
        "frequency_hz": config.frequency,
        "inputs": len(config.input_names),
        "hidden": config.hidden,
        "critic_hidden": config.critic_hidden,
        "critic_inputs": config.critic_inputs,
        "action_repeat": config.action_repeat,  # the actor decides every this many control steps
        "iteration": state.champion["iteration"],
        "fitness": state.champion["fitness"],
    }, buffer)
    _write_atomic(run_dir / POLICY_FILE, buffer.getvalue())
    record = {**state.champion, "in_progress": in_progress, "iterations_completed": state.iteration,
              **extra}
    record.setdefault("interrupted", False)
    _write_atomic(run_dir / "best.json", json.dumps(record, indent=2).encode())


def _champion_record(spec: EvalSpec, config: PpoConfig, state: PpoState, policy: PpoPolicy,
                     evaluation: dict) -> dict:
    return {
        "fitness": evaluation["fitness"],
        "method": "ppo (comparison baseline; the project's own learning is CMA-ES)",
        "iteration": state.iteration - 1,  # the iteration whose update gave this policy
        "env_steps": state.env_steps,
        "rollouts": state.rollouts,
        "weights": POLICY_FILE,
        "variant": config.variant,
        "controller_inputs": config.controller,
        "frequency_hz": config.frequency,
        "input_names": list(config.input_names),
        "log_std": [float(v) for v in policy.log_std.detach()],
        "terrains": evaluation["terrains"],
        "spec": spec.to_dict(),
        "ppo": config.to_dict(),
    }


def _plot_history(history: list[dict], path: Path) -> None:
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    iterations = [row["iteration"] for row in history]
    evaluated = [row for row in history if row["eval_fitness"] != ""]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(iterations, [row["train_return"] for row in history], alpha=0.6,
            label="training episodes (noisy policy), mean")
    ax.plot([row["iteration"] for row in evaluated], [row["eval_fitness"] for row in evaluated],
            "o-", markersize=3, label="policy mean, 3 floors")
    ax.plot([row["iteration"] for row in evaluated], [row["champion"] for row in evaluated],
            "--", label="champion")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("fitness (m, forward minus drift penalties)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(spec: EvalSpec, config: PpoConfig, run_dir: Path) -> dict:
    """Train a new PPO run and return the champion record (``best.json``).

    On Ctrl-C (inside ``graceful_stops``) the last complete iteration is
    kept, its policy evaluated if it was not yet, and the record has
    ``interrupted`` set. Stopped before the first iteration finished, the
    directory is left as if the run never started and KeyboardInterrupt is
    raised.
    """
    preflight(spec, config)
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in STALE_OUTPUTS:
        (run_dir / name).unlink(missing_ok=True)
    saved = {"method": "ppo", "spec": spec.to_dict(), "ppo": config.to_dict()}
    (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    state = PpoState(rng=np.random.default_rng(config.seed))
    _write_history(run_dir, state)
    policy = new_policy(config)
    try:
        return _run(spec, config, run_dir, state, policy, make_optimizer(policy, config))
    except KeyboardInterrupt:
        if not (run_dir / CHECKPOINT).exists():
            for name in ("config.json", "history.csv"):
                (run_dir / name).unlink(missing_ok=True)
        raise


KEEP = "keep"  # resume(): keep the run's own iteration target


def load_run(run_dir: Path) -> tuple[EvalSpec, PpoConfig]:
    """A PPO run's spec and settings from its ``config.json``.

    Raises
    ------
    ValueError
        If there is no ``config.json`` or it is not a PPO run's.
    """
    path = run_dir / "config.json"
    if not path.exists():
        msg = f"{path} not found - is {run_dir} a PPO run?"
        raise ValueError(msg)
    try:
        saved = json.loads(path.read_text())
        if saved.get("method") != "ppo":
            msg = f"{run_dir} is not a PPO run (no \"method\": \"ppo\" in its config.json)"
            raise ValueError(msg)
        return EvalSpec.from_dict(saved["spec"]), PpoConfig.from_dict(saved["ppo"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        msg = f"{path} is not a valid PPO run config ({error!r})"
        raise ValueError(msg) from error


def resume(
    run_dir: Path, *, iterations: int | None | str = KEEP, workers: int | None = None,
) -> dict:
    """Continue a stopped (or finished) run from its last checkpoint.

    ``iterations`` is the new total target (``None`` = until stopped); by
    default the run's own target is kept.

    Raises
    ------
    ValueError
        If there is no checkpoint, or the target is already reached.
    """
    spec, config = load_run(run_dir)
    if not (run_dir / CHECKPOINT).exists():
        msg = f"{run_dir / CHECKPOINT} not found - nothing to resume in {run_dir}"
        raise ValueError(msg)
    changes: dict = {}
    if iterations != KEEP:
        changes["iterations"] = iterations
    if workers is not None:
        changes["workers"] = max(1, min(workers, config.episodes))
    config = replace(config, **changes)
    state, policy, optimizer = _load_checkpoint(run_dir, config)
    if config.iterations is not None and state.iteration >= config.iterations:
        msg = (f"{run_dir} already has {state.iteration} iterations; pass a larger "
               "--iterations or --forever")
        raise ValueError(msg)
    preflight(spec, config)
    saved = json.loads((run_dir / "config.json").read_text())
    saved["ppo"] = config.to_dict()
    (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    state.session += 1
    return _run(spec, config, run_dir, state, policy, optimizer)


def _run(  # noqa: C901, PLR0915 - the iteration loop keeps its state in closures
    spec: EvalSpec,
    config: PpoConfig,
    run_dir: Path,
    state: PpoState,
    policy: PpoPolicy,
    optimizer: torch.optim.Optimizer,
) -> dict:
    torch.set_num_threads(1)  # the update is small; one thread also keeps it deterministic
    workers = Workers(spec, config, config.workers)
    # history.csv is a view of the checkpoint: rebuilt here, so a run killed
    # between writing a row and saving the checkpoint leaves no duplicates.
    _write_history(run_dir, state)
    history_file = (run_dir / "history.csv").open("a", newline="")
    history_writer = csv.DictWriter(history_file, fieldnames=HISTORY_COLUMNS)
    session_start = time.perf_counter()
    elapsed_before = state.elapsed
    floors = [t.name for t in spec.terrains]

    def evaluate_and_crown(evaluator: Workers) -> tuple[float, bool]:
        evaluation = evaluate_policy(evaluator, spec, numpy_weights(policy))
        new = state.champion is None or evaluation["fitness"] > state.champion["fitness"]
        if new:
            state.champion = _champion_record(spec, config, state, policy, evaluation)
            state.champion_weights = _state_dict_copy(policy)
            _write_champion(run_dir, state, in_progress=True)
        return evaluation["fitness"], new

    def iterate() -> None:
        iteration = state.iteration
        picks = state.rng.integers(len(floors), size=config.episodes)
        seeds = state.rng.integers(2**63 - 1, size=config.episodes)
        weights = numpy_weights(policy)
        episodes: list[Episode] = workers.map([
            ("episode", weights, floors[pick], int(seed))
            for pick, seed in zip(picks, seeds, strict=True)
        ])
        state.reward_std.update(np.concatenate([
            discounted_returns(e.rewards, config.gamma) for e in episodes
        ]))
        scale = state.reward_std.std
        batch = make_batch(episodes, scale, config.gamma, config.gae_lambda)
        explained_mc = explained_variance_mc(episodes, scale, config.gamma)
        stats = ppo_update(policy, optimizer, batch, config, state.rng)
        state.iteration += 1
        state.env_steps += sum(e.control_steps for e in episodes)
        state.rollouts += len(episodes)

        due = (state.iteration % config.eval_every == 0
               or (config.iterations is not None and state.iteration >= config.iterations))
        fitness, new_champion = evaluate_and_crown(workers) if due else ("", False)
        returns = np.array([e.result["fitness"] for e in episodes])
        log_std = policy.log_std.detach().numpy().astype(float)
        seconds = elapsed_before + time.perf_counter() - session_start
        row = {
            "iteration": iteration,
            "env_steps": state.env_steps,
            "rollouts": state.rollouts,
            "train_return": float(returns.mean()),
            "train_best": float(returns.max()),
            "eval_fitness": fitness,
            "champion": "" if state.champion is None else state.champion["fitness"],
            "log_std": float(log_std.mean()),
            "log_std_hip": float(log_std[0]),
            "log_std_knee": float(log_std[1]),
            **{k: stats[k] for k in ("approx_kl", "clip_fraction", "policy_loss", "value_loss",
                                     "explained_variance")},
            "reward_scale": scale,
            "seconds": seconds,
        }
        state.history.append(row)
        state.diagnostics[iteration] = {"explained_variance_mc": explained_mc,
                                        "epochs": stats["epochs"]}
        state.elapsed = seconds
        _save_checkpoint(run_dir, state, policy, optimizer)  # complete from here on
        history_writer.writerow(_csv_row(row, state.diagnostics))
        history_file.flush()
        evaluated = "" if fitness == "" else f"  eval {fitness:+.3f}"
        champion = "" if state.champion is None else f"  champion {state.champion['fitness']:+.3f}"
        print(
            f"iter {iteration:5d}  return {row['train_return']:+.3f}{evaluated}{champion}  "
            f"log_std {row['log_std_hip']:+.2f}/{row['log_std_knee']:+.2f}  "
            f"kl {row['approx_kl']:.4f}  clip {row['clip_fraction']:.2f}  "
            f"ev {row['explained_variance']:+.2f} (mc {explained_mc:+.2f})  [{seconds:.0f} s]"
            + ("  * new champion" if new_champion else ""),
            flush=True,
        )
        if state.iteration % 10 == 0:
            _plot_history(state.history, run_dir / "fitness.png")

    interrupted = False
    saving = contextlib.ExitStack()  # once a stop is saving, further stops are ignored
    try:
        try:
            if state.iteration:
                print(f"Resuming after iteration {state.iteration - 1}", flush=True)
            while config.iterations is None or state.iteration < config.iterations:
                iterate()
        except KeyboardInterrupt:
            if not state.history:
                raise
            saving.enter_context(_stop_signals_ignored(*STOP_SIGNALS))
            interrupted = True
            print("\nStopping: keeping the last complete iteration (a few seconds)...", flush=True)
            workers.close()
            workers = Workers(spec, config, 1)
            # The stop can land anywhere, e.g. in the middle of the update:
            # continue from the last complete iteration, which is exactly
            # what the checkpoint holds.
            state, policy, optimizer = _load_checkpoint(run_dir, config)

        if state.history[-1]["eval_fitness"] == "":
            # Every run ends with its final policy evaluated (a stop can come
            # between two scheduled evaluations).
            state.history[-1]["eval_fitness"], _ = evaluate_and_crown(workers)
            state.history[-1]["champion"] = state.champion["fitness"]
            _save_checkpoint(run_dir, state, policy, optimizer)
        finished = config.iterations is not None and state.iteration >= config.iterations
        _write_champion(run_dir, state, in_progress=False, interrupted=interrupted,
                        finished=finished)
        _write_history(run_dir, state)
        _plot_history(state.history, run_dir / "fitness.png")
        return json.loads((run_dir / "best.json").read_text())
    finally:
        workers.close()
        history_file.close()
        saving.close()


# --- race -------------------------------------------------------------------- #


def load_champion_policy(run_dir: Path) -> tuple[EvalSpec, PpoConfig, PpoPolicy, dict]:
    """A run's spec, settings, champion policy and ``best.json`` record.

    Raises
    ------
    ValueError
        If the run has no champion yet or its files are unreadable.
    """
    spec, config = load_run(run_dir)
    best = run_dir / "best.json"
    if not best.exists():
        msg = f"{best} not found - {run_dir} has no evaluated policy yet"
        raise ValueError(msg)
    try:
        record = json.loads(best.read_text())
        saved = torch.load(run_dir / record["weights"], weights_only=True)
        policy = PpoPolicy(saved["inputs"], saved["hidden"], saved["critic_hidden"],
                           critic_inputs=saved.get("critic_inputs"))  # older files: plain
        policy.load_state_dict(saved["policy"])
    except (KeyError, TypeError, OSError, RuntimeError, json.JSONDecodeError) as error:
        msg = f"{run_dir} has no readable champion policy ({error!r})"
        raise ValueError(msg) from error
    return spec, config, policy, record


def race(run_dir: Path, floors: tuple[str, ...] = RACE_FLOORS,
         duration: float = RACE_SECONDS) -> dict[str, RolloutResult]:
    """The champion's deterministic policy on each floor for ``duration``
    seconds (default 30 s), with the leg gap measured: the same race as the
    CMA-ES comparison's summary."""
    spec, config, policy, _ = load_champion_policy(run_dir)
    return race_policy(spec, config, policy, floors, duration)


def race_policy(spec: EvalSpec, config: PpoConfig, policy: PpoPolicy,
                floors: tuple[str, ...] = RACE_FLOORS,
                duration: float = RACE_SECONDS) -> dict[str, RolloutResult]:
    """``race`` for a policy already loaded."""
    results = {}
    for name in floors:
        if name not in TERRAINS:
            msg = f"unknown floor {name!r}; choose from {sorted(TERRAINS)}"
            raise ValueError(msg)
        sim = HexapodSim(spec.morphology, spec.terrain(name), spec.sim)
        controller = PpoController(policy, config.variant, config.frequency,
                                   control_dt=sim.control_dt, action_repeat=config.action_repeat)
        results[name] = sim.rollout(controller, duration, measure_legs=True)
    return results


def _race_main(run_dir: Path) -> int:
    try:
        spec, config, policy, record = load_champion_policy(run_dir)
        results = race_policy(spec, config, policy)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    rule = spec.sim.min_leg_gap
    print(f"Race of {run_dir} (PPO {config.variant}, champion of iteration {record['iteration']}, "
          f"fitness {record['fitness']:+.3f}): {RACE_SECONDS:g} s on each floor")
    print(f"  {'floor':<14s} {'3 m time':>9s} {'forward':>8s} {'lateral':>8s} "
          f"{'legs cm':>8s} {'body cm':>8s}")
    for name, result in results.items():
        t3m = "DNF" if result.time_to_3m is None else f"{result.time_to_3m:.1f} s"
        legs = "-" if result.min_leg_gap is None else f"{result.min_leg_gap * 100:.1f}"
        flags = (" FAILED" if result.failed else "") + (
            " LEGS" if result.legs_too_close > 0 or (
                result.min_leg_gap is not None and rule is not None and result.min_leg_gap < rule)
            else "") + (" LOW" if result.body_too_low > 0 else "")
        print(f"  {name:<14s} {t3m:>9s} {result.forward:>+8.2f} {result.lateral:>+8.2f} "
              f"{legs:>8s} {result.min_clearance * 100:>8.1f}{flags}")
    summary = {
        "duration": RACE_SECONDS,
        "iteration": record["iteration"],
        "fitness": record["fitness"],
        "results": {name: result.to_dict() for name, result in results.items()},
    }
    _write_atomic(run_dir / "race.json", json.dumps(summary, indent=2).encode())
    print(f"Saved {run_dir / 'race.json'}")
    return 0


# --- command line ------------------------------------------------------------ #

_NEW_RUN_OPTIONS = ("name", "variant", "frequency", "episodes", "seed", "eval_every", "out",
                    "action_repeat", "critic", "critic_hidden", "gamma", "gae_lambda",
                    "minibatch_steps", "separate_grad_clip", "target_kl")
# Learning settings with a command-line option of their own (None = not given).
_LEARNING_OPTIONS = ("action_repeat", "critic", "critic_hidden", "gamma", "gae_lambda",
                     "minibatch_steps", "separate_grad_clip", "target_kl")
_OFF = "off"


def _target_kl_arg(text: str) -> float | str:
    if text.strip().lower() in (_OFF, "none"):
        return _OFF
    try:
        return float(text)
    except ValueError:
        msg = f"expected a number or 'off', got {text!r}"
        raise argparse.ArgumentTypeError(msg) from None


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PPO for the per-leg network: a reinforcement-learning comparison "
                    "baseline (the project's own learning is CMA-ES, hexapod.evolve).",
    )
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="continue a stopped run with its own settings (only --workers "
                             "and --iterations/--forever apply)")
    origin.add_argument("--race", type=Path, metavar="RUN_DIR",
                        help=f"race a run's champion for {RACE_SECONDS:g} s on "
                             f"{', '.join(RACE_FLOORS)} and save race.json")
    parser.add_argument("--name", help="run name (default: ppo-<variant>-s<seed>)")
    parser.add_argument("--out", type=Path, help=f"folder for runs (default: {DEFAULT_OUT})")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    parser.add_argument("--variant", choices=tuple(VARIANTS),
                        help="what each leg reads: tripod (= neural-legs, default), alternate, "
                             "sync, noclock or contact (= neural-legs-contact)")
    parser.add_argument("--frequency", type=float, metavar="HZ",
                        help=f"clock of the tripod/alternate/sync variants (default "
                             f"{DEFAULT_FREQUENCY:g} Hz)")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--iterations", type=int,
                        help=f"total iterations (default {DEFAULT_ITERATIONS}, the rollout "
                             "budget of a 300-generation CMA-ES run; with --resume: the run's own)")
    length.add_argument("--forever", action="store_true", help="train until stopped with Ctrl-C")
    parser.add_argument("--episodes", type=int, help="15 s episodes per iteration (default 24)")
    parser.add_argument("--eval-every", type=int,
                        help="evaluate the policy mean every N iterations (default 5)")
    parser.add_argument("--workers", type=int,
                        help="rollout processes (default: CPU cores - 2, at most --episodes)")
    parser.add_argument("--seed", type=int, help="random seed (default 42)")
    tuning = parser.add_argument_group(
        "learning settings (new runs; the defaults are the original baseline's, --tuned "
        "switches to the tuned ones and any option below overrides either)")
    tuning.add_argument("--tuned", action="store_true",
                        help="the tuned settings (module docstring): "
                             + ", ".join(f"{k.replace('_', '-')} {v}" for k, v in TUNED.items()))
    tuning.add_argument("--action-repeat", type=int, metavar="K",
                        help="the policy decides every K control steps (50/K Hz) and holds its "
                             f"command in between (default 1, tuned {TUNED['action_repeat']})")
    tuning.add_argument("--critic", choices=CRITICS,
                        help="plain: the actor's inputs and the time; privileged: also the "
                             "simulator state (joint angles and speeds, body velocity and height, "
                             f"floor, penalties paid, rule margins) (default plain, tuned "
                             f"{TUNED['critic']})")
    tuning.add_argument("--critic-hidden", type=int, metavar="N",
                        help=f"critic units per layer (default 128, tuned {TUNED['critic_hidden']})")
    tuning.add_argument("--gamma", type=float,
                        help=f"discount per decision (default 0.99, tuned {TUNED['gamma']})")
    tuning.add_argument("--gae-lambda", type=float, metavar="LAMBDA",
                        help=f"GAE lambda (default 0.95, tuned {TUNED['gae_lambda']})")
    tuning.add_argument("--minibatch-steps", type=int, metavar="N",
                        help="decisions per minibatch, about (default 4096, tuned "
                             f"{TUNED['minibatch_steps']})")
    tuning.add_argument("--separate-grad-clip", action=argparse.BooleanOptionalAction,
                        help="clip the actor's and the critic's gradient norms separately "
                             "(default off, tuned on)")
    tuning.add_argument("--target-kl", type=_target_kl_arg, metavar="KL",
                        help="stop the update's epochs once an epoch's mean approximate KL "
                             f"exceeds KL, or 'off' (default off, tuned {TUNED['target_kl']})")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> PpoConfig:
    """A new run's settings from the command line: the defaults (the
    original baseline) or with ``--tuned`` the ``TUNED`` ones, then every
    learning option given on top. ``workers`` is left at 1.

    Raises
    ------
    ValueError
        If a setting is invalid.
    """
    variant = args.variant or "tripod"
    frequency = args.frequency
    if frequency is None and MODULAR_CONTROLLERS[VARIANTS[variant]].clock is not None:
        frequency = DEFAULT_FREQUENCY
    learning = dict(TUNED) if args.tuned else {}
    for name in _LEARNING_OPTIONS:
        value = getattr(args, name)
        if value is not None:
            learning[name] = None if value == _OFF else value
    return PpoConfig(
        variant=variant,
        frequency=frequency,
        iterations=None if args.forever else (
            DEFAULT_ITERATIONS if args.iterations is None else args.iterations),
        episodes=24 if args.episodes is None else args.episodes,
        seed=42 if args.seed is None else args.seed,
        eval_every=5 if args.eval_every is None else args.eval_every,
        **learning,
    )


def _iterations_arg(args: argparse.Namespace) -> int | None | str:
    if args.forever:
        return None
    return KEEP if args.iterations is None else args.iterations


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0911, PLR0912
    args = _parse_args(argv)
    if args.race is not None or args.resume is not None:
        given = [f"--{name.replace('_', '-')}" for name in _NEW_RUN_OPTIONS
                 if getattr(args, name) is not None] + (["--tuned"] if args.tuned else [])
        if args.race is not None and (given or args.workers is not None or args.forever
                                      or args.iterations is not None):
            print("error: --race takes only the run directory", file=sys.stderr)
            return 2
        if args.resume is not None and (given or args.overwrite):
            print("error: --resume continues a run with its own settings; "
                  f"{' '.join(given) or '--overwrite'} does not apply (only --workers and "
                  "--iterations/--forever)", file=sys.stderr)
            return 2
    if args.race is not None:
        return _race_main(args.race)
    if args.resume is not None:
        try:
            with graceful_stops():
                record = resume(args.resume, iterations=_iterations_arg(args), workers=args.workers)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\nStopped before resuming; nothing changed.", file=sys.stderr)
            return 130
        _print_champion(record, args.resume)
        return 130 if record["interrupted"] else 0

    try:
        if args.workers is not None and args.workers < 1:
            msg = f"workers must be >= 1, got {args.workers}"
            raise ValueError(msg)
        config = config_from_args(args)
        variant = config.variant
        # More workers than episodes per iteration would only sit idle.
        wanted = _default_workers() if args.workers is None else args.workers
        config = replace(config, workers=min(wanted, config.episodes))
        spec = ppo_spec(variant)
        preflight(spec, config)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped before the run started; nothing was saved.", file=sys.stderr)
        return 130

    default_name = f"ppo-{variant}{'-tuned' if args.tuned else ''}-s{config.seed}"
    run_dir = (args.out or DEFAULT_OUT) / (args.name or default_name)
    if (run_dir / "config.json").exists() and not args.overwrite:
        print(f"error: {run_dir} already holds a run; pass --overwrite or a new --name",
              file=sys.stderr)
        return 2
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"error: cannot create {run_dir}: {error}", file=sys.stderr)
        return 2

    weights = sum(p.numel() for p in new_policy(config).actor.parameters())
    length = "until Ctrl-C" if config.iterations is None else f"x {config.iterations} iterations"
    clock = "" if config.frequency is None else f", clock {config.frequency:g} Hz"
    decides = spec.sim.control_hz / config.action_repeat
    print(
        f"PPO (comparison baseline) | {config.variant} inputs ({len(config.input_names)} per "
        f"leg{clock}), policy {weights} weights, decides at {decides:g} Hz | {config.critic} "
        f"critic {config.critic_hidden}x{config.critic_hidden}, gamma {config.gamma:g} per "
        f"decision | {config.episodes} episodes of {spec.duration:g} s {length} | "
        f"{config.workers} worker(s) -> {run_dir}",
        flush=True,
    )
    try:
        with graceful_stops():
            record = train(spec, config, run_dir)
    except KeyboardInterrupt:
        print("\nStopped before the first iteration finished; nothing was saved.",
              file=sys.stderr)
        return 130
    _print_champion(record, run_dir)
    return 130 if record["interrupted"] else 0


def _print_champion(record: dict, run_dir: Path) -> None:
    print(f"\nChampion (iteration {record['iteration']}): fitness {record['fitness']:+.3f}")
    for terrain, result in record["terrains"].items():
        print(
            f"  {terrain:>14s}: forward {result['forward']:+.3f} m, lateral "
            f"{result['lateral']:+.3f} m, yaw {np.degrees(result['yaw']):+.1f} deg, body >= "
            f"{result['min_clearance'] * 100:.1f} cm"
            + ("" if result.get("min_leg_gap") is None
               else f", legs >= {result['min_leg_gap'] * 100:.1f} cm")
            + (" FAILED" if result["diverged"] or result["off_terrain"] or not result["upright"]
               else ""),
        )
    print(f"Saved to {run_dir / 'best.json'} (weights: {run_dir / POLICY_FILE})")
    if record["interrupted"] and not record["finished"]:
        print(f"Continue with: python -m hexapod.ppo --resume {run_dir}")


if __name__ == "__main__":
    # Re-enter through the real module name, so worker processes and pickles
    # see hexapod.ppo classes rather than __main__ ones.
    from hexapod.ppo import main as _main

    raise SystemExit(_main())
