"""PPO, the reinforcement-learning comparison baseline (hexapod.ppo)."""

import csv
import dataclasses
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hexapod import ppo, report
from hexapod.controller import MODULAR_CONTROLLERS, STANDING_KNEE, ModularNeuralEncoding
from hexapod.evolve import EvalSpec
from hexapod.morphology import NUM_JOINTS, NUM_LEGS
from hexapod.morphology import joint_names
from hexapod.ppo import (
    BODY,
    FLOORS,
    PRIVILEGED_INPUTS,
    RACE_FLOORS,
    TUNED,
    VARIANTS,
    Episode,
    FitnessReward,
    PpoConfig,
    PpoController,
    RunningStd,
    gae,
    new_policy,
    ppo_spec,
    privileged_inputs,
    run_episode,
)
from hexapod.simulation import FAILURE_FITNESS, MIN_EVAL_SECONDS, ROBOT_PREFIX, HexapodSim
from hexapod.terrain import TERRAINS

STANDING = np.tile([0.0, STANDING_KNEE], NUM_LEGS)


def _config(variant: str) -> PpoConfig:
    frequency = ppo.DEFAULT_FREQUENCY if MODULAR_CONTROLLERS[VARIANTS[variant]].clock else None
    return PpoConfig(variant=variant, frequency=frequency)


def _sim(variant: str, floor: str) -> HexapodSim:
    spec = ppo_spec(variant)
    return HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)


def _random_policy(config: PpoConfig, seed: int, scale: float = 0.5) -> ppo.PpoPolicy:
    """A policy whose actor is far from standing still."""
    policy = new_policy(config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for weights in policy.actor.parameters():
            weights.add_(scale * torch.randn(weights.shape, generator=generator))
    return policy


# --- policy and controller --------------------------------------------------- #


def test_the_policy_starts_standing() -> None:
    config = _config("tripod")
    sim = _sim("tripod", "flat")
    controller = PpoController(new_policy(config), "tripod", config.frequency,
                               control_dt=sim.control_dt)
    commands = []
    sim.rollout(controller, MIN_EVAL_SECONDS,
                on_step=lambda s: commands.append(controller._command.copy()))
    # The actor's last layer starts at zero weights: standing whatever the sensors say.
    np.testing.assert_allclose(commands[0], STANDING, atol=1e-6)
    np.testing.assert_allclose(np.array(commands), np.tile(STANDING, (len(commands), 1)), atol=1e-6)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_each_leg_reads_the_cma_es_networks_inputs(variant: str) -> None:
    config = _config(variant)
    names = ModularNeuralEncoding(**MODULAR_CONTROLLERS[VARIANTS[variant]]._asdict()).input_names
    assert config.input_names == names
    policy = new_policy(config)
    controller = PpoController(policy, variant, config.frequency)
    assert controller.leg_inputs(0.0).shape == (NUM_LEGS, len(names))
    assert policy.critic[0].in_features == NUM_LEGS * len(names) + 1


def test_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="no clock"):
        PpoConfig(variant="contact", frequency=0.8)
    with pytest.raises(ValueError, match="reads a clock"):
        PpoConfig(variant="tripod", frequency=None)
    with pytest.raises(ValueError, match="episodes"):
        PpoConfig(episodes=0)
    with pytest.raises(ValueError, match="variant"):
        PpoConfig(variant="neural-legs-leaky")
    for bad in (0, 51, 1.5, True):
        with pytest.raises(ValueError, match="action_repeat"):
            PpoConfig(action_repeat=bad)
    with pytest.raises(ValueError, match="critic"):
        PpoConfig(critic="omniscient")
    with pytest.raises(ValueError, match="separate_grad_clip"):
        PpoConfig(separate_grad_clip=1)
    for bad in (0.0, -0.01, True, float("nan")):
        with pytest.raises(ValueError, match="target_kl"):
            PpoConfig(target_kl=bad)
    # Settings a run saved before a field existed load with today's default.
    assert PpoConfig.from_dict({"variant": "contact", "frequency": None}).episodes == 24
    # The tuned settings are valid, and every one of them is a PpoConfig field.
    tuned = PpoConfig(**TUNED)
    assert tuned.critic_inputs == NUM_LEGS * len(tuned.input_names) + 1 + PRIVILEGED_INPUTS


# --- reward ------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("variant", "floor", "random", "stochastic"),
    [
        ("tripod", "carpet", False, False),  # the standing start
        ("tripod", "linoleum", True, True),  # random network + noise: both penalties
        ("contact", "rugged_carpet", True, True),  # foot switches, bumpy floor
    ],
)
def test_rewards_sum_to_the_fitness(
    variant: str, floor: str, random: bool, stochastic: bool,
) -> None:
    config = _config(variant)
    policy = _random_policy(config, seed=1) if random else new_policy(config)
    sim = _sim(variant, floor)
    episode = run_episode(sim, policy, config, seed=11, stochastic=stochastic)
    result = episode.result
    assert not (result["diverged"] or result["off_terrain"] or not result["upright"])
    assert episode.steps == round(MIN_EVAL_SECONDS / sim.control_dt)
    assert abs(episode.rewards.sum() - result["fitness"]) < 1e-9
    # The dense terms alone already add up: the last-step correction is rounding.
    assert abs(episode.correction) < 1e-9
    if random and variant == "tripod":
        assert result["legs_too_close"] > 0
        assert result["body_too_low"] > 0

    # What PPO recomputes in its update matches what the controller recorded.
    with torch.no_grad():
        log_probs = policy.log_prob(torch.as_tensor(episode.leg_inputs),
                                    torch.as_tensor(episode.actions))
        values = policy.value(torch.as_tensor(episode.critic_inputs))
    np.testing.assert_allclose(log_probs.numpy(), episode.log_probs, atol=1e-4)
    np.testing.assert_allclose(values.numpy(), episode.values, atol=1e-5)
    np.testing.assert_allclose(episode.critic_inputs[:, -1],
                               np.arange(episode.steps) * sim.control_dt / MIN_EVAL_SECONDS,
                               atol=1e-6)
    assert episode.actions.shape == (episode.steps, NUM_JOINTS)


def test_failed_rollouts_return_the_failure_fitness() -> None:
    config = _config("tripod")
    sim = _sim("tripod", "carpet")

    # Diverges at step 100: that step's command was computed but never simulated.
    controller = PpoController(_random_policy(config, seed=5), "tripod", config.frequency,
                               control_dt=sim.control_dt, stochastic=True, seed=2,
                               reward=FitnessReward(sim))
    network = controller.network
    controller.network = lambda inputs: network(inputs) * (np.nan if controller._steps > 100 else 1)
    result = sim.rollout(controller, MIN_EVAL_SECONDS, on_step=controller.on_step)
    episode = controller.episode(result)
    assert result.diverged
    assert episode.steps == 101
    assert abs(episode.rewards.sum() - FAILURE_FITNESS) < 1e-9


@pytest.mark.parametrize(("torque", "stays_flipped"), [(10.0, True), (20.0, False)])
def test_a_flip_is_charged_on_the_step_it_happens(torque: float, stays_flipped: bool) -> None:
    """The standing robot is pushed over at t = 4 s (a test-only torque about
    the world x axis on the core, 0.5 s long; HexapodSim still does every
    step). RolloutResult judges `upright` on the final state only; the
    reward must charge the flip at once, not on the last step, and still sum
    to the fitness. 20 N m rolls it all the way round, back onto its feet."""
    config = _config("tripod")
    sim = _sim("tripod", "carpet")
    controller = PpoController(new_policy(config), "tripod", config.frequency,
                               control_dt=sim.control_dt, reward=FitnessReward(sim))
    flipped = []

    def push(s: HexapodSim) -> None:
        controller.on_step(s)
        flipped.append(s.data.xmat[s.core_body].reshape(3, 3)[2, 2] <= 0.5)
        s.data.xfrc_applied[s.core_body] = 0.0
        if 200 <= len(flipped) < 225:
            s.data.xfrc_applied[s.core_body, 3] = torque

    result = sim.rollout(controller, MIN_EVAL_SECONDS, on_step=push)
    episode = controller.episode(result)
    flipped = np.array(flipped)
    assert not result.diverged
    assert flipped.any(), "the push no longer flips the robot: pick a larger torque"
    assert result.upright == (not stays_flipped) == (not flipped[-1])
    first = int(np.argmax(flipped))
    assert first < 300  # more than 9 s before the end

    assert abs(episode.rewards.sum() - result.fitness) < 1e-9
    # Nothing left for the last step: the reward's upright test is the rollout's.
    assert abs(episode.correction) < 1e-9
    so_far = np.cumsum(episode.rewards)
    # Until it goes over, the running score is the dense one (the push has
    # cost some: pitch, low body), not yet FAILURE_FITNESS.
    assert abs(so_far[199]) < 0.1  # standing still before the push
    assert so_far[:first].min() > FAILURE_FITNESS + 0.1
    # On its back, the episode has scored FAILURE_FITNESS from the step it
    # went over, and the steps there earn nothing.
    np.testing.assert_allclose(so_far[flipped], FAILURE_FITNESS, atol=1e-9)
    assert episode.rewards[first] == pytest.approx(FAILURE_FITNESS - so_far[first - 1])
    still_on_its_back = np.flatnonzero(flipped[1:] & flipped[:-1]) + 1
    assert len(still_on_its_back) > 20
    np.testing.assert_allclose(episode.rewards[still_on_its_back], 0.0, atol=1e-12)
    if stays_flipped:
        assert result.fitness == FAILURE_FITNESS
    else:
        # Back on its feet (after rolling 3 m backwards): the step that rights
        # it returns the running score to the dense one, which ends as the fitness.
        assert flipped.sum() < 100
        back = int(np.flatnonzero(flipped)[-1]) + 1
        assert abs(so_far[back] - FAILURE_FITNESS) > 0.5
        assert result.fitness < -3  # the dense score, not FAILURE_FITNESS


def test_the_reward_needs_the_start_state() -> None:
    sim = _sim("tripod", "flat")
    with pytest.raises(RuntimeError, match="start"):
        FitnessReward(sim)(sim)


# --- learning ---------------------------------------------------------------- #


def test_gae_matches_a_hand_computed_example() -> None:
    rewards, values = np.array([1.0, 0.0, 2.0]), np.array([0.5, 0.4, 0.3])
    gamma, lam = 0.9, 0.8
    # The last step is terminal: delta_2 = 2 - 0.3; A_t = delta_t + gamma lam A_{t+1}
    delta = [1 + 0.9 * 0.4 - 0.5, 0 + 0.9 * 0.3 - 0.4, 2 - 0.3]  # 0.86, -0.13, 1.7
    a2 = delta[2]
    a1 = delta[1] + 0.72 * a2  # 1.094
    a0 = delta[0] + 0.72 * a1  # 1.64768
    advantages, returns = gae(rewards, values, gamma, lam)
    np.testing.assert_allclose(advantages, [a0, a1, a2])
    np.testing.assert_allclose(advantages, [1.64768, 1.094, 1.7])
    np.testing.assert_allclose(returns, advantages + values)
    # lambda = 1: value targets are the discounted returns; lambda = 0: one-step TD.
    _, monte_carlo = gae(rewards, values, gamma, 1.0)
    np.testing.assert_allclose(monte_carlo, [1 + 0.81 * 2, 0.9 * 2, 2.0])
    td, _ = gae(rewards, values, gamma, 0.0)
    np.testing.assert_allclose(td, delta)


def test_running_std_matches_the_whole_sample() -> None:
    rng = np.random.default_rng(0)
    batches = [rng.normal(2.0, 3.0, size) for size in (5, 100, 37)]
    stats = RunningStd(count=0.0)
    for batch in batches:
        stats.update(batch)
    every = np.concatenate(batches)
    assert stats.mean == pytest.approx(every.mean())
    assert stats.var == pytest.approx(every.var())


def test_the_update_makes_better_actions_more_likely() -> None:
    """Knees sampled above the mean get a positive advantage: one update must
    move the knee mean up (the sign of the policy gradient) and stay within
    the trust region."""
    config = dataclasses.replace(PpoConfig(), epochs=4, minibatch_steps=256)
    policy = new_policy(config)
    generator = torch.Generator().manual_seed(0)
    n = 512
    legs = torch.rand((n, NUM_LEGS, policy.inputs), generator=generator) * 2 - 1
    with torch.no_grad():
        mean = policy.actor(legs).flatten(-2)
        noise = torch.randn(mean.shape, generator=generator)
        actions = mean + torch.exp(policy.joint_log_std()) * noise
        log_probs = policy.log_prob(legs, actions)
    knee_above = (actions - mean)[:, 1::2].mean(-1)  # joints alternate hip, knee
    batch = {
        "leg_inputs": legs,
        "critic_inputs": torch.zeros(n, policy.critic[0].in_features),
        "actions": actions,
        "log_probs": log_probs,
        "values": torch.zeros(n),
        "advantages": torch.sign(knee_above),
        "returns": torch.zeros(n),
    }
    stats = ppo.ppo_update(policy, ppo.make_optimizer(policy, config), batch, config,
                           np.random.default_rng(0))
    with torch.no_grad():
        after = policy.actor(legs)
    # Adam moves each weight by about lr per step: 8 steps of 3e-4 here.
    assert after[..., 1].mean() > mean.view(n, NUM_LEGS, 2)[..., 1].mean() + 0.001
    assert 0 < stats["approx_kl"] < 0.1
    assert 0 <= stats["clip_fraction"] <= 1


# --- runs -------------------------------------------------------------------- #


def _history(run: Path) -> list[dict]:
    with (run / "history.csv").open() as handle:
        return list(csv.DictReader(handle))


def test_a_run_writes_its_files_resumes_exactly_and_races(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    common = ["--out", str(tmp_path), "--episodes", "2", "--seed", "7"]
    assert ppo.main([*common, "--name", "a", "--iterations", "2", "--workers", "1"]) == 0
    run = tmp_path / "a"
    for name in ("config.json", "history.csv", "best.json", ppo.POLICY_FILE, ppo.CHECKPOINT,
                 "fitness.png"):
        assert (run / name).exists(), name

    # The evaluation protocol of the CMA-ES comparison runs.
    saved = json.loads((run / "config.json").read_text())
    spec = EvalSpec.from_dict(saved["spec"])
    assert saved["method"] == "ppo"
    assert spec.morphology == BODY
    assert (BODY.upper_leg_bricks, BODY.knee_rotation_deg, BODY.spine_spacer_bricks) == (1, 45, 1)
    assert [t.name for t in spec.terrains] == list(FLOORS)
    assert (spec.sim.min_leg_gap, spec.sim.leg_gap_from_start) == (0.01, False)
    assert spec.duration == MIN_EVAL_SECONDS

    rows = _history(run)
    assert [row["iteration"] for row in rows] == ["0", "1"]
    assert rows[0]["eval_fitness"] == ""  # every 5 iterations ...
    assert rows[1]["eval_fitness"] != ""  # ... and the last one
    assert (rows[1]["rollouts"], rows[1]["env_steps"]) == ("4", str(4 * 750))
    record = json.loads((run / "best.json").read_text())
    assert record["finished"] and not record["interrupted"] and not record["in_progress"]
    assert set(record["terrains"]) == set(FLOORS)
    assert record["fitness"] == pytest.approx(
        np.mean([r["fitness"] for r in record["terrains"].values()]))

    # The saved weights are the champion's: they score exactly as recorded.
    _, config, policy, _ = ppo.load_champion_policy(run)
    sim = HexapodSim(spec.morphology, TERRAINS["carpet"], spec.sim)
    again = sim.rollout(PpoController(policy, config.variant, config.frequency), spec.duration)
    assert again.to_dict() == record["terrains"]["carpet"]

    # Resumed with one worker == straight through with two, bit for bit.
    assert ppo.main(["--resume", str(run), "--iterations", "3"]) == 0
    assert ppo.main([*common, "--name", "b", "--iterations", "3", "--workers", "2"]) == 0
    resumed = torch.load(run / ppo.CHECKPOINT, weights_only=True)
    straight = torch.load(tmp_path / "b" / ppo.CHECKPOINT, weights_only=True)
    assert resumed["iteration"] == straight["iteration"] == 3
    for name, weights in straight["policy"].items():
        assert torch.equal(resumed["policy"][name], weights), name
    timing = ("seconds", "eval_fitness", "champion")  # b evaluated less often
    for row_a, row_b in zip(_history(run), _history(tmp_path / "b"), strict=True):
        assert {k: v for k, v in row_a.items() if k not in timing} == {
            k: v for k, v in row_b.items() if k not in timing}
    capsys.readouterr()

    assert ppo.main(["--race", str(run)]) == 0
    assert "rugged_carpet" in capsys.readouterr().out
    raced = json.loads((run / "race.json").read_text())
    assert list(raced["results"]) == list(RACE_FLOORS)
    for result in raced["results"].values():
        assert result["duration"] == pytest.approx(ppo.RACE_SECONDS)
        assert "time_to_3m" in result
        assert result["min_leg_gap"] is not None


def test_a_stop_keeps_the_last_complete_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = ppo.ppo_update
    calls = []

    def stop_in_the_second_update(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return update(*args, **kwargs)

    monkeypatch.setattr(ppo, "ppo_update", stop_in_the_second_update)
    config = dataclasses.replace(PpoConfig(), iterations=None, episodes=2, workers=1)
    record = ppo.train(ppo_spec("tripod"), config, tmp_path / "run")
    assert record["interrupted"] and not record["finished"]
    assert record["iterations_completed"] == 1
    rows = _history(tmp_path / "run")
    assert len(rows) == 1
    assert rows[0]["eval_fitness"] != ""  # the kept policy gets evaluated on the way out
    assert record["iteration"] == 0
    assert torch.load(tmp_path / "run" / ppo.CHECKPOINT, weights_only=True)["iteration"] == 1

    # Stopped before the first iteration finished: nothing is left behind.
    calls.clear()
    calls.append(1)
    with pytest.raises(KeyboardInterrupt):
        ppo.train(ppo_spec("tripod"), config, tmp_path / "early")
    assert not (tmp_path / "early" / "config.json").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--variant", "contact", "--frequency", "1.0"],
        ["--frequency", "5"],
        ["--episodes", "0"],
        ["--workers", "0"],
        ["--eval-every", "0"],
    ],
)
def test_bad_settings_fail_before_anything_is_written(
    tmp_path: Path, args: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    assert ppo.main(["--out", str(tmp_path / "runs"), "--name", "x", *args]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert not (tmp_path / "runs").exists()


def test_resume_and_race_take_only_what_applies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert ppo.main(["--resume", str(tmp_path), "--variant", "contact"]) == 2
    assert ppo.main(["--race", str(tmp_path), "--workers", "2"]) == 2
    assert ppo.main(["--resume", str(tmp_path / "missing")]) == 2
    assert ppo.main(["--race", str(tmp_path / "missing")]) == 2
    assert "not found" in capsys.readouterr().err


def test_runs_stay_out_of_the_cma_es_report(capsys: pytest.CaptureFixture[str]) -> None:
    """hexapod.report reads every runs/*/best.json as a CMA-ES champion; PPO
    runs live one folder deeper (the tests run in a temporary directory)."""
    run = ppo.DEFAULT_OUT / "some-ppo-run"
    run.mkdir(parents=True)
    (run / "best.json").write_text(json.dumps({"fitness": 0.0, "method": "ppo"}))
    assert report.main([]) == 2
    assert "no finished runs found" in capsys.readouterr().err


# --- the original baseline is unchanged -------------------------------------- #

# Numbers produced by hexapod/ppo.py as it was before the tuned options were
# added (15 Oct 2026; torch 2.14.0, MuJoCo 3.14.0, numpy 2.5.3), for the
# episode and the two-iteration run of the test below. The defaults must
# still give exactly these: old runs resume on that guarantee. Upgrading
# torch or MuJoCo may change them legitimately (re-pin from the old code).
ORIGINAL_EPISODE = {  # tripod, linoleum, _random_policy(seed=1), noise seed 11
    "fitness": -7.456783241619564,
    "log_probs": -3790.3783363103867,
    "values": -45.64136943221092,
    "actions": -6004.689640842378,
}
ORIGINAL_WEIGHT_SUMS = {  # tripod, 2 iterations x 2 episodes, seed 7
    "actor.0.weight": -6.32684462891666,
    "actor.4.weight": 0.053338841138611315,
    "actor.4.bias": -0.6568882025312632,
    "critic.0.weight": 6.026322022116801,
    "critic.2.weight": 12.683444495487493,
    "critic.4.bias": -0.0015424195444211364,
    "log_std": -1.9921137690544128,
}
ORIGINAL_HISTORY = [
    {"train_return": -0.07538945889520443, "eval_fitness": -0.04129019420064782,
     "approx_kl": 0.011843845050316304, "value_loss": 0.25279687643051146,
     "policy_loss": -0.018228879269957688, "explained_variance": -0.44389569759368896,
     "reward_scale": 0.007586107812937625},
    {"train_return": -0.05558512300206456, "eval_fitness": -0.029453889782017198,
     "approx_kl": 0.00291268432729994, "value_loss": 0.211827152967453,
     "policy_loss": -0.008269897559401506, "explained_variance": -0.0021696090698242188,
     "reward_scale": 0.007198965130177955},
]
ORIGINAL_REWARD_STD = {"count": 3000.0001, "mean": -0.008170369675518095,
                       "var": 5.1815098945518104e-05}
NEW_FIELDS = ("action_repeat", "critic", "separate_grad_clip", "target_kl")
# HISTORY_COLUMNS of the original ppo.py: it writes the checkpoint's history
# rows with a csv.DictWriter over exactly these, which raises on any other key.
ORIGINAL_COLUMNS = (
    "iteration", "env_steps", "rollouts", "train_return", "train_best", "eval_fitness",
    "champion", "log_std", "log_std_hip", "log_std_knee", "approx_kl", "clip_fraction",
    "policy_loss", "value_loss", "explained_variance", "reward_scale", "seconds",
)


def test_the_defaults_reproduce_the_original_ppo(tmp_path: Path) -> None:
    config = _config("tripod")
    assert (config.action_repeat, config.critic, config.separate_grad_clip,
            config.target_kl, config.critic_hidden) == (1, "plain", False, None, 128)
    episode = run_episode(_sim("tripod", "linoleum"), _random_policy(config, seed=1), config,
                          seed=11)
    assert episode.steps == episode.control_steps == 750
    assert episode.result["fitness"] == ORIGINAL_EPISODE["fitness"]
    assert float(episode.log_probs.sum()) == ORIGINAL_EPISODE["log_probs"]
    assert float(episode.values.sum()) == ORIGINAL_EPISODE["values"]
    assert float(episode.actions.astype(np.float64).sum()) == ORIGINAL_EPISODE["actions"]

    config = dataclasses.replace(config, iterations=2, episodes=2, workers=1, seed=7,
                                 eval_every=1)
    ppo.train(ppo_spec("tripod"), config, tmp_path / "run")
    saved = torch.load(tmp_path / "run" / ppo.CHECKPOINT, weights_only=True)
    for name, total in ORIGINAL_WEIGHT_SUMS.items():
        assert float(saved["policy"][name].double().sum()) == total, name
    for row, original in zip(saved["history"], ORIGINAL_HISTORY, strict=True):
        assert {key: row[key] for key in original} == original
        assert tuple(row) == ORIGINAL_COLUMNS
        assert saved["diagnostics"][row["iteration"]]["epochs"] == config.epochs
    assert saved["reward_std"] == ORIGINAL_REWARD_STD


def test_an_old_config_resumes_with_the_original_behaviour(tmp_path: Path) -> None:
    """A run saved before the new settings existed (no such keys in its
    config.json, no critic size or action repeat in its policy file) loads
    with the original behaviour and resumes exactly."""
    config = dataclasses.replace(_config("contact"), iterations=2, episodes=2, workers=1, seed=5)
    ppo.train(ppo_spec("contact"), config, tmp_path / "old")
    run = tmp_path / "old"
    saved = json.loads((run / "config.json").read_text())
    for name in NEW_FIELDS:
        del saved["ppo"][name]
    (run / "config.json").write_text(json.dumps(saved, indent=2))
    weights = torch.load(run / ppo.POLICY_FILE, weights_only=True)
    del weights["critic_inputs"], weights["action_repeat"]
    torch.save(weights, run / ppo.POLICY_FILE)

    _, loaded = ppo.load_run(run)
    assert loaded == config
    _, _, policy, record = ppo.load_champion_policy(run)
    assert policy.critic_inputs == NUM_LEGS * len(config.input_names) + 1
    assert ppo.race_policy(*ppo.load_run(run), policy, ("carpet",), MIN_EVAL_SECONDS)[
        "carpet"].fitness == record["terrains"]["carpet"]["fitness"]

    assert ppo.main(["--resume", str(run), "--iterations", "3"]) == 0
    ppo.train(ppo_spec("contact"), dataclasses.replace(config, iterations=3), tmp_path / "new")
    resumed = torch.load(run / ppo.CHECKPOINT, weights_only=True)
    straight = torch.load(tmp_path / "new" / ppo.CHECKPOINT, weights_only=True)
    for name, value in straight["policy"].items():
        assert torch.equal(resumed["policy"][name], value), name
    # The resumed config.json now spells the original behaviour out.
    saved = json.loads((run / "config.json").read_text())["ppo"]
    assert {name: saved[name] for name in NEW_FIELDS} == {
        "action_repeat": 1, "critic": "plain", "separate_grad_clip": False, "target_kl": None}


def test_the_original_ppo_py_can_still_resume_a_continued_run(tmp_path: Path) -> None:
    """The checkpoint's history rows keep the original columns, so the
    ppo.py from before the tuned settings (which writes them with a
    csv.DictWriter over exactly those) can still resume the run; the newer
    columns live in a checkpoint key it ignores, by iteration."""
    assert ppo.ROW_COLUMNS == ORIGINAL_COLUMNS
    assert ppo.HISTORY_COLUMNS == (*ORIGINAL_COLUMNS, *ppo.DIAGNOSTIC_COLUMNS)
    config = dataclasses.replace(_config("tripod"), iterations=2, episodes=2, workers=1, seed=3)
    run = tmp_path / "run"
    ppo.train(ppo_spec("tripod"), config, run)

    def checkpoint() -> dict:
        return torch.load(run / ppo.CHECKPOINT, weights_only=True)

    def diagnostics_in_csv() -> list[bool]:
        return [all(row[k] != "" for k in ppo.DIAGNOSTIC_COLUMNS) for row in _history(run)]

    saved = checkpoint()
    assert all(tuple(row) == ORIGINAL_COLUMNS for row in saved["history"])
    original_writer = csv.DictWriter(io.StringIO(), fieldnames=ORIGINAL_COLUMNS)
    original_writer.writerows(saved["history"])  # what the original ppo.py does on resume
    assert sorted(saved["diagnostics"]) == [0, 1]
    assert diagnostics_in_csv() == [True, True]

    # A checkpoint of the first tuned version (diagnostics inside the rows):
    # resuming moves them out again and keeps them.
    for row in saved["history"]:
        row.update(saved["diagnostics"][row["iteration"]])
    del saved["diagnostics"]
    torch.save(saved, run / ppo.CHECKPOINT)
    assert ppo.main(["--resume", str(run), "--iterations", "3"]) == 0
    saved = checkpoint()
    assert all(tuple(row) == ORIGINAL_COLUMNS for row in saved["history"])
    assert sorted(saved["diagnostics"]) == [0, 1, 2]
    assert diagnostics_in_csv() == [True, True, True]

    # After a session of the original ppo.py (whose checkpoint has no
    # diagnostics key): the rows it added, and the earlier ones, get empty
    # diagnostics, the new ones get theirs, and nothing shifts.
    del saved["diagnostics"]
    torch.save(saved, run / ppo.CHECKPOINT)
    assert ppo.main(["--resume", str(run), "--iterations", "4"]) == 0
    assert sorted(checkpoint()["diagnostics"]) == [3]
    assert diagnostics_in_csv() == [False, False, False, True]
    assert [row["iteration"] for row in _history(run)] == ["0", "1", "2", "3"]


# --- tuned settings: decision rate, privileged critic, update --------------- #


@pytest.mark.parametrize(("variant", "floor"), [("tripod", "linoleum"), ("contact", "carpet")])
def test_action_repeat_holds_each_decision_and_sums_its_rewards(variant: str, floor: str) -> None:
    repeat = 5
    config = dataclasses.replace(_config(variant), action_repeat=repeat)
    policy = _random_policy(config, seed=3, scale=0.3)
    sim = _sim(variant, floor)
    controller = PpoController(policy, variant, config.frequency, control_dt=sim.control_dt,
                               stochastic=True, seed=4, reward=FitnessReward(sim),
                               action_repeat=repeat)
    commands = []

    def step(s: HexapodSim) -> None:
        controller.on_step(s)
        commands.append(controller._command.copy())

    result = sim.rollout(controller, MIN_EVAL_SECONDS, on_step=step)
    episode = controller.episode(result, floor)
    assert not (result.diverged or result.off_terrain)
    steps = round(MIN_EVAL_SECONDS / sim.control_dt)
    assert (episode.control_steps, episode.steps) == (steps, steps // repeat)

    # Each decision's command is held for its control steps, and every
    # decision samples a new one: the squashed action it recorded.
    commands = np.array(commands).reshape(steps // repeat, repeat, NUM_JOINTS)
    np.testing.assert_array_equal(commands, np.repeat(commands[:, :1], repeat, axis=1))
    assert np.all(np.any(commands[1:, 0] != commands[:-1, 0], axis=1))
    np.testing.assert_allclose(commands[:, 0], (np.pi / 2) * np.tanh(episode.actions), atol=1e-5)

    # One transition per decision: the rewards of its control steps summed,
    # so the episode's return is still the fitness.
    per_step = np.array(controller._rewards).reshape(-1, repeat).sum(axis=1)
    np.testing.assert_allclose(episode.rewards, per_step, atol=1e-9)
    assert abs(episode.rewards.sum() - result.fitness) < 1e-9
    assert abs(episode.correction) < 1e-9

    # The critic reads the time of the decision; what PPO recomputes matches.
    np.testing.assert_allclose(
        episode.critic_inputs[:, -1],
        np.arange(steps // repeat) * repeat * sim.control_dt / MIN_EVAL_SECONDS, atol=1e-6)
    with torch.no_grad():
        log_probs = policy.log_prob(torch.as_tensor(episode.leg_inputs),
                                    torch.as_tensor(episode.actions))
        values = policy.value(torch.as_tensor(episode.critic_inputs))
    np.testing.assert_allclose(log_probs.numpy(), episode.log_probs, atol=1e-4)
    np.testing.assert_allclose(values.numpy(), episode.values, atol=1e-5)

    # run_episode and the evaluation use the run's decision rate.
    again = run_episode(sim, policy, config, seed=4)
    np.testing.assert_array_equal(again.rewards, episode.rewards)
    runner = ppo.EpisodeRunner(ppo_spec(variant), config)
    evaluated = runner.run(("evaluate", ppo.numpy_weights(policy), floor, MIN_EVAL_SECONDS, False))
    held = sim.rollout(PpoController(policy, variant, config.frequency, action_repeat=repeat),
                       MIN_EVAL_SECONDS)
    every_step = sim.rollout(PpoController(policy, variant, config.frequency), MIN_EVAL_SECONDS)
    assert evaluated == held.to_dict() != every_step.to_dict()


def test_a_rollout_that_breaks_off_mid_decision_still_sums_to_the_fitness() -> None:
    class BreaksOff(PpoController):
        """Its command at control step 103 (inside decision 20) is not finite."""

        def __call__(self, t: float) -> np.ndarray:
            command = super().__call__(t)
            return command * np.nan if self._control_steps > 103 else command

    config = dataclasses.replace(_config("tripod"), action_repeat=5)
    sim = _sim("tripod", "carpet")
    controller = BreaksOff(_random_policy(config, seed=5), "tripod", config.frequency,
                           control_dt=sim.control_dt, stochastic=True, seed=2,
                           reward=FitnessReward(sim), action_repeat=5)
    result = sim.rollout(controller, MIN_EVAL_SECONDS, on_step=controller.on_step)
    episode = controller.episode(result)
    assert result.diverged
    assert len(controller._rewards) == 103  # step 103 was never simulated
    assert (episode.control_steps, episode.steps) == (104, 21)
    assert abs(episode.rewards.sum() - FAILURE_FITNESS) < 1e-9
    np.testing.assert_allclose(episode.rewards[:20],
                               np.reshape(controller._rewards[:100], (20, 5)).sum(axis=1))


def test_the_privileged_critic_reads_the_simulator_without_moving_it() -> None:
    config = dataclasses.replace(_config("tripod"), critic="privileged", critic_hidden=32)
    policy = _random_policy(config, seed=1)
    assert policy.critic[0].in_features == config.critic_inputs == (
        NUM_LEGS * len(config.input_names) + 1 + PRIVILEGED_INPUTS)
    sim = _sim("tripod", "linoleum")
    episode = run_episode(sim, policy, config, seed=None, stochastic=False)
    assert episode.critic_inputs.shape == (episode.steps, config.critic_inputs)
    assert abs(episode.rewards.sum() - episode.result["fitness"]) < 1e-9
    # Reading the state changes nothing: the same rollout as the plain
    # deterministic policy, unrecorded.
    plain = sim.rollout(PpoController(policy, "tripod", config.frequency), MIN_EVAL_SECONDS)
    assert episode.result == plain.to_dict()
    with torch.no_grad():
        values = policy.value(torch.as_tensor(episode.critic_inputs))
    np.testing.assert_allclose(values.numpy(), episode.values, atol=1e-5)

    state = episode.critic_inputs[:, -PRIVILEGED_INPUTS:]
    np.testing.assert_allclose(state[0, :24], 0.0, atol=1e-6)  # joints at rest at t = 0
    assert np.abs(state[:, :24]).max() > 0.1  # and moving afterwards
    assert np.abs(state[:, 12:]).max() <= 3.0
    np.testing.assert_array_equal(state[:, 34 - 3:34], np.tile([1.0, 0.0, 0.0], (len(state), 1)))
    paid = state[:, 34:36]  # low body, close legs
    assert set(np.unique(paid)) <= {0.0, 1.0}
    assert np.all(np.diff(paid, axis=0) >= 0)
    np.testing.assert_array_equal(paid[0], [0.0, 0.0])

    # The joint angles follow the commands' sign convention: looked up here
    # by joint name, independently of privileged_inputs' actuator lookup.
    reward = FitnessReward(sim)
    reward.start(sim)
    addresses = [sim.model.joint(f"{ROBOT_PREFIX}{name}_servo").qposadr[0]
                 for name in joint_names()]
    np.testing.assert_allclose(privileged_inputs(sim, reward)[:12],
                               sim.data.qpos[addresses] * sim.servo_signs / (np.pi / 2))


def test_the_controller_checks_its_critic() -> None:
    config = _config("tripod")
    sim = _sim("tripod", "flat")
    plain = new_policy(config)
    with pytest.raises(ValueError, match="critic reads"):
        PpoController(plain, "tripod", config.frequency, reward=FitnessReward(sim),
                      privileged=True)
    privileged = new_policy(dataclasses.replace(config, critic="privileged"))
    with pytest.raises(ValueError, match="critic reads"):
        PpoController(privileged, "tripod", config.frequency, reward=FitnessReward(sim))
    with pytest.raises(ValueError, match="penalty flags"):
        PpoController(privileged, "tripod", config.frequency, record=True, privileged=True)
    with pytest.raises(ValueError, match="action_repeat"):
        PpoController(plain, "tripod", config.frequency, action_repeat=0)
    # Evaluating (nothing recorded) needs no critic of either kind.
    PpoController(privileged, "tripod", config.frequency)


def _toy_batch(policy: ppo.PpoPolicy, returns: float, n: int = 512) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    legs = torch.rand((n, NUM_LEGS, policy.inputs), generator=generator) * 2 - 1
    with torch.no_grad():
        mean = policy.actor(legs).flatten(-2)
        actions = mean + torch.exp(policy.joint_log_std()) * torch.randn(
            mean.shape, generator=generator)
        log_probs = policy.log_prob(legs, actions)
    return {
        "leg_inputs": legs,
        "critic_inputs": torch.rand((n, policy.critic_inputs), generator=generator),
        "actions": actions,
        "log_probs": log_probs,
        "values": torch.zeros(n),
        "advantages": torch.sign((actions - mean)[:, 1::2].mean(-1)),
        "returns": torch.full((n,), returns),
    }


def _actor_after_update(**settings: object) -> list[torch.Tensor]:
    config = dataclasses.replace(PpoConfig(), epochs=3, minibatch_steps=128, **settings)
    policy = new_policy(config)
    ppo.ppo_update(policy, ppo.make_optimizer(policy, config), _toy_batch(policy, 1000.0),
                   config, np.random.default_rng(0))
    return [p.detach().clone() for p in [*policy.actor.parameters(), policy.log_std]]


def test_separate_clipping_keeps_the_value_gradient_out_of_the_policy_step() -> None:
    """A huge value error makes a huge critic gradient. Clipped together
    with it, the policy's gradient is scaled down with it; clipped apart,
    the actor's update is exactly the one it gets without any value loss."""
    alone = _actor_after_update(value_coef=0.0, separate_grad_clip=True)
    apart = _actor_after_update(separate_grad_clip=True)
    together = _actor_after_update()
    assert all(torch.equal(a, b) for a, b in zip(apart, alone, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(together, alone, strict=True))


def test_target_kl_stops_the_epochs() -> None:
    def epochs(target_kl: float | None) -> int:
        config = dataclasses.replace(PpoConfig(), epochs=4, minibatch_steps=128,
                                     target_kl=target_kl)
        policy = new_policy(config)
        stats = ppo.ppo_update(policy, ppo.make_optimizer(policy, config),
                               _toy_batch(policy, 0.0), config, np.random.default_rng(0))
        return stats["epochs"]

    assert epochs(None) == 4
    assert epochs(10.0) == 4  # never reached
    assert epochs(1e-9) == 1  # the first epoch already moves the policy past it


def test_the_monte_carlo_explained_variance() -> None:
    rewards = np.array([1.0, 0.0, 2.0])
    np.testing.assert_allclose(ppo.returns_to_go(rewards, 0.9), [1 + 0.81 * 2, 0.9 * 2, 2.0])
    np.testing.assert_allclose(ppo.returns_to_go(rewards, 0.9),
                               gae(rewards, np.zeros(3), 0.9, 1.0)[1])

    def episode(values: np.ndarray) -> Episode:
        return Episode(leg_inputs=np.zeros(0), critic_inputs=np.zeros(0), actions=np.zeros(0),
                       log_probs=np.zeros(0), values=values, rewards=rewards, result={},
                       terrain="", correction=0.0, control_steps=3)

    exact = ppo.returns_to_go(rewards / 2.0, 0.9)
    assert ppo.explained_variance_mc([episode(exact)], 2.0, 0.9) == pytest.approx(1.0)
    assert ppo.explained_variance_mc([episode(np.zeros(3))], 2.0, 0.9) == pytest.approx(0.0)
    # A critic that only knew the mean return explains nothing either.
    mean = np.full(3, exact.mean())
    assert ppo.explained_variance_mc([episode(mean)], 2.0, 0.9) == pytest.approx(0.0)


# --- tuned settings: command line and runs ----------------------------------- #


def test_tuned_settings_from_the_command_line() -> None:
    def config(*args: str) -> PpoConfig:
        return ppo.config_from_args(ppo._parse_args(list(args)))

    assert config() == _config("tripod")  # the original baseline
    tuned = config("--tuned")
    assert {name: getattr(tuned, name) for name in TUNED} == TUNED
    # Any option overrides the preset, also back to the defaults.
    mixed = config("--tuned", "--variant", "contact", "--critic", "plain", "--target-kl", "off",
                   "--no-separate-grad-clip", "--action-repeat", "2", "--gamma", "0.97")
    assert (mixed.variant, mixed.frequency, mixed.critic, mixed.target_kl,
            mixed.separate_grad_clip, mixed.action_repeat, mixed.gamma) == (
        "contact", None, "plain", None, False, 2, 0.97)
    assert (mixed.minibatch_steps, mixed.critic_hidden) == (900, 256)
    single = config("--critic", "privileged", "--minibatch-steps", "512", "--critic-hidden", "64",
                    "--gae-lambda", "0.9", "--separate-grad-clip", "--target-kl", "0.05")
    assert (single.critic, single.minibatch_steps, single.critic_hidden, single.gae_lambda,
            single.separate_grad_clip, single.target_kl, single.action_repeat) == (
        "privileged", 512, 64, 0.9, True, 0.05, 1)


@pytest.mark.parametrize(
    "args",
    [
        ["--action-repeat", "0"],
        ["--tuned", "--target-kl", "-1"],
        ["--minibatch-steps", "0"],
        ["--gamma", "1.5"],
        ["--critic-hidden", "0"],
    ],
)
def test_bad_tuning_fails_before_anything_is_written(
    tmp_path: Path, args: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    assert ppo.main(["--out", str(tmp_path / "runs"), "--name", "x", *args]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert not (tmp_path / "runs").exists()


def test_resume_takes_no_tuning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ppo.main(["--resume", str(tmp_path), "--tuned"]) == 2
    assert "--tuned" in capsys.readouterr().err
    assert ppo.main(["--resume", str(tmp_path), "--action-repeat", "5"]) == 2
    assert ppo.main(["--race", str(tmp_path), "--critic", "privileged"]) == 2


def test_a_tuned_run_trains_resumes_exactly_and_races(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    common = ["--out", str(tmp_path), "--episodes", "2", "--seed", "7", "--tuned"]
    assert ppo.main([*common, "--name", "a", "--iterations", "2", "--workers", "1"]) == 0
    run = tmp_path / "a"
    spec, config = ppo.load_run(run)
    assert {name: getattr(config, name) for name in TUNED} == TUNED
    rows = _history(run)
    # Rollouts and control steps count as before; 150 decisions per episode.
    assert (rows[1]["rollouts"], rows[1]["env_steps"]) == ("4", str(4 * 750))
    assert rows[1]["explained_variance_mc"] != ""
    assert 1 <= int(rows[1]["epochs"]) <= config.epochs

    # The champion is scored at the run's decision rate.
    _, config, policy, record = ppo.load_champion_policy(run)
    assert policy.critic_inputs == config.critic_inputs
    sim = HexapodSim(spec.morphology, TERRAINS["carpet"], spec.sim)
    again = sim.rollout(PpoController(policy, config.variant, config.frequency,
                                      action_repeat=config.action_repeat), spec.duration)
    assert again.to_dict() == record["terrains"]["carpet"]

    # Resumed with one worker == straight through with two, bit for bit.
    assert ppo.main(["--resume", str(run), "--iterations", "3"]) == 0
    assert ppo.main([*common, "--name", "b", "--iterations", "3", "--workers", "2"]) == 0
    resumed = torch.load(run / ppo.CHECKPOINT, weights_only=True)
    straight = torch.load(tmp_path / "b" / ppo.CHECKPOINT, weights_only=True)
    assert resumed["iteration"] == straight["iteration"] == 3
    for name, weights in straight["policy"].items():
        assert torch.equal(resumed["policy"][name], weights), name
    timing = ("seconds", "eval_fitness", "champion")
    for row_a, row_b in zip(_history(run), _history(tmp_path / "b"), strict=True):
        assert {k: v for k, v in row_a.items() if k not in timing} == {
            k: v for k, v in row_b.items() if k not in timing}
    capsys.readouterr()

    assert ppo.main(["--race", str(run)]) == 0
    assert "rugged_carpet" in capsys.readouterr().out
