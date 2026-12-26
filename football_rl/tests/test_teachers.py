"""The coach of the player on the ball (`football_rl.teachers`): decisions, loss, and its place in the training."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from football_rl.baselines import combining_actions
from football_rl.config import DEFAULT_CONFIG, PPOHyperparams, ReplayConfig
from football_rl.env import FootballParallelEnv
from football_rl.policy import kick_targets
from football_rl.teachers import carrier_loss, carrier_targets
from football_rl.train_ppo import ParameterSharingPPOTrainer, parse_config_overrides

ARC = math.radians(35.0)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _coach_in_world_state(pos, vel, facing, c, opp, hold) -> dict:
    """The coach's rules written one player at a time on true positions (canonical frame, keepers first in `pos` and `opp`)."""
    me, goal = pos[c], np.array([1400.0, 420.0])
    to_goal = goal - me
    goal_angle = math.atan2(to_goal[1], to_goal[0])
    if math.hypot(*to_goal) < 420 and abs(_wrap(goal_angle - facing)) < ARC:
        return dict(kick=True, target=5, aim=_wrap(goal_angle - facing) / ARC, power=1.0)
    pressed = hold > 2.5
    for o in opp[1:]:
        d = o - me
        ahead = math.cos(math.atan2(d[1], d[0]) - goal_angle) > 0.3
        pressed = pressed or math.hypot(*d) < 110 or (ahead and math.hypot(*d) < 170)
    best = None
    for j in range(1, 6):
        if j == c:
            continue
        now = pos[j] - me
        lead = np.clip(pos[j] + vel[j] * math.hypot(*now) / 380.0, 30.0, [1370.0, 810.0])
        d = lead - me
        length = math.hypot(*d)
        gain = math.hypot(*to_goal) - math.hypot(*(goal - lead))
        if not 90 <= length <= 600 or gain < (0.0 if pressed else 150.0):
            continue
        room = min(math.hypot(*(o - lead)) for o in opp)
        lane = min(math.hypot(*(me + min(1.0, max(0.0, (o - me) @ d / length ** 2)) * d - o)) for o in opp)
        if room < 75 or lane < 42:
            continue
        turn = _wrap(math.atan2(d[1], d[0]) - facing)
        score = gain + 0.5 * min(room, 200.0) - 100.0 * max(0.0, abs(turn) - ARC)
        if best is None or score > best[0]:
            best = (score, j, turn, length, abs(_wrap(math.atan2(now[1], now[0]) - facing)))
    if best is not None:
        _, j, turn, length, now_turn = best
        if abs(turn) <= ARC and now_turn <= ARC:
            speed = math.sqrt(190.0 ** 2 + 2 * 155.0 * length)
            share = min(1.0, max(0.05, (speed - 160.0) / (600.0 - 160.0)))
            slot = [k for k in range(6) if k != c].index(j)
            return dict(kick=True, target=slot, aim=None, power=2 * share - 1)
        return dict(kick=False, throttle=0.6 if abs(turn) < 1.2 else 0.3, steer=min(1.0, max(-1.0, 2 * turn)))
    if hold > 4.2:
        return dict(kick=True, target=5, aim=max(-1.0, min(1.0, _wrap(goal_angle - facing) / ARC)), power=1.0)
    values = []
    for degrees in range(-120, 121, 20):
        angle = goal_angle + math.radians(degrees)
        spot = me + 110.0 * np.array([math.cos(angle), math.sin(angle)])
        room = min(math.hypot(*(o - spot)) for o in opp[1:])
        inside = 30 < spot[0] < 1370 and 30 < spot[1] < 810
        values.append((min(room, 160.0) + 60 * math.cos(math.radians(degrees)) + 25 * math.cos(angle - facing) - (0 if inside else 1000), angle))
    turn = _wrap(max(values)[1] - facing)
    return dict(kick=False, throttle=1.0 if abs(turn) < 1.2 else 0.3, steer=min(1.0, max(-1.0, 2 * turn)))


def _situations(steps: int):
    """`(observation row, world state)` of every outfield player on the ball while two training bots play each other."""
    env = FootballParallelEnv(replace(DEFAULT_CONFIG, replay=ReplayConfig(enable_recording=False)))
    env.reset(seed=11)
    rng = np.random.default_rng(11)
    for t in range(steps):
        action = np.concatenate([combining_actions(env, 0), combining_actions(env, 1)])
        action[:, :2] += rng.normal(0, 0.5, (12, 2))
        if t % 160 < 100:
            action[:, 2] = -1.0          # keep the ball longer than the bots would, so that every rule is met
        env.step_array(np.clip(action, -1, 1).astype(np.float32))
        h = env.ball_holder
        if h is None or h % 6 == 0:
            continue
        team, flip = h // 6, env.team_side[h // 6] != 0
        pos, vel, ang = env.player_pos.copy(), env.player_vel.copy(), float(env.player_angle[h])
        if flip:
            pos, vel, ang = np.array([1400.0, 840.0]) - pos, -vel, ang + math.pi
        mine, theirs = slice(6 * team, 6 * team + 6), slice(6 * (1 - team), 6 * (1 - team) + 6)
        yield env._get_observations_array()[h].copy(), (pos[mine], vel[mine], ang, h % 6, pos[theirs], float(env.ball_hold_timer))


def test_the_coach_decides_from_the_observation_what_its_rules_say_on_the_true_positions() -> None:
    """[RED] The decisions equal those of the plain rules, except where rounding of the inputs flips a comparison. Players
    faster than their top speed (for a moment after a tackle) are left out: the observation of the own velocity ends there."""
    rows, states = zip(*_situations(6000))
    coach = carrier_targets(torch.as_tensor(np.stack(rows)), DEFAULT_CONFIG)
    seen, differ = {"shot": 0, "pass": 0, "turn": 0, "dribble": 0, "clear": 0}, 0
    for i, state in enumerate(states):
        want = _coach_in_world_state(*state)
        if math.hypot(*state[1][state[3]]) > 188.0:
            continue
        if not bool(coach.ready[i]):
            assert not bool(coach.kick[i])
            continue
        if want["kick"]:
            same = bool(coach.kick[i]) and int(coach.target[i]) == want["target"] and abs(float(coach.power[i]) - want["power"]) < 0.01
            if same and want["aim"] is not None:
                same = abs(float(coach.aim[i]) - want["aim"]) < 0.01
            kind = "pass" if want["target"] < 5 else ("clear" if state[5] > 4.2 else "shot")
        else:
            run = coach.run[i].tolist()
            same = not bool(coach.kick[i]) and abs(run[0] - want["throttle"]) < 0.01 and abs(run[1] - want["steer"]) < 0.02
            kind = "turn" if want["throttle"] == 0.6 else "dribble"
        seen[kind] += 1
        differ += not same
    assert min(seen.values()) >= 5, seen
    assert differ <= 0.002 * sum(seen.values()), (differ, seen)


SPECS = ["ppo.policy_head=hybrid7", "ppo.fire_entropy=separate", "mechanics.obs_tackle_clearance_fix=true"]
COACH = ["ppo.carry_teacher_coef=2", "ppo.carry_teacher_fade_start=1", "ppo.carry_teacher_fade_end=2"]


def _trainer(tmp_path: Path, specs, name: str = "run", **kwargs) -> ParameterSharingPPOTrainer:
    base = replace(DEFAULT_CONFIG, replay=ReplayConfig(enable_recording=False, save_dir=str(tmp_path / f"r_{name}")))
    cfg, applied = parse_config_overrides(specs, base)
    return ParameterSharingPPOTrainer(config=cfg, num_envs=1, rollout_steps=kwargs.pop("rollout_steps", 24), device="cpu",
                                      checkpoint_dir=str(tmp_path / name), seed=3, config_overrides=applied, **kwargs)


@pytest.mark.parametrize("gain", [1, 2])
def test_updates_with_only_the_coach_make_the_network_decide_like_it(tmp_path: Path, gain: int) -> None:
    """[RED] No advantages: after repeated updates on 256 situations the network kicks, picks and runs as the coach."""
    obs = torch.as_tensor(np.stack([row for row, _ in _situations(2500)])[:256])
    trainer = _trainer(tmp_path, SPECS + ([f"ppo.throttle_gain={gain}"] if gain != 1 else []))
    try:
        net = trainer.blue_field_policy
        coach = carrier_targets(obs, trainer.cfg)
        with torch.no_grad():
            actions, logprob, _, value = net.get_action_and_value(obs)
        batch = (obs, actions, logprob, torch.zeros(len(obs)), value, value)
        errors = [trainer._ppo_update_role(net, trainer.blue_field_optimizer, *batch, carry_teacher=1.0)["carry_error"]
                  for _ in range(120)]
        mean, p_kick, _ = net.hybrid_heads(obs)
        logits = net.actor_mean(obs)[:, 6:].masked_fill(~kick_targets(obs)[1], -torch.inf)
    finally:
        trainer.vec_env.close()
    assert errors[-1] < 0.25 * errors[0]
    assert ((p_kick > 0.5) == coach.kick)[coach.ready].float().mean() > 0.95
    assert (logits.argmax(-1) == coach.target)[coach.kick].float().mean() > 0.9
    running = ~coach.kick
    assert (mean[running, 0] / gain - coach.run[running, 0]).abs().mean() < 0.15


def test_the_loss_counts_only_what_the_decision_uses() -> None:
    """[RED] One row each: a dribble ignores receiver, power and aim; a pass ignores throttle, steer and aim; before a kick
    can fire, kicking is not judged."""
    from football_rl.policy import ActorCritic
    torch.manual_seed(0)
    net = ActorCritic(policy_head="hybrid7")
    rows = torch.as_tensor(np.stack([row for row, _ in _situations(1500)]))
    coach = carrier_targets(rows, DEFAULT_CONFIG)
    run_row = int(torch.nonzero(~coach.kick & coach.ready)[0])
    pass_row = int(torch.nonzero(coach.kick & (coach.target < 5))[0])
    base = carrier_loss(net, rows, coach)
    moved = coach._replace(power=coach.power + 1.0, aim=coach.aim + 1.0)
    assert carrier_loss(net, rows, moved)[run_row] == base[run_row] and carrier_loss(net, rows, moved)[pass_row] != base[pass_row]
    assert carrier_loss(net, rows, coach._replace(aim=coach.aim + 1.0))[pass_row] == base[pass_row]
    assert carrier_loss(net, rows, coach._replace(run=coach.run + 1.0))[pass_row] == base[pass_row]
    held = carrier_loss(net, rows, coach._replace(ready=torch.zeros_like(coach.ready)))
    assert float(held[run_row]) == pytest.approx(float(base[run_row]) + math.log(1.0 - float(net.hybrid_heads(rows)[1][run_row])), abs=1e-5)


def test_the_coach_teaches_the_field_networks_until_it_has_faded(tmp_path: Path) -> None:
    """[RED] Only a field network that had the ball differs from a run without the coach; the record shows weight and error."""
    states = {}
    for name, specs in (("plain", SPECS), ("coached", SPECS + COACH)):
        trainer = _trainer(tmp_path, specs, name)
        try:
            trainer.train(total_updates=1)
            states[name] = {n: [v.clone() for v in getattr(trainer, f"{n}_policy").state_dict().values()]
                            for n in ("blue_field", "red_field", "blue_keeper", "red_keeper")}
            if name == "coached":
                trainer.train(total_updates=1)
                first, second = (record["carry_teacher"] for record in trainer.generation_history[-2:])
        finally:
            trainer.vec_env.close()
    same = {n: all(torch.equal(a, b) for a, b in zip(states["plain"][n], states["coached"][n])) for n in states["plain"]}
    assert any(share > 0 for share in first["rows"].values())
    assert same == {"blue_keeper": True, "red_keeper": True, **{n: share == 0 for n, share in first["rows"].items()}}
    assert (first["weight"], second["weight"]) == (2.0, 0.0)


@pytest.mark.parametrize("bad", [
    dict(carry_teacher_coef=-1.0), dict(carry_teacher_coef=float("inf")),
    dict(carry_teacher_coef=1.0, carry_teacher_fade_start=3, carry_teacher_fade_end=3),
    dict(carry_teacher_coef=1.0, carry_teacher_fade_end=3, policy_head="hybrid5"),
])
def test_carrier_coach_config_validation(bad: dict) -> None:
    with pytest.raises(ValueError, match="carry_teacher"):
        PPOHyperparams(**{"policy_head": "hybrid7", "fire_entropy": "separate", **bad})


def test_no_player_on_the_ball_is_no_error() -> None:
    from football_rl.policy import ActorCritic
    empty = torch.zeros(0, 82)
    coach = carrier_targets(empty, DEFAULT_CONFIG)
    assert carrier_loss(ActorCritic(policy_head="hybrid7"), empty, coach).shape == (0,)
