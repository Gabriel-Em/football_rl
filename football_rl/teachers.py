"""Scripted teachers of the field networks: what a simple coach would do in a player's place, computed from its observation.

The PPO update adds the distance to these targets to the loss with a weight that fades out (`PPOHyperparams.mark_teacher_*`
and `carry_teacher_*`). The rewards stay as they are, and nothing outside the player's own observation is used.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Tuple

import torch

from football_rl.baselines import (
    ARRIVE_RADIUS,
    COMBO_ARRIVAL_SPEED,
    COMBO_BALL_SPEED,
    COMBO_FULL_KICK_SPEED,
    FACING_LIMIT,
    STEER_GAIN,
    TURNING_THROTTLE,
)
from football_rl.config import EnvConfig, PhysicsConfig
from football_rl.policy import KICK_TARGET_FREE, ActorCritic, kick_targets, masked_target_log_probs_and_entropy

# Observation column of the possession owner: negative while the opponent holds the ball or touched it last.
POSSESSION_OWNER_OBS_INDEX = 76


def marking_teacher_targets(obs: torch.Tensor, physics: PhysicsConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(taught rows (n,), throttle and steer (n, 2))`: the scripted run to the spot in obs[11:13], as `baselines._drive`.

    Taught are the field players' rows on which the opponent has the ball (or touched it last) and the marking cue is
    written. A player without a job still reads the enemy goal there, which is recognised by computing the goal's
    bearing and distance from the player's own position and heading.
    """
    width, height = physics.field_width, physics.field_height
    diagonal = math.hypot(width, height)
    dx = width - 0.5 * (obs[:, 0] + 1.0) * width
    dy = 0.5 * height - 0.5 * (obs[:, 1] + 1.0) * height
    angle, distance = obs[:, 11] * math.pi, obs[:, 12] * diagonal
    to_goal = torch.atan2(dy, dx) - torch.atan2(obs[:, 2], obs[:, 3])
    shows_goal = (torch.cos(angle - to_goal) > 1.0 - 1e-5) & (torch.abs(distance - torch.hypot(dx, dy)) < 0.5)
    rows = (obs[:, POSSESSION_OWNER_OBS_INDEX] < 0.0) & ~shows_goal
    run = torch.where(torch.abs(angle) < FACING_LIMIT, 1.0, TURNING_THROTTLE)
    run = torch.where(distance > ARRIVE_RADIUS, run, torch.zeros_like(run))
    return rows, torch.stack([run, torch.clamp(STEER_GAIN * angle, -1.0, 1.0)], dim=-1)


# The coach of the player on the ball; distances in u.
SHOOT_RANGE = 420.0          # shoots when the goal centre is this near and inside the kickable arc
PRESSED_BY = 110.0           # pressed: an opposing outfielder this near ...
PRESSED_AHEAD = 170.0        # ... or this near in the direction of the goal (cosine above PRESSED_AHEAD_COS) ...
PRESSED_AHEAD_COS = 0.3
PRESSED_AFTER = 2.5          # ... or the ball held for this many seconds
CLEAR_AFTER = 4.2            # without a receiver, kicks toward the goal before the five-second violation
RECEIVER_FREE = 75.0         # an open receiver: no opponent this near to it ...
LANE_FREE = 42.0             # ... nor to the straight line of the pass
PASS_MIN, PASS_MAX = 90.0, 600.0
PASS_GAIN = 150.0            # an unpressed player passes only this much nearer to the goal; a pressed one also for no gain
FREE_BONUS, FREE_CAP, TURN_COST = 0.5, 200.0, 100.0     # receiver score: gain + bonus * room (capped) - cost per rad to turn
DRIBBLE_AHEAD = 110.0        # looks for room this far away, in headings of 20 degrees around the goal direction
ROOM_CAP, GOAL_PULL, HEADING_PULL = 160.0, 60.0, 25.0
PITCH_MARGIN = 30.0
FACING, TURN_THROTTLE, PASS_TURN_THROTTLE = 1.2, 0.3, 0.6
KICK_ARC = math.radians(35.0)


class CarrierTargets(NamedTuple):
    """The coach's decision for each of n players on the ball."""

    ready: torch.Tensor      # bool: a kick can fire in this decision
    kick: torch.Tensor       # bool: kick now (only on ready rows)
    target: torch.Tensor     # int64: receiver slot 0..4 of `kick_targets`, or KICK_TARGET_FREE for a kick along `aim`
    aim: torch.Tensor        # aim of a FREE kick, in units of the kickable arc
    power: torch.Tensor      # mean of the power sample, 2 * share - 1
    run: torch.Tensor        # (n, 2) throttle and steer when not kicking


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def _nearest(points: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    """Distance of each of `points` (n, k, 2) to the nearest of `others` (n, m, 2)."""
    return torch.linalg.vector_norm(points[:, :, None] - others[:, None], dim=-1).amin(-1)


def carrier_targets(obs: torch.Tensor, config: EnvConfig) -> CarrierTargets:
    """What the coach does in the place of each outfield player on the ball; `obs` (n, 82) holds only such rows.

    Shoots near the goal; else passes to the open team-mate that brings the ball most toward the goal, turning to it first
    if it stands outside the kickable arc; else dribbles to where there is room. Team-canonical coordinates throughout.
    """
    phys, mech = config.physics, config.mechanics
    width, height = phys.field_width, phys.field_height
    diagonal = math.hypot(width, height)
    me = torch.stack([0.5 * (obs[:, 0] + 1.0) * width, 0.5 * (obs[:, 1] + 1.0) * height], dim=-1)
    facing = torch.atan2(obs[:, 2], obs[:, 3])
    top_speed = torch.where(obs[:, 13] < -0.5, phys.def_max_speed, torch.where(obs[:, 13] > 0.5, phys.atk_max_speed, phys.mid_max_speed))
    my_velocity = obs[:, 4:6] * top_speed[:, None]
    hold = obs[:, 8] * mech.field_max_hold_time
    ready, valid, _ = kick_targets(obs)

    entity = obs[:, 16:76].reshape(-1, 12, 5)
    bearing = facing[:, None] + entity[:, :, 2] * math.pi
    offset = (entity[:, :, 1] * diagonal)[..., None] * torch.stack([torch.cos(bearing), torch.sin(bearing)], dim=-1)
    velocity = my_velocity[:, None] + entity[:, :, 3:5] * (phys.ball_max_launch_speed + phys.player_max_speed)
    opponents = me[:, None] + offset[:, 6:12]                                    # five outfielders, then the keeper
    goal = me.new_tensor([width, 0.5 * height])
    to_goal = goal - me
    goal_distance = torch.linalg.vector_norm(to_goal, dim=-1)
    goal_angle = torch.atan2(to_goal[:, 1], to_goal[:, 0])
    goal_turn = _wrap(goal_angle - facing)
    shoot = (goal_distance < SHOOT_RANGE) & (goal_turn.abs() < KICK_ARC)

    near = entity[:, 6:11, 1] * diagonal
    ahead = torch.cos(bearing[:, 6:11] - goal_angle[:, None]) > PRESSED_AHEAD_COS
    pressed = ((near < PRESSED_BY) | ((near < PRESSED_AHEAD) & ahead)).any(-1) | (hold > PRESSED_AFTER)

    # Receivers: team-mate slots 1..4 of 0..4 (slot 0 is the own keeper), met where they will be when the ball arrives.
    mate = me[:, None] + offset[:, 1:6]
    lead = mate + velocity[:, 1:6] * (entity[:, 1:6, 1:2] * diagonal / COMBO_BALL_SPEED)
    lead = torch.stack([lead[..., 0].clamp(PITCH_MARGIN, width - PITCH_MARGIN), lead[..., 1].clamp(PITCH_MARGIN, height - PITCH_MARGIN)], dim=-1)
    way = lead - me[:, None]
    length = torch.linalg.vector_norm(way, dim=-1)
    gain = goal_distance[:, None] - torch.linalg.vector_norm(goal - lead, dim=-1)
    room = _nearest(lead, opponents)
    along = ((opponents[:, None] - me[:, None, None]) * way[:, :, None]).sum(-1) / (length[..., None] ** 2).clamp(min=1e-6)
    on_lane = me[:, None, None] + along.clamp(0.0, 1.0)[..., None] * way[:, :, None]
    lane = torch.linalg.vector_norm(opponents[:, None] - on_lane, dim=-1).amin(-1)
    pass_angle = torch.atan2(way[..., 1], way[..., 0])
    turn = _wrap(pass_angle - facing[:, None])
    is_open = (length >= PASS_MIN) & (length <= PASS_MAX) & (room >= RECEIVER_FREE) & (lane >= LANE_FREE)
    is_open &= gain >= torch.where(pressed, 0.0, PASS_GAIN)[:, None]
    is_open[:, 0] = False
    score = gain + FREE_BONUS * room.clamp(max=FREE_CAP) - TURN_COST * (turn.abs() - KICK_ARC).clamp(min=0.0)
    best = torch.where(is_open, score, -torch.inf).argmax(-1)
    rows = torch.arange(len(obs), device=obs.device)
    has_receiver = is_open.any(-1)
    in_arc = (turn[rows, best].abs() <= KICK_ARC) & valid[rows, best]
    to_mate = ~shoot & has_receiver & in_arc
    turn_to_mate = ~shoot & has_receiver & ~in_arc
    clear = ~shoot & ~has_receiver & (hold > CLEAR_AFTER)

    heading = goal_angle[:, None] + torch.deg2rad(torch.arange(-120.0, 121.0, 20.0, device=obs.device))
    spot = me[:, None] + DRIBBLE_AHEAD * torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
    inside = ((spot > PITCH_MARGIN) & (spot < goal.new_tensor([width, height]) - PITCH_MARGIN)).all(-1)
    value = (
        _nearest(spot, opponents[:, :5]).clamp(max=ROOM_CAP)
        + GOAL_PULL * torch.cos(heading - goal_angle[:, None])
        + HEADING_PULL * torch.cos(heading - facing[:, None])
        - 1e3 * (~inside).to(obs.dtype)
    )
    dribble_turn = _wrap(heading[rows, value.argmax(-1)] - facing)
    run_turn = torch.where(turn_to_mate, turn[rows, best], dribble_turn)
    full = torch.where(turn_to_mate, PASS_TURN_THROTTLE, 1.0)
    throttle = torch.where(run_turn.abs() < FACING, full, TURN_THROTTLE)

    speed = torch.sqrt(COMBO_ARRIVAL_SPEED ** 2 + 2.0 * phys.ball_friction_decel * length[rows, best])
    share = ((speed - phys.ball_min_kick_speed) / (COMBO_FULL_KICK_SPEED - phys.ball_min_kick_speed)).clamp(0.05, 1.0)
    share = torch.where(to_mate, share, 1.0)
    return CarrierTargets(
        ready=ready,
        kick=(shoot | to_mate | clear) & ready,
        target=torch.where(to_mate, best, KICK_TARGET_FREE),
        aim=(goal_turn / KICK_ARC).clamp(-1.0, 1.0),
        power=2.0 * share - 1.0,
        run=torch.stack([throttle, (STEER_GAIN * run_turn).clamp(-1.0, 1.0)], dim=-1),
    )


def carrier_loss(policy: ActorCritic, obs: torch.Tensor, coach: CarrierTargets) -> torch.Tensor:
    """Distance (n,) of a hybrid7 network's decision from the coach's, on rows of players on the ball.

    Where a kick can fire: minus the log-probability of kicking or not as the coach does. On kicks also minus the
    log-probability of the receiver and the squared error of the power, and of the aim of a FREE kick. Otherwise the
    squared error of throttle and steer, the throttle in units of the network's own full effort.
    """
    z = policy.actor_mean(obs)
    mean, p = policy._hybrid_split(z)
    log_target, _ = masked_target_log_probs_and_entropy(z[:, 6:], kick_targets(obs)[1])
    zero = torch.zeros_like(p[:, 0])
    fire = -torch.log(torch.where(coach.kick, p[:, 0], 1.0 - p[:, 0]))
    receiver = -log_target.gather(-1, coach.target[:, None]).squeeze(-1)
    free = coach.target == KICK_TARGET_FREE
    kicking = receiver + (mean[:, 2] - coach.power) ** 2 + torch.where(free, (mean[:, 3] - coach.aim) ** 2, zero)
    gain = policy.throttle_gain_value
    running = (mean[:, 0] - gain * coach.run[:, 0]) ** 2 + (mean[:, 1] - coach.run[:, 1]) ** 2
    return torch.where(coach.ready, fire, zero) + torch.where(coach.kick, kicking, running)
