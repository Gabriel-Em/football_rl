"""Which team-mate the coach would pass to: the rule shared by the pass cue in the observations and the carrier's coach.

Distances in u, team-canonical coordinates (own goal at x = 0). `teachers.carrier_targets` applies the same rule to batches
of observations; this module does it for one player on the ball from the engine's state.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from football_rl.baselines import COMBO_BALL_SPEED
from football_rl.config import PhysicsConfig

SHOOT_RANGE = 420.0          # shoots when the goal centre is this near and inside the kickable arc
KICK_ARC = math.radians(35.0)
PRESSED_BY = 110.0           # pressed: an opposing outfielder this near ...
PRESSED_AHEAD = 170.0        # ... or this near in the direction of the goal (cosine above PRESSED_AHEAD_COS) ...
PRESSED_AHEAD_COS = 0.3
PRESSED_AFTER = 2.5          # ... or the ball held for this many seconds
RECEIVER_FREE = 75.0         # an open receiver: no opponent this near to it ...
LANE_FREE = 42.0             # ... nor to the straight line of the pass
PASS_MIN, PASS_MAX = 90.0, 600.0
PASS_GAIN = 150.0            # an unpressed player passes only this much nearer to the goal; a pressed one also for no gain
FREE_BONUS, FREE_CAP, TURN_COST = 0.5, 200.0, 100.0     # receiver score: gain + bonus * room (capped) - cost per rad to turn
PITCH_MARGIN = 30.0


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pass_target(
    me: np.ndarray, facing: float, hold: float, mates: np.ndarray, mate_velocity: np.ndarray, opponents: np.ndarray,
    phys: PhysicsConfig,
) -> Optional[np.ndarray]:
    """Offset (2,) from `me` to the point where the best open team-mate meets a pass, None when the coach would shoot, dribble
    or clear. `mates` (4, 2) are the other outfielders, `opponents` (6, 2) the keeper first, `hold` the seconds on the ball."""
    goal = np.array([phys.field_width, 0.5 * phys.field_height])
    to_goal = goal - me
    goal_distance, goal_angle = math.hypot(*to_goal), math.atan2(to_goal[1], to_goal[0])
    if goal_distance < SHOOT_RANGE and abs(_wrap(goal_angle - facing)) < KICK_ARC:
        return None
    rel = opponents[1:] - me
    near = np.hypot(rel[:, 0], rel[:, 1])
    ahead = np.cos(np.arctan2(rel[:, 1], rel[:, 0]) - goal_angle) > PRESSED_AHEAD_COS
    pressed = hold > PRESSED_AFTER or bool(((near < PRESSED_BY) | ((near < PRESSED_AHEAD) & ahead)).any())

    distance = np.hypot(mates[:, 0] - me[0], mates[:, 1] - me[1])
    lead = mates + mate_velocity * (distance / COMBO_BALL_SPEED)[:, None]
    lead = np.clip(lead, PITCH_MARGIN, np.array([phys.field_width, phys.field_height]) - PITCH_MARGIN)
    way = lead - me
    length = np.hypot(way[:, 0], way[:, 1])
    gain = goal_distance - np.hypot(goal[0] - lead[:, 0], goal[1] - lead[:, 1])
    is_open = (length >= PASS_MIN) & (length <= PASS_MAX) & (gain >= (0.0 if pressed else PASS_GAIN))
    if not is_open.any():
        return None
    gap = opponents[None] - lead[:, None]
    room = np.hypot(gap[..., 0], gap[..., 1]).min(axis=1)
    along = np.clip((opponents - me) @ way.T / np.maximum(length ** 2, 1e-6), 0.0, 1.0).T          # (4, 6)
    off = (opponents - me)[None] - along[..., None] * way[:, None]
    lane = np.hypot(off[..., 0], off[..., 1]).min(axis=1)
    is_open &= (room >= RECEIVER_FREE) & (lane >= LANE_FREE)
    if not is_open.any():
        return None
    turn = np.abs(_wrap(np.arctan2(way[:, 1], way[:, 0]) - facing))
    score = gain + FREE_BONUS * np.minimum(room, FREE_CAP) - TURN_COST * np.maximum(turn - KICK_ARC, 0.0)
    return way[int(np.argmax(np.where(is_open, score, -np.inf)))]
