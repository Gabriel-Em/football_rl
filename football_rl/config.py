"""Configuration, physical constants, reward weights, formations, and hyperparameters for 6v6 MARL Football."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Tuple


# ==============================================================================
# Agent & Team Identifiers
# ==============================================================================
TEAM_A: int = 0
TEAM_B: int = 1

SIDE_LEFT: int = 0   # Defends Left goal (0.0, 420.0), attacks Right goal (1400.0, 420.0)
SIDE_RIGHT: int = 1  # Defends Right goal (1400.0, 420.0), attacks Left goal (0.0, 420.0)
TEAM_LEFT: int = SIDE_LEFT
TEAM_RIGHT: int = SIDE_RIGHT

TEAM_A_AGENTS: Tuple[str, ...] = (
    "a_keeper",
    "a_def_1",
    "a_def_2",
    "a_mid_1",
    "a_mid_2",
    "a_atk_1",
)
TEAM_B_AGENTS: Tuple[str, ...] = (
    "b_keeper",
    "b_def_1",
    "b_def_2",
    "b_mid_1",
    "b_mid_2",
    "b_atk_1",
)
ALL_AGENTS: Tuple[str, ...] = TEAM_A_AGENTS + TEAM_B_AGENTS

ROLE_KEEPER: int = 0
ROLE_FIELD: int = 1  # Kept as alias/base for general field-player checks (role != ROLE_KEEPER)
ROLE_DEF: int = 1
ROLE_MID: int = 2
ROLE_ATK: int = 3
ROLE_DEFENDER: int = ROLE_DEF
ROLE_MIDFIELDER: int = ROLE_MID
ROLE_ATTACKER: int = ROLE_ATK


# ==============================================================================
# Dataclass Configurations
# ==============================================================================
@dataclass(frozen=True)
class PhysicsConfig:
    """Exact geometry, entity kinematics, and sub-stepping constants."""

    # Field Dimensions
    field_width: float = 1400.0
    field_height: float = 840.0
    field_center: Tuple[float, float] = (700.0, 420.0)

    # Goals (centered on X = 0.0 and X = 1400.0 walls)
    goal_y_min: float = 320.0
    goal_y_max: float = 520.0
    goal_width: float = 200.0
    left_goal_center: Tuple[float, float] = (0.0, 420.0)
    right_goal_center: Tuple[float, float] = (1400.0, 420.0)

    # Keeper Semi-Circles (The Box)
    keeper_box_radius: float = 195.0

    # Player Kinematics (Base defaults + Role-Specific Profiles)
    player_radius: float = 18.0
    player_max_speed: float = 185.0
    def_max_speed: float = 188.0
    mid_max_speed: float = 192.0
    atk_max_speed: float = 190.0
    keeper_max_speed: float = 180.0
    player_max_turn_rate: float = 1.5 * math.pi  # 270 deg/sec in rad/sec

    # Ball Kinematics
    ball_radius: float = 10.0
    ball_min_kick_speed: float = 160.0
    ball_max_launch_speed: float = 640.0  # Maximum launch speed
    def_max_kick_speed: float = 560.0
    mid_max_kick_speed: float = 600.0
    atk_max_kick_speed: float = 640.0
    keeper_max_kick_speed: float = 640.0
    def_shot_jitter_rad: float = 0.0
    mid_shot_jitter_rad: float = 0.0
    atk_shot_jitter_rad: float = 0.0
    ball_friction_decel: float = 155.0               # Linear friction deceleration across 1400x840 pitch
    ball_wall_restitution: float = 0.85

    # Tick Rate & Frame Skipping
    physics_hz: int = 60
    dt: float = 1.0 / 60.0
    rl_hz: int = 15
    frame_skip: int = 4
    max_rl_steps: int = 2700        # 180.0s * 15 Hz
    max_physics_frames: int = 10800  # 180.0s * 60 Hz
    half_physics_frames: int = 5400  # 90.0s * 60 Hz

    # Throttle Deadzone & Backpedal Multipliers
    throttle_deadzone: float = 0.10         # |throttle_raw| <= 0.10 -> speed = 0.0 (stand still)
    backpedal_threshold: float = -0.10      # throttle_raw in [-0.10, +0.10] -> speed = 0.0; backpedal if < -0.10
    field_backpedal_mult: float = 0.65      # throttle_raw = -1.0 -> -0.65 * role_max_speed
    keeper_backpedal_mult: float = 1.0      # throttle_raw = -1.0 -> -1.0 * keeper_max_speed (full drop-back speed)
    player_accel_rate: float = 10.5         # Exponential velocity smoothing rate (1/s) for fluid accel/decel


@dataclass(frozen=True)
class MechanicsConfig:
    """Player state machines, possession timers, tackle and lunge parameters."""

    # Ball Pickup & Carrying
    pickup_distance: float = 28.0     # player_radius (18.0) + ball_radius (10.0)
    ball_carry_offset: float = 24.0   # player_pos + facing_vec * 24.0
    kick_pickup_cooldown: float = 0.45  # Anti-self-dribble cooldown; cleared on other touch
    pickup_kick_grace: float = 0.08   # Minimum hold duration (s) after picking up ball before kick can trigger
    pickup_tackle_grace: float = 0.15 # Shielding duration (s) after recovering a free loose ball during which carrier cannot be tackled
    pass_reception_tackle_grace: float = 0.10 # Shielding duration (s) after receiving a teammate pass outside goalmouth
    kick_steer_max_deflection_deg: float = 35.0  # Side-foot pass/clearance angle modulation (+/- 35 deg)
    contested_ball_distance: float = 65.0  # Max opponent distance (u) at recovery for a loose ball pickup to be classified as contested
    kick_trigger_threshold: float = 0.35  # action[2] must exceed 0.35 to intentionally kick
    min_pass_distance: float = 85.0   # Minimum kick travel distance to count as a Completed Pass (blocks micro-pass scrums)
    min_shot_speed: float = 240.0     # Minimum ball launch speed (u/s) required to qualify as a Shot on Target
    turnover_reward_cooldown: float = 1.0  # Minimum interval (s) between rewarded turnover events

    # Special Action Trigger (action[3])
    special_trigger_threshold: float = 0.5

    # Kinematic Field Lunges & Role-Specific Tackle Parameters
    field_lunge_speed: float = 320.0       # Units per second impulse during a field tackle
    field_lunge_duration: float = 0.25     # Seconds the lunge impulse lasts
    tackle_miss_stun_time: float = 0.8     # Seconds tackler is frozen/stunned if they miss or fail
    tackle_victim_stun_time: float = 1.0   # Seconds victim is frozen after losing the ball

    # Expanded Max Tackle Radii (Base Reach + Lunge)
    tackle_radius_def: float = 85.0
    tackle_radius_mid: float = 75.0
    tackle_radius_atk: float = 65.0

    # Base Probabilities (at point-blank range)
    tackle_prob_def: float = 0.90
    tackle_prob_mid: float = 0.82
    tackle_prob_atk: float = 0.74

    tackled_opponent_cooldown: float = 1.0
    tackle_fail_cooldown: float = 0.8  # Synced to tackle_miss_stun_time

    # Keeper Lunge & Perimeter Strip
    keeper_obs_speed_norm: float = 430.0  # observation normalisation for keeper velocity
    keeper_dive_speed: float = 340.0
    lunge_duration: float = 0.25
    lunge_cooldown: float = 1.8
    keeper_lunge_cooldown: float = 1.8
    keeper_strip_stun_duration: float = 0.20
    keeper_strip_self_kick_cooldown: float = 2.0  # 0.0 reward and no save stat if keeper kicked in last 2.0s

    # Hold Rules & Violation Penalties
    field_max_hold_time: float = 5.0
    ghost_duration: float = 3.0
    field_violation_pickup_cooldown: float = 3.0
    field_violation_tackle_cooldown: float = 3.0
    keeper_max_hold_time: float = 5.0
    box_timer_obs_norm: float = 5.0         # observation normalisation for the loose-box-ball timer
    keeper_foul_pickup_cooldown: float = 2.0  # Pickup lockout (s) applied to a keeper after a 5s hold foul
    post_save_box_grace_time: float = 2.0   # Grace period (s) after GK save before box loose timer accumulates

    # Dynamic Semicircle Shrinking Parameters (Anti-Stall on Unclaimed Loose Box Balls)
    box_shrink_grace_time: float = 2.0      # seconds an unclaimed loose ball must be completely stopped inside the box before semicircle starts shrinking
    box_ball_stopped_threshold: float = 15.0 # max ball speed (u/s) for ball to be considered completely stopped
    box_shrink_rate: float = 55.0           # units/sec radial shrink speed allowing outfielders closer and closer
    box_expand_rate: float = 220.0          # units/sec smooth radial re-expansion speed once ball is claimed or exits box
    box_min_radius: float = 0.0             # minimum radius the semicircle can shrink to (0.0 = completely open)

    # Pass Flight Timeout & Pinned Ball Unsticking
    max_pass_flight_time: float = 3.0       # Max time (s) after a kick for a direct pickup to count as a pass/interception
    max_wall_pass_flight_time: float = 3.5  # Max time (s) after a kick for a side-wall bank pass to be received
    min_wall_pass_distance: float = 85.0    # Min displacement (u) between kick origin and receiver for wall pass
    pinned_ball_max_time: float = 2.0       # Time (s) a slow loose ball near a wall/box can stay jammed before nudge
    pinned_ball_speed_thresh: float = 18.0  # Max ball speed (u/s) considered pinned/stuck
    pinned_ball_nudge_speed: float = 95.0   # Inward impulse speed (u/s) applied to unstick a pinned ball

    # Kickoff Protection & GK Possession Buffer
    kickoff_protection_time: float = 1.2    # Time (s) after kickoff during which carrier cannot be tackled
    kickoff_exclusion_radius: float = 130.0 # Radial buffer keeping opponents outside center spot at kickoff
    gk_hold_opponent_buffer: float = 265.0  # Min distance opposing field players must keep from goal center while GK holds ball
    gk_hold_push_speed: float = 185.0       # Smooth radial pushback speed (u/s) capped at player max speed (no wave surfing)
    tackle_whiff_max_ball_dist: float = 180.0  # Max distance to ball within which an out-of-range tackle triggers a physical whiff stun

    # Tackle readiness observation (obs[8] of the carrier's opponents). True measures the distance from body contact,
    # max(0, d - (2 * player_radius - 8)), as the tackle itself does; False measures it centre to centre.
    obs_tackle_clearance_fix: bool = False
    # Marking cue. True: while a field player's team is out of possession, obs[11:13] (direction and distance of the
    # enemy goal) point at the spot the tactical potential assigns to it instead: the ball for a presser, the goal-side
    # point of its opponent for a marker.
    obs_mark_cue: bool = False
    # Pass cue. True: while an outfielder on the ball has an open receiver (`pass_options.pass_target`), its obs[11:13]
    # (direction and distance of the enemy goal) point at the place to pass to and its obs[9] is 1; without a receiver
    # obs[9] is 0. The tackle cooldown, which obs[9] shows otherwise, has no meaning for a player on the ball.
    obs_pass_cue: bool = False

    def __post_init__(self) -> None:
        for name in ("obs_mark_cue", "obs_pass_cue"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        if not isinstance(self.obs_tackle_clearance_fix, bool):
            raise ValueError(f"obs_tackle_clearance_fix must be a bool, got {self.obs_tackle_clearance_fix!r}")


@dataclass(frozen=True)
class VisionConfig:
    """Observation space & vision cone parameters."""

    fov_deg: float = 210.0
    half_fov_rad: float = math.radians(105.0)  # +/- 105 deg (210 deg total FOV)
    max_range: float = 650.0
    peripheral_radar_presence: float = 0.25  # Non-zero presence flag for entities outside the 650u / 210-deg cone

    self_feature_dim: int = 16  # indices 0..12 + indices 13..15 one-hot [is_def, is_mid, is_atk]
    num_entity_slots: int = 12  # Slot 0: Ball, Slots 1..5: Teammates, Slots 6..10: Field Opps, Slot 11: Enemy Keeper
    entity_feature_dim: int = 5
    obs_dim: int = 82          # 16 + (12 * 5) + 6 match-state floats (possession, flight, time, half, post-kick timer, turnover cooldown)
    action_dim: int = 4
    critic_vel_norm: float = 340.0  # Velocity normalization denominator for centralized critic state


@dataclass(frozen=True)
class RewardConfig:
    """Markovian 3-tier zero-sum adversarial and team-cooperative reward weights."""

    # Tier 1: Objective Discrete Game Events (Strictly Zero-Sum Adversarial Transitions)
    goal_team_shared: float = 10.0
    goal_concede_team_shared: float = -10.0
    goal_scorer_ind: float = 3.0
    goal_assist_ind: float = 2.5
    goal_assist_window_sec: float = 4.0
    own_goal_ind: float = -3.0

    # Shot on Target & Save (Zero-Sum Paired Accounting)
    shot_on_target_ind: float = 0.45
    shot_on_target_team: float = 0.15
    keeper_save_ind: float = 1.20
    keeper_save_team: float = 0.30

    # Passing & Progression (Team-Cooperative + Anti-Oscillation)
    pass_threat_coeff: float = 6.0
    pass_press_escape_coeff: float = 0.60
    through_ball_stride_bonus: float = 0.80
    completed_pass_receiver_ind: float = 0.15
    completed_pass_team: float = 0.20

    # Strictly Zero-Sum Turnover Events (Win Ind + 6*Win Team + Loss Ind + 6*Loss Team == 0.0)
    successful_tackle_tackler_ind: float = 0.40
    successful_tackle_team: float = 0.25
    successful_tackle_carrier_ind: float = -0.40
    intercepted_kicker_ind: float = -0.40
    intercepted_team: float = -0.25

    # Tier 2: Policy-Invariant PBRS Weights (each Phi is bounded above by its weight; the crowd and line-order penalties can make Phi negative)
    shaping_mode: str = "legacy"  # "legacy": undiscounted increments, teleports skipped; "ball": discounted PBRS for ball term only; "all": discounted PBRS for both ball and role terms
    team_advance_pbrs_weight: float = 6.0
    support_potential_weight: float = 0.85
    def_press_potential_weight: float = 0.65
    def_cover_potential_weight: float = 0.75
    keeper_bisect_potential_weight: float = 0.60
    teammate_crowd_weight: float = 0.35
    teammate_crowd_radius: float = 110.0
    line_order_weight: float = 0.6  # Phi penalty scale for a covering defender standing ahead of its own striker
    line_order_sigma: float = 120.0  # distance (u) over which the line-order penalty saturates (tanh)
    loose_ball_secondary_press_blend: float = 0.75
    press_trail_weight: float = 1.0  # presser cost = ball distance + this * how far the player stands upfield of the ball

    # Tier 3: Physical Regularization
    field_5s_violation_ind: float = -1.5
    field_5s_violation_team: float = -0.3
    keeper_5s_violation_ind: float = -1.5
    failed_tackle_ind: float = -0.20

    def __post_init__(self) -> None:
        if self.shaping_mode not in ("legacy", "ball", "all"):
            raise ValueError(
                f"shaping_mode must be 'legacy', 'ball', or 'all', got {self.shaping_mode!r}"
            )
        if not (math.isfinite(self.line_order_weight) and self.line_order_weight >= 0.0):
            raise ValueError(f"line_order_weight must be finite and >= 0, got {self.line_order_weight}")
        if not (math.isfinite(self.line_order_sigma) and self.line_order_sigma > 0.0):
            raise ValueError(f"line_order_sigma must be finite and > 0, got {self.line_order_sigma}")


@dataclass(frozen=True)
class FormationConfig:
    """Canonical set-piece formations assuming the reference team defends Left (X = 0.0).

    Roles order: ("keeper", "def_1", "def_2", "mid_1", "mid_2", "atk_1")
    When a team defends the Right goal (X = 1400.0), coordinates are rotated 180 degrees
    around the pitch center (700.0, 420.0): (1400.0 - x, 840.0 - y), facing_angle + pi.
    """

    # 1. Kickoff / Post-Goal Reset (Starting team on Left vs Defending team on Right)
    kickoff_starting_left: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "keeper": (45.0, 420.0),
            "def_1": (320.0, 345.0),
            "def_2": (320.0, 495.0),
            "mid_1": (520.0, 260.0),
            "mid_2": (520.0, 580.0),
            "atk_1": (700.0, 420.0),  # Ball Carrier at center spot
        }
    )
    kickoff_receiving_right: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "keeper": (1355.0, 420.0),
            "def_1": (1120.0, 495.0),
            "def_2": (1120.0, 345.0),
            "mid_1": (960.0, 220.0),
            "mid_2": (960.0, 620.0),
            "atk_1": (910.0, 420.0),  # Outside center circle (210u from center spot)
        }
    )


@dataclass(frozen=True)
class ReplayConfig:
    """Episode evaluation & JSON trajectory export configuration."""

    save_dir: str = "replays"
    enable_recording: bool = True
    interest_threshold: float = 15.0
    save_best_only: bool = False

    # Interest Score Formula Weights
    goal_weight: float = 5.0
    completed_pass_weight: float = 2.0
    successful_tackle_weight: float = 1.5
    keeper_save_weight: float = 3.0

    # Broadcast & Visualizer Overlays
    show_telemetry: bool = True
    show_pass_lanes: bool = False
    show_wall_tracers: bool = True
    show_radar: bool = False
    auto_focus_carrier: bool = False


def _gaussian4_fire_rate(threshold: float, bias: float) -> float:
    """P(N(tanh(bias), exp(-0.5)) > threshold): the initial gaussian4 firing rate of a head."""
    return 0.5 * math.erfc((threshold - math.tanh(bias)) / math.exp(-0.5) / math.sqrt(2.0))


def _initial_fire_logit(rate: float, floor: float, bound: float, name: str) -> float:
    """Bias `z` with `fire_probability(z, floor, bound) = rate`."""
    share = (rate - floor) / (1.0 - 2.0 * floor)
    if not 0.0 < share < 1.0:
        raise ValueError(f"fire_prob_floor={floor} leaves no room for the initial {name} rate {rate:.4f}")
    ratio = math.log(share / (1.0 - share)) / bound
    if abs(ratio) >= 1.0:
        raise ValueError(f"fire_logit_bound={bound} cannot represent the initial {name} rate {rate:.4f}")
    return bound * math.atanh(ratio)


@dataclass(frozen=True)
class PPOHyperparams:
    """Reference PPO with Parameter Sharing hyperparameters (`field_policy` & `keeper_policy`)."""

    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 2700  # 1 full match per parallel env
    num_minibatches: int = 8
    update_epochs: int = 4
    hidden_dims: Tuple[int, int] = (256, 256)
    # Policy head: "gaussian4" samples all four env action components from Gaussians; "hybrid5" samples throttle,
    # steer and kick power from Gaussians and fires kick and special through bounded Bernoulli heads; "hybrid7" adds
    # an aim Gaussian with its own logstd and a masked categorical kick target over the five teammate slots and FREE
    # (the aim Gaussian) when a ready holder fires the kick.
    policy_head: str = "gaussian4"
    # Hybrid heads: the throttle mean is `throttle_gain * tanh(z)`. The env clips the sampled throttle to [-1, 1], so with a
    # standard deviation near 0.7 and gain 1 a mean of 1 averages only about 0.72 after clipping: a player that wants to
    # sprint cannot. With gain 2 the clipped average of a full-effort mean is about 0.97.
    throttle_gain: float = 1.0
    # Range the Gaussian log standard deviations are clamped to after every update.
    logstd_min: float = -1.25
    logstd_max: float = -0.35
    # Late reduction of the movement noise: the ceiling of the throttle and steer log standard deviations moves linearly from
    # `logstd_max` after generation `move_anneal_start` to `move_logstd_end` after generation `move_anneal_end` and stays
    # there. `move_anneal_end = 0` switches it off. The other components keep `logstd_max`.
    move_logstd_end: float = -1.2
    move_anneal_start: int = 0
    move_anneal_end: int = 0
    # hybrid5 / hybrid7 fire probabilities lie in [floor + (1 - 2*floor)*sigmoid(-bound), 1 - that]; the logit is bounded by `fire_logit_bound`.
    fire_prob_floor: float = 0.005
    fire_logit_bound: float = 6.0
    # hybrid5 / hybrid7 entropy bonus: "joint" applies `ent_coef` to the whole head entropy, including the two Bernoulli fire
    # entropies and the kick-weighted power entropy; "separate" applies `ent_coef` to the Gaussian terms and a detached
    # kick-weighted power term, `fire_ent_coef` to the two Bernoulli fire entropies, and (for hybrid7) `target_ent_coef`
    # to the detached kick-weighted target categorical entropy on ready multi-option rows. hybrid7 requires "separate".
    fire_entropy: str = "joint"
    fire_ent_coef: float = 0.0
    target_ent_coef: float = 0.0
    # Drop the special fire's log-probability from the field networks' PPO ratio on rows where a press cannot start a
    # tackle (`policy.special_noop_rows`): no opponent carrier, tackle cooldown or ghost / stun running. The game is
    # unchanged; only the noise those rows add to the special head's gradient goes. Needs a hybrid head with
    # fire_entropy 'separate' and fire_ent_coef 0, so no entropy term acts on the special fire of the masked rows.
    mask_noop_special: bool = False
    # Marking teacher for the field networks (hybrid heads, needs `mechanics.obs_mark_cue`): the loss gets
    # `mark_teacher_weight(generation)` times the squared distance of the throttle and steer means from the scripted run to
    # the spot the cue shows, on the rows where the opponent has the ball (`teachers.marking_teacher_targets`). It leaves
    # the rewards alone. Full weight up to generation `mark_teacher_fade_start`, then linearly down to 0 at
    # `mark_teacher_fade_end`; a coefficient of 0 switches it off.
    mark_teacher_coef: float = 0.0
    mark_teacher_fade_start: int = 0
    mark_teacher_fade_end: int = 0
    # The same for the coach of the player on the ball (hybrid7 only): when to kick, to whom, how hard, and where to dribble
    # (`teachers.carrier_targets`). A row weighs as much as a marking row at equal coefficients, but only about 2% of the
    # field players' rows are on the ball.
    carry_teacher_coef: float = 0.0
    carry_teacher_fade_start: int = 0
    carry_teacher_fade_end: int = 0

    @staticmethod
    def _faded(coef: float, start: int, end: int, generation: int) -> float:
        """`coef` up to generation `start`, then linearly down to 0 at `end`."""
        if coef == 0.0 or generation >= end:
            return 0.0
        return coef * min(1.0, (end - generation) / (end - start))

    def mark_teacher_weight(self, generation: int) -> float:
        """Weight of the marking teacher's loss in the update of `generation`."""
        return self._faded(self.mark_teacher_coef, self.mark_teacher_fade_start, self.mark_teacher_fade_end, generation)

    def carry_teacher_weight(self, generation: int) -> float:
        """Weight of the loss of the ball carrier's coach in the update of `generation`."""
        return self._faded(self.carry_teacher_coef, self.carry_teacher_fade_start, self.carry_teacher_fade_end, generation)

    def move_logstd_ceiling(self, generation: int) -> float:
        """Ceiling of the throttle and steer log standard deviations after the update of `generation`."""
        if self.move_anneal_end == 0 or generation <= self.move_anneal_start:
            return self.logstd_max
        if generation >= self.move_anneal_end:
            return self.move_logstd_end
        share = (generation - self.move_anneal_start) / (self.move_anneal_end - self.move_anneal_start)
        return self.logstd_max + share * (self.move_logstd_end - self.logstd_max)

    def __post_init__(self) -> None:
        if self.policy_head not in ("gaussian4", "hybrid5", "hybrid7"):
            raise ValueError(
                f"policy_head must be 'gaussian4', 'hybrid5' or 'hybrid7', got {self.policy_head!r}"
            )
        for name, heads in (("mark_teacher", ("hybrid5", "hybrid7")), ("carry_teacher", ("hybrid7",))):
            coef, start, end = (getattr(self, f"{name}_{field}") for field in ("coef", "fade_start", "fade_end"))
            if not (math.isfinite(coef) and coef >= 0.0):
                raise ValueError(f"{name}_coef must be finite and >= 0, got {coef}")
            if coef > 0.0 and not 0 <= start < end:
                raise ValueError(f"{name} needs 0 <= fade_start < fade_end, got {start} and {end}")
            if coef > 0.0 and self.policy_head not in heads:
                raise ValueError(f"{name}_coef > 0 needs a policy head in {heads}, got {self.policy_head!r}")
        if self.move_anneal_end != 0:
            if not 0 <= self.move_anneal_start < self.move_anneal_end:
                raise ValueError(
                    f"move_anneal needs 0 <= start < end, got {self.move_anneal_start} and {self.move_anneal_end}"
                )
            if not self.logstd_min <= self.move_logstd_end <= self.logstd_max:
                raise ValueError(
                    f"move_logstd_end must lie in [logstd_min, logstd_max] = [{self.logstd_min}, {self.logstd_max}], "
                    f"got {self.move_logstd_end}"
                )
        if not (math.isfinite(self.throttle_gain) and self.throttle_gain >= 1.0):
            raise ValueError(f"throttle_gain must be finite and >= 1, got {self.throttle_gain}")
        if self.throttle_gain != 1.0 and self.policy_head not in ("hybrid5", "hybrid7"):
            raise ValueError(f"throttle_gain other than 1 requires policy_head 'hybrid5' or 'hybrid7', got {self.policy_head!r}")
        if not (math.isfinite(self.logstd_min) and math.isfinite(self.logstd_max) and self.logstd_min < self.logstd_max):
            raise ValueError(
                f"logstd_min and logstd_max must be finite with logstd_min < logstd_max, "
                f"got {self.logstd_min} and {self.logstd_max}"
            )
        if not (0.0 <= self.fire_prob_floor < 0.5):
            raise ValueError(f"fire_prob_floor must be in [0, 0.5), got {self.fire_prob_floor}")
        if not (math.isfinite(self.fire_logit_bound) and self.fire_logit_bound > 0.0):
            raise ValueError(f"fire_logit_bound must be finite and > 0, got {self.fire_logit_bound}")
        if self.fire_entropy not in ("joint", "separate"):
            raise ValueError(f"fire_entropy must be 'joint' or 'separate', got {self.fire_entropy!r}")
        if not (math.isfinite(self.fire_ent_coef) and self.fire_ent_coef >= 0.0):
            raise ValueError(f"fire_ent_coef must be finite and >= 0, got {self.fire_ent_coef}")
        if not (math.isfinite(self.target_ent_coef) and self.target_ent_coef >= 0.0):
            raise ValueError(f"target_ent_coef must be finite and >= 0, got {self.target_ent_coef}")
        if self.target_ent_coef != 0.0 and self.policy_head != "hybrid7":
            raise ValueError(
                f"target_ent_coef must be 0 unless policy_head is 'hybrid7', got {self.target_ent_coef} with {self.policy_head!r}"
            )
        if self.fire_entropy == "separate" and self.policy_head not in ("hybrid5", "hybrid7"):
            raise ValueError(
                f"fire_entropy 'separate' requires policy_head 'hybrid5' or 'hybrid7', got {self.policy_head!r}"
            )
        if self.policy_head == "hybrid7" and self.fire_entropy != "separate":
            raise ValueError("policy_head 'hybrid7' requires fire_entropy='separate'")
        if self.fire_entropy == "joint" and self.fire_ent_coef != 0.0:
            raise ValueError(f"fire_ent_coef must be 0 with fire_entropy 'joint', got {self.fire_ent_coef}")
        if not isinstance(self.mask_noop_special, bool):
            raise ValueError(f"mask_noop_special must be a bool, got {self.mask_noop_special!r}")
        if self.mask_noop_special and (
            self.policy_head not in ("hybrid5", "hybrid7")
            or self.fire_entropy != "separate"
            or self.fire_ent_coef != 0.0
        ):
            raise ValueError(
                "mask_noop_special needs policy_head 'hybrid5' or 'hybrid7' with fire_entropy 'separate' and "
                f"fire_ent_coef 0, got {self.policy_head!r}, {self.fire_entropy!r}, {self.fire_ent_coef}"
            )
        if self.policy_head in ("hybrid5", "hybrid7"):
            # The head starts at the gaussian4 kick and special fire rates; refuse a floor / bound pair that cannot.
            _initial_fire_logit(
                _gaussian4_fire_rate(0.35, -0.35), self.fire_prob_floor, self.fire_logit_bound, "kick"
            )
            _initial_fire_logit(
                _gaussian4_fire_rate(0.5, -0.8), self.fire_prob_floor, self.fire_logit_bound, "special"
            )


@dataclass(frozen=True)
class EnvConfig:
    """Master configuration container for `FootballParallelEnv`."""

    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    mechanics: MechanicsConfig = field(default_factory=MechanicsConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    formations: FormationConfig = field(default_factory=FormationConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    ppo: PPOHyperparams = field(default_factory=PPOHyperparams)


DEFAULT_CONFIG = EnvConfig()

# Module-level convenience constants matching DEFAULT_CONFIG
FIELD_WIDTH: float = DEFAULT_CONFIG.physics.field_width
FIELD_HEIGHT: float = DEFAULT_CONFIG.physics.field_height
GOAL_Y_MIN: float = DEFAULT_CONFIG.physics.goal_y_min
GOAL_Y_MAX: float = DEFAULT_CONFIG.physics.goal_y_max
KEEPER_BOX_RADIUS: float = DEFAULT_CONFIG.physics.keeper_box_radius
PLAYER_RADIUS: float = DEFAULT_CONFIG.physics.player_radius
BALL_RADIUS: float = DEFAULT_CONFIG.physics.ball_radius
PHYSICS_DT: float = DEFAULT_CONFIG.physics.dt
FRAME_SKIP: int = DEFAULT_CONFIG.physics.frame_skip
MAX_RL_STEPS: int = DEFAULT_CONFIG.physics.max_rl_steps
OBS_DIM: int = DEFAULT_CONFIG.vision.obs_dim
ACTION_DIM: int = DEFAULT_CONFIG.vision.action_dim
CENTRAL_STATE_DIM: int = 54
CRITIC_STATE_DIM: int = OBS_DIM + CENTRAL_STATE_DIM  # 136 dims (82 + 54)


if __name__ == "__main__":
    print("Loaded 6v6 MARL Football Configuration:")
    print(f"  Field Dimensions : {FIELD_WIDTH} x {FIELD_HEIGHT}")
    print(f"  Physics / RL Rate: {DEFAULT_CONFIG.physics.physics_hz} Hz / {DEFAULT_CONFIG.physics.rl_hz} Hz (frame_skip={FRAME_SKIP})")
    print(f"  Episode Steps    : {MAX_RL_STEPS} RL steps ({DEFAULT_CONFIG.physics.max_physics_frames} physics frames)")
    print(f"  Observation Space: shape=({OBS_DIM},), Action Space: shape=({ACTION_DIM},)")
