"""Multi-Agent PPO with Per-Team Role Parameter Sharing (Red Team vs. Blue Team) for 6v6 MARL Football."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import fields, replace
from datetime import datetime
import os
import subprocess
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim

from football_rl.archive import (
    archive_batch,
    list_archived_batches,
    load_archived_batch,
    print_active_status,
    reset_active_batch,
    resume_num_envs_warning,
)
from football_rl.coevolution import COEVO_WINDOW_MATCHES, CoevolutionMixin
from football_rl.config import ACTION_DIM, ALL_AGENTS, CENTRAL_STATE_DIM, DEFAULT_CONFIG, EnvConfig, OBS_DIM
from football_rl.config_overrides import parse_config_overrides
from football_rl.env import FootballParallelEnv
from football_rl.opponent_pool import (
    DEFAULT_POOL_SIZE,
    FrozenSeatBatch,
    POOL_TEAM_PREFIX,
    list_pool_generations,
    pool_generator,
    pool_schedule,
    validate_pool_settings,
)
from football_rl.policy import (
    ActorCritic,
    FIRE_HEADS,
    HYBRID7_ACTION_DIM,
    HYBRID_ACTION_DIM,
    _hybrid7_sample_and_log_prob,
    _hybrid_log_prob,
    central_state_dim_of_weights,
    kick_targets,
    policy_head_of_weights,
    to_env_actions,
    validate_hybrid7_env_config,
)
from football_rl.ppo_update import PPOUpdateMixin
from football_rl.returns import gae_advantages
from football_rl.trainer_checkpoints import CheckpointMixin
from football_rl.vec_env import make_vec_football_env


def uniform_env_index(seed: int, generation: int, num_envs: int) -> int:
    """Environment whose match is exported as the unbiased replay of `generation`.

    Drawn from a generator seeded with `seed + generation` before the rollout, so it is independent of
    how the matches turn out and reproducible across resumes.
    """
    return int(np.random.default_rng(int(seed) + int(generation)).integers(int(num_envs)))


REPLAY_KINDS = ("both", "uniform", "best")


def validate_replay_settings(replay_every: Any, replay_kind: Any) -> Tuple[int, str]:
    """Validate `--replay-every` (integer >= 1) and `--replay-kind` (`both`, `uniform`, `best`)."""
    if isinstance(replay_every, bool) or not isinstance(replay_every, int) or replay_every < 1:
        raise ValueError(f"--replay-every / replay_every must be an integer >= 1, got {replay_every!r}")
    if not isinstance(replay_kind, str) or replay_kind not in REPLAY_KINDS:
        raise ValueError(f"--replay-kind / replay_kind must be one of {REPLAY_KINDS}, got {replay_kind!r}")
    return int(replay_every), replay_kind


def validate_pool_head(pool_envs: int, policy_head: str) -> None:
    """Raise ValueError for an opponent pool with hybrid7: frozen pool seats lack aim/target heads."""
    if pool_envs > 0 and policy_head == "hybrid7":
        raise ValueError(
            f"pool_envs > 0 is not available with policy_head {policy_head!r}: frozen pool seats have no aim/target head"
        )


def validate_bot_settings(
    bot_envs: Any, num_envs: int, separate_teams: bool = True, pool_envs: int = 0
) -> None:
    """Raise ValueError unless `bot_envs` is 0 or an even number with 2 <= N <= num_envs - 2.

    Bot envs (one team played by the scripted bot) need separate teams and no opponent pool.
    """
    if isinstance(bot_envs, bool) or not isinstance(bot_envs, int):
        raise ValueError(f"bot_envs must be an integer, got {bot_envs!r}")
    if bot_envs == 0:
        return
    if bot_envs < 0 or bot_envs % 2 != 0 or bot_envs > num_envs - 2:
        raise ValueError(
            f"bot_envs must be 0 or an even number from 2 to num_envs - 2 ({num_envs - 2}), got {bot_envs}"
        )
    if not separate_teams:
        raise ValueError("bot_envs > 0 needs separate teams; a shared-team run has no learning side opposite the bot")
    if pool_envs > 0:
        raise ValueError("bot_envs > 0 is not supported with pool_envs > 0; the bot is not an opponent-pool member")


def validate_combo_bot_envs(combo_bot_envs: Any, bot_envs: int) -> None:
    """Raise ValueError unless `combo_bot_envs` is an even number from 0 to `bot_envs`."""
    if isinstance(combo_bot_envs, bool) or not isinstance(combo_bot_envs, int):
        raise ValueError(f"combo_bot_envs must be an integer, got {combo_bot_envs!r}")
    if combo_bot_envs < 0 or combo_bot_envs % 2 != 0 or combo_bot_envs > bot_envs:
        raise ValueError(f"combo_bot_envs must be an even number from 0 to bot_envs ({bot_envs}), got {combo_bot_envs}")


def validate_keeper_bot_envs(keeper_bot_envs: Any, bot_envs: int) -> None:
    """Raise ValueError unless `keeper_bot_envs` is an even number from 0 to `bot_envs`."""
    if isinstance(keeper_bot_envs, bool) or not isinstance(keeper_bot_envs, int):
        raise ValueError(f"keeper_bot_envs must be an integer, got {keeper_bot_envs!r}")
    if keeper_bot_envs < 0 or keeper_bot_envs % 2 != 0 or keeper_bot_envs > bot_envs:
        raise ValueError(f"keeper_bot_envs must be an even number from 0 to bot_envs ({bot_envs}), got {keeper_bot_envs}")


def validate_drill_bot_envs(drill_bot_envs: Any, bot_envs: int, combo_bot_envs: int, keeper_bot_envs: int) -> None:
    """Raise ValueError unless `drill_bot_envs` is an even number that fits into `bot_envs` beside the combining-bot envs.

    Drills cannot be combined with keeper-only envs: both take the last bot envs.
    """
    if isinstance(drill_bot_envs, bool) or not isinstance(drill_bot_envs, int):
        raise ValueError(f"drill_bot_envs must be an integer, got {drill_bot_envs!r}")
    if drill_bot_envs < 0 or drill_bot_envs % 2 != 0 or drill_bot_envs + combo_bot_envs > bot_envs:
        raise ValueError(
            f"drill_bot_envs must be an even number from 0 to bot_envs - combo_bot_envs ({bot_envs - combo_bot_envs}), "
            f"got {drill_bot_envs}"
        )
    if drill_bot_envs and keeper_bot_envs:
        raise ValueError("drill_bot_envs > 0 is not supported with keeper_bot_envs > 0")


def validate_bot_start_gen(bot_start_gen: Any, bot_envs: int, rollout_steps: int, max_rl_steps: int) -> None:
    """Raise ValueError unless `bot_start_gen` is 1, or an integer N > 1 in a run with bot envs whose generations are
    whole matches.

    The bot envs play self-play through generation N - 1 and the scripted bot from generation N on. The switch happens
    between generations, so every env must start a match there: matches last `max_rl_steps` decisions and start
    together, so a generation of `rollout_steps` decisions must be a positive whole number of them.
    """
    if isinstance(bot_start_gen, bool) or not isinstance(bot_start_gen, int):
        raise ValueError(f"bot_start_gen must be an integer, got {bot_start_gen!r}")
    if bot_start_gen < 1:
        raise ValueError(f"bot_start_gen must be >= 1, got {bot_start_gen}")
    if bot_start_gen == 1:
        return
    if bot_envs == 0:
        raise ValueError(f"bot_start_gen={bot_start_gen} needs bot_envs > 0; a run without bot envs has no bots to start")
    if rollout_steps < 1 or rollout_steps % max_rl_steps != 0:
        raise ValueError(
            f"bot_start_gen={bot_start_gen} needs generations of whole matches, so the bots join at a match start; "
            f"rollout_steps={rollout_steps} is not a positive multiple of the match length {max_rl_steps}"
        )


def bot_env_teams(num_envs: int, bot_envs: int) -> Dict[int, int]:
    """Bot team (0 = A, 1 = B) of each bot env: the last `bot_envs` envs, team B first, then A, alternating upward."""
    return {num_envs - bot_envs + k: 1 - k % 2 for k in range(bot_envs)}


def tag_bot_replay(path: str) -> str:
    """Rename the uniform replay `path` of a bot env from `..._uniform_<time>.json` to `..._uniform_bot_<time>.json`; return the new path."""
    directory, name = os.path.split(path)
    tagged = name.replace("_uniform_", "_uniform_bot_", 1)
    if tagged == name:
        raise ValueError(f"not a uniform replay file name: {name!r}")
    new_path = os.path.join(directory, tagged)
    os.replace(path, new_path)
    return new_path


def _run_git(args: Sequence[str]) -> Optional[str]:
    """Run ``git <args>`` in the package directory; return stdout, or None when git is unavailable or fails."""
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def current_git_commit() -> str:
    """Short HEAD hash of the package checkout, suffixed ``-dirty`` when the tree has changes; ``unknown`` without git."""
    rev = _run_git(["rev-parse", "--short", "HEAD"])
    if rev is None or not rev.strip():
        return "unknown"
    status = _run_git(["status", "--porcelain"])
    if status is None:
        return "unknown"
    return rev.strip() + ("-dirty" if status.strip() else "")


class ParameterSharingPPOTrainer(PPOUpdateMixin, CheckpointMixin, CoevolutionMixin):
    """MARL PPO trainer with independent Red (`TEAM_A`) vs. Blue (`TEAM_B`) role policies by default.

    - Red Team (`TEAM_A`, indices 0..5): `blue_keeper_policy` ([0]) + `blue_field_policy` ([1..5])
    - Blue Team (`TEAM_B`, indices 6..11): `red_keeper_policy` ([6]) + `red_field_policy` ([7..11])
    If `separate_teams=False`, both teams share `blue_field_policy` and `blue_keeper_policy`.
    """

    def __init__(
        self,
        config: EnvConfig = DEFAULT_CONFIG,
        num_envs: int = 1,
        rollout_steps: int = 2700,
        device: str = "cpu",
        checkpoint_dir: str = "checkpoints",
        seed: int = 42,
        separate_teams: bool = True,
        save_best_only: bool = False,
        write_root_summary: bool = False,
        config_overrides: Optional[Dict[str, Any]] = None,
        accept_config_change: bool = False,
        pool_envs: int = 0,
        pool_size: int = DEFAULT_POOL_SIZE,
        replay_every: int = 1,
        replay_kind: str = "both",
        bot_envs: int = 0,
        bot_start_gen: int = 1,
        combo_bot_envs: int = 0,
        keeper_bot_envs: int = 0,
        drill_bot_envs: int = 0,
    ) -> None:
        validate_pool_settings(
            int(pool_envs), int(pool_size), int(num_envs), separate_teams, int(seed)
        )
        validate_pool_head(int(pool_envs), config.ppo.policy_head)
        validate_bot_settings(bot_envs, int(num_envs), separate_teams, int(pool_envs))
        validate_bot_start_gen(bot_start_gen, int(bot_envs), int(rollout_steps), config.physics.max_rl_steps)
        validate_combo_bot_envs(combo_bot_envs, int(bot_envs))
        validate_keeper_bot_envs(keeper_bot_envs, int(bot_envs))
        validate_drill_bot_envs(drill_bot_envs, int(bot_envs), int(combo_bot_envs), int(keeper_bot_envs))
        if config.ppo.policy_head == "hybrid7":
            validate_hybrid7_env_config(config)
        self.replay_every, self.replay_kind = validate_replay_settings(replay_every, replay_kind)
        self._export_replays_active: bool = True
        self._uniform_capture_active: bool = False
        self._forced_replay_generation: Optional[int] = None
        self.cfg = config
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.device = torch.device(device)
        self.inference_device = torch.device("cpu") if self.device.type == "cuda" else self.device
        self.checkpoint_dir = checkpoint_dir
        self.seed = seed
        self.separate_teams = separate_teams
        self.write_root_summary = write_root_summary
        self.config_overrides: Dict[str, Any] = dict(sorted((config_overrides or {}).items()))
        self.accept_config_change = bool(accept_config_change)
        self.pool_envs = int(pool_envs)
        self.pool_size = int(pool_size)
        # Envs whose one team the scripted bot plays (env index -> bot team) and the critic's central-state width: the
        # environment's columns plus, with bot envs, one flag column that is 1 on the learning team's rows of those envs.
        # `bot_envs` and the layout below are the configured ones at every generation; the bots play only from generation
        # `bot_start_gen` on (`_bots_active`), and before that the bot envs are self-play envs.
        self.bot_envs = int(bot_envs)
        self.bot_start_gen = int(bot_start_gen)
        # The last `drill_bot_envs` bot envs are series of defending drills (`MatchRulesMixin._setup_attack_drill`).
        self.drill_bot_envs = int(drill_bot_envs)
        # The `combo_bot_envs` bot envs before them play `baselines.combining_actions`, the others `scripted_actions`.
        self.combo_bot_envs = int(combo_bot_envs)
        # In the last `keeper_bot_envs` bot envs only the learning team's keeper is trained: they are shot-stopping
        # practice that leaves the field networks' mix of self-play and bot matches as it is.
        self.keeper_bot_envs = int(keeper_bot_envs)
        self._bots_active: bool = False
        self._bot_teams: Dict[int, int] = bot_env_teams(int(num_envs), self.bot_envs)
        self.central_dim: int = CENTRAL_STATE_DIM + (1 if self.bot_envs > 0 else 0)
        # Frozen pool members of the generation being played, keyed by (member generation, team) -> (keeper, field).
        self._pool_members: Dict[Tuple[int, str], Tuple[ActorCritic, ActorCritic]] = {}
        self._pool_skipped: set = set()
        self.git_commit: str = current_git_commit()
        self.policy_head: str = self.cfg.ppo.policy_head
        self.policy_action_dim: int = {
            "hybrid5": HYBRID_ACTION_DIM,
            "hybrid7": HYBRID7_ACTION_DIM,
        }.get(self.policy_head, ACTION_DIM)
        self.save_best_only = save_best_only or self.cfg.replay.save_best_only
        if self.save_best_only != self.cfg.replay.save_best_only:
            self.cfg = replace(
                self.cfg,
                replay=replace(self.cfg.replay, save_best_only=self.save_best_only),
            )

        # Cumulative training & match tracking across resumed sessions
        self.current_generation: int = 0
        self.total_env_steps: int = 0
        self.match_history: List[Dict[str, Any]] = []
        self.generation_history: List[Dict[str, Any]] = []
        self._history_backup_checked: bool = False
        self.recent_match_scores: Deque[Tuple[int, int]] = deque(maxlen=COEVO_WINDOW_MATCHES)
        self.next_match_id: int = self._get_max_saved_match_id() + 1

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Instantiate vectorized environments (SubprocVecFootballEnv for num_envs > 1, DummyVecFootballEnv for 1)
        self.vec_env = make_vec_football_env(config=self.cfg, num_envs=num_envs)
        self.envs: List[FootballParallelEnv] = getattr(self.vec_env, "envs", [])

        # Role & Team index masks across the 12 agents:
        # Storage names: `blue_*` identifiers and checkpoint files hold team A (rendered red);
        # `red_*` hold team B (rendered blue). Kept for checkpoint compatibility.
        self.blue_keeper_indices = [0]                    # a_keeper
        self.blue_field_indices = [1, 2, 3, 4, 5]         # a_def_1, a_def_2, a_mid_1, a_mid_2, a_atk_1
        self.red_keeper_indices = [6]                     # b_keeper
        self.red_field_indices = [7, 8, 9, 10, 11]        # b_def_1, b_def_2, b_mid_1, b_mid_2, b_atk_1

        self.keeper_indices = [0, 6]
        self.field_indices = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]

        if self.cfg.ppo.mark_teacher_coef and not self.cfg.mechanics.obs_mark_cue:
            raise ValueError("ppo.mark_teacher_coef > 0 needs mechanics.obs_mark_cue=true: the teacher runs to the spot the cue shows")
        self._build_networks()

        # Seats of the bot team of each bot env (never trained on) and of the other, learning team (the bot-match
        # source of the update and the rows whose critic flag is 1).
        self._bot_seats = np.zeros((num_envs, len(ALL_AGENTS)), dtype=bool)
        self._bot_learning = np.zeros((num_envs, len(ALL_AGENTS)), dtype=bool)
        for env_i, team in self._bot_teams.items():
            self._bot_seats[env_i, 6 * team:6 * team + 6] = True
            self._bot_learning[env_i, 6 * (1 - team):6 * (1 - team) + 6] = True
        # Critic flag while the bots play: 1 in a bot match and 2 in a drill, whose future is another attack of the bot.
        self._bot_flag = self._bot_learning.astype(np.float32)
        self._bot_flag[num_envs - self.drill_bot_envs:] *= 2.0
        # Seats without a learning row while the bots play: the bot teams and the field players of the keeper-only envs.
        self._untrained_seats = self._bot_seats.copy()
        keeper_only = slice(num_envs - self.keeper_bot_envs, num_envs)
        self._untrained_seats[keeper_only] = True
        for keeper_seat in (0, 6):
            self._untrained_seats[keeper_only, keeper_seat] = self._bot_seats[keeper_only, keeper_seat]

        # Initialize environments and store current observations and centralized states
        self.num_agents: int = len(ALL_AGENTS)
        self.current_obs = np.zeros((num_envs, self.num_agents, OBS_DIM), dtype=np.float32)
        self.current_central_state = np.zeros(
            (num_envs, self.num_agents, self.central_dim), dtype=np.float32
        )
        self._sync_bot_layout(self.current_generation + 1)
        self._reset_all_envs(initial=True)

    def _sync_bot_layout(self, generation: int) -> None:
        """Play the bot envs as bot envs if `generation` >= `bot_start_gen`, else as self-play envs.

        Called only between generations, which are match boundaries (`validate_bot_start_gen`). Switching sets the envs'
        scripted teams and the critic's flag column; a call that changes nothing sends nothing to the envs.
        """
        active = self.bot_envs > 0 and generation >= self.bot_start_gen
        if active == self._bots_active:
            return
        self._bots_active = active
        self.vec_env.set_scripted_teams(
            [self._bot_teams.get(env_i) if active else None for env_i in range(self.num_envs)],
            [self._bot_name(env_i) for env_i in range(self.num_envs)],
        )
        self.current_central_state[..., CENTRAL_STATE_DIM] = self._bot_flag if active else 0.0

    def _bot_name(self, env_i: int) -> str:
        first_drill = self.num_envs - self.drill_bot_envs
        if env_i >= first_drill:
            return "attack_drill"
        return "combining" if env_i >= first_drill - self.combo_bot_envs else "scripted"

    def _clamp_exploration(self, policies: List[ActorCritic], generation: int) -> None:
        """Clamp the log standard deviations in place; throttle and steer to the ceiling of `generation`."""
        ppo = self.cfg.ppo
        for pol in policies:
            logstd = pol.actor_logstd.data
            torch.clamp_(logstd, ppo.logstd_min, ppo.logstd_max)
            if ppo.move_anneal_end:
                torch.clamp_(logstd[:, :2], max=ppo.move_logstd_ceiling(generation))

    def _build_networks(self) -> None:
        """Create the role policies, their optimizers and the CPU rollout copies, at the current critic width."""
        # Red Team (TEAM_A) Policies (on self.device, e.g. CUDA)
        self.blue_field_policy = self._new_policy(self.device)
        self.blue_keeper_policy = self._new_policy(self.device)

        self.blue_field_optimizer = optim.Adam(
            self.blue_field_policy.parameters(), lr=self.cfg.ppo.learning_rate, eps=1e-5
        )
        self.blue_keeper_optimizer = optim.Adam(
            self.blue_keeper_policy.parameters(), lr=self.cfg.ppo.learning_rate, eps=1e-5
        )

        # Blue Team (TEAM_B) Policies (independent weights & optimizers when separate_teams=True)
        if self.separate_teams:
            self.red_field_policy = self._new_policy(self.device)
            self.red_keeper_policy = self._new_policy(self.device)
            self.red_field_optimizer = optim.Adam(
                self.red_field_policy.parameters(), lr=self.cfg.ppo.learning_rate, eps=1e-5
            )
            self.red_keeper_optimizer = optim.Adam(
                self.red_keeper_policy.parameters(), lr=self.cfg.ppo.learning_rate, eps=1e-5
            )
        else:
            self.red_field_policy = self.blue_field_policy
            self.red_keeper_policy = self.blue_keeper_policy
            self.red_field_optimizer = self.blue_field_optimizer
            self.red_keeper_optimizer = self.blue_keeper_optimizer

        # CPU shadow policies for fast rollout inference (when device == 'cuda')
        if self.device.type == "cuda":
            self.cpu_blue_field_policy = self._new_policy(self.inference_device)
            self.cpu_blue_keeper_policy = self._new_policy(self.inference_device)
            if self.separate_teams:
                self.cpu_red_field_policy = self._new_policy(self.inference_device)
                self.cpu_red_keeper_policy = self._new_policy(self.inference_device)
            else:
                self.cpu_red_field_policy = self.cpu_blue_field_policy
                self.cpu_red_keeper_policy = self.cpu_blue_keeper_policy
            self._sync_cpu_policies()
        else:
            self.cpu_blue_field_policy = self.blue_field_policy
            self.cpu_blue_keeper_policy = self.blue_keeper_policy
            self.cpu_red_field_policy = self.red_field_policy
            self.cpu_red_keeper_policy = self.red_keeper_policy

    def _new_policy(self, device: torch.device) -> ActorCritic:
        """A freshly initialised role network with the configured policy head."""
        ppo = self.cfg.ppo
        return ActorCritic(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_dims=ppo.hidden_dims,
            central_state_dim=self.central_dim,
            policy_head=ppo.policy_head,
            fire_prob_floor=ppo.fire_prob_floor,
            fire_logit_bound=ppo.fire_logit_bound,
            obs_tackle_clearance_fix=self.cfg.mechanics.obs_tackle_clearance_fix,
            obs_mark_cue=self.cfg.mechanics.obs_mark_cue,
            obs_pass_cue=self.cfg.mechanics.obs_pass_cue,
            throttle_gain=ppo.throttle_gain,
        ).to(device)

    def _sync_cpu_policies(self) -> None:
        """Synchronize training weights from CUDA to the CPU rollout inference policies."""
        if self.device.type != "cuda":
            return
        self.cpu_blue_field_policy.load_state_dict(self.blue_field_policy.state_dict())
        self.cpu_blue_keeper_policy.load_state_dict(self.blue_keeper_policy.state_dict())
        if self.separate_teams:
            self.cpu_red_field_policy.load_state_dict(self.red_field_policy.state_dict())
            self.cpu_red_keeper_policy.load_state_dict(self.red_keeper_policy.state_dict())

    def _get_max_saved_match_id(self) -> int:
        """Scan match_history and replay directory to determine the highest existing match ID."""
        max_id = len(self.match_history)
        for m in self.match_history:
            mid = m.get("match_id", 0)
            if isinstance(mid, int) and mid > max_id:
                max_id = mid

        rep_dir = getattr(self.cfg.replay, "save_dir", getattr(self.cfg.replay, "replay_dir", "replays"))
        if os.path.exists(rep_dir):
            for fname in os.listdir(rep_dir):
                if fname.startswith("match_") and fname.endswith(".json"):
                    parts = fname.split("_")
                    if len(parts) >= 3 and parts[1].isdigit() and parts[2].startswith("gen"):
                        fid = int(parts[1])
                        if fid > max_id:
                            max_id = fid
        return max_id

    def _allocate_match_id(self) -> int:
        mid = max(self.next_match_id, self._get_max_saved_match_id() + 1)
        self.next_match_id = mid + 1
        return mid

    def _reset_all_envs(self, initial: bool = False) -> None:
        """Reset all parallel environments with sequential match IDs."""
        target_gen = self.current_generation + 1
        seeds = [
            (self.seed + self.current_generation * 100 + env_i) if initial else None
            for env_i in range(self.num_envs)
        ]
        options_list = [
            {"generation": target_gen, "match_id": self._allocate_match_id()}
            for _ in range(self.num_envs)
        ]
        obs_batch, central_batch = self.vec_env.reset_array(
            seeds=seeds, options_list=options_list
        )
        self.current_obs[:] = obs_batch
        self.current_central_state[..., :CENTRAL_STATE_DIM] = central_batch
        if self.central_dim > CENTRAL_STATE_DIM:
            self.current_central_state[..., CENTRAL_STATE_DIM] = self._bot_flag if self._bots_active else 0.0
        # Pool assignment of the match each environment is playing (None: no frozen seat so far in that match).
        self._pool_match_tags: List[Optional[Dict[str, Any]]] = [None] * self.num_envs

    def _rollout_groups(self) -> List[Tuple[List[int], ActorCritic]]:
        """`(agent indices, CPU policy)` groups in the order their random draws are made."""
        if not self.separate_teams:
            return [
                (self.keeper_indices, self.cpu_blue_keeper_policy),
                (self.field_indices, self.cpu_blue_field_policy),
            ]
        return [
            (self.blue_keeper_indices, self.cpu_blue_keeper_policy),
            (self.blue_field_indices, self.cpu_blue_field_policy),
            (self.red_keeper_indices, self.cpu_red_keeper_policy),
            (self.red_field_indices, self.cpu_red_field_policy),
        ]

    @torch.no_grad()
    def _select_actions(
        self,
        obs_batch: np.ndarray,
        central_batch: Optional[np.ndarray] = None,
        deterministic: bool = False,
        with_means: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Query Red and Blue role policies for `(num_envs, len(ALL_AGENTS), OBS_DIM)` observations.

        Returns `(actions, logprobs, values)`; with `with_means` the policy mean actions are appended.
        Each role group is one forward pass and one random draw, taken in agent order; under a hybrid head the groups'
        forward passes are followed by one draw for all groups together.
        """
        n = self.num_envs
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.inference_device)
        cen_t = (
            torch.as_tensor(central_batch, dtype=torch.float32, device=self.inference_device)
            if central_batch is not None
            else None
        )
        outputs: List[Tuple[List[int], Tuple[torch.Tensor, ...]]] = []
        hybrid = self.policy_head in FIRE_HEADS
        pending: List[Tuple[List[int], ActorCritic, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
        for indices, policy in self._rollout_groups():
            rows = slice(indices[0], indices[-1] + 1) if indices[-1] - indices[0] + 1 == len(indices) else indices
            # Contiguous rows: the CPU matmul's summation order depends on the input row stride.
            g_obs = obs_t[:, rows, :].reshape(-1, OBS_DIM).contiguous()
            g_cen = cen_t[:, rows, :].reshape(-1, self.central_dim) if cen_t is not None else None
            if hybrid:
                z, value = policy.hybrid_logits_and_value(g_obs, central_state=g_cen)
                aux = g_obs if policy.kick_target else None
                pending.append((indices, policy, z, value, aux))
                continue
            outputs.append(
                (
                    indices,
                    policy.sample_action_and_value(
                        g_obs, central_state=g_cen, deterministic=deterministic, return_mean=with_means
                    ),
                )
            )
        if hybrid:
            outputs = self._sample_hybrid_groups(pending, deterministic, with_means)

        covers_agents_in_order = [i for indices, _ in outputs for i in indices] == list(range(self.num_agents))
        results: List[np.ndarray] = []
        for field in range(4 if with_means else 3):
            # Actions have the policy's width; the means are env-space (ACTION_DIM wide).
            per_agent_dim = self.policy_action_dim if field == 0 else ACTION_DIM if field == 3 else None
            if covers_agents_in_order:
                parts = [
                    out[field].view(n, len(indices), per_agent_dim)
                    if per_agent_dim
                    else out[field].view(n, len(indices))
                    for indices, out in outputs
                ]
                results.append(torch.cat(parts, dim=1).numpy())
            else:
                shape = (n, self.num_agents, per_agent_dim) if per_agent_dim else (n, self.num_agents)
                merged = torch.zeros(shape, dtype=torch.float32, device=self.inference_device)
                for indices, out in outputs:
                    merged[:, indices] = out[field].view(n, len(indices), *shape[2:])
                results.append(merged.numpy())
        return tuple(results)

    @torch.no_grad()
    def _sample_hybrid_groups(
        self,
        pending: List[Tuple[List[int], ActorCritic, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        deterministic: bool,
        with_means: bool,
    ) -> List[Tuple[List[int], Tuple[torch.Tensor, ...]]]:
        """Sample hybrid5 or hybrid7 actions for all role groups at once from their output logits.

        The fire probabilities, one Gaussian draw, one Bernoulli draw and the log-probabilities are computed on the
        rows of every group stacked in group order, each row with its own policy's `actor_logstd`. Under hybrid7 one
        kick-target draw follows the Bernoulli draw, masked by `kick_targets` of each row's observation. The results
        are split back per group as `(action, log_prob, value[, env-space mean])`.
        """
        first = pending[0][1]
        counts = [z.shape[0] for _, _, z, _, _ in pending]
        z = torch.cat([z for _, _, z, _, _ in pending])
        logstd = torch.cat(
            [pol.actor_logstd.expand(c, first.n_gauss) for (_, pol, _, _, _), c in zip(pending, counts)]
        )
        mean3, p = first._hybrid_split(z)
        if first.kick_target:
            obs_all = torch.cat([aux for _, _, _, _, aux in pending])
            ready, valid, _ = kick_targets(obs_all)
            action, log_prob = _hybrid7_sample_and_log_prob(
                mean3, logstd, p, z[..., 6:], ready, valid, deterministic=deterministic
            )
        else:
            if deterministic:
                action = first._hybrid_mode_action(mean3, p[..., 0], p[..., 1])
            else:
                action = torch.cat([torch.normal(mean3, torch.exp(logstd)), torch.bernoulli(p)], dim=-1)
            log_prob = _hybrid_log_prob(mean3, logstd, p, action)
        env_mean = first._hybrid_env_mean(mean3, p[..., 0], p[..., 1]) if with_means else None
        outputs: List[Tuple[List[int], Tuple[torch.Tensor, ...]]] = []
        start = 0
        for (indices, _, _, value, _), count in zip(pending, counts):
            part = slice(start, start + count)
            fields: Tuple[torch.Tensor, ...] = (action[part], log_prob[part], value)
            if env_mean is not None:
                fields = fields + (env_mean[part],)
            outputs.append((indices, fields))
            start += count
        return outputs

    @torch.no_grad()
    def _compute_values(
        self, obs_batch: np.ndarray, central_batch: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute critic values for observations and centralized states."""
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.inference_device)
        cen_t = (
            torch.as_tensor(central_batch, dtype=torch.float32, device=self.inference_device)
            if central_batch is not None
            else None
        )
        values = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)

        if not self.separate_teams:
            k_obs = obs_t[:, self.keeper_indices, :].reshape(-1, OBS_DIM)
            k_cen = (
                cen_t[:, self.keeper_indices, :].reshape(-1, self.central_dim)
                if cen_t is not None
                else None
            )
            values[:, self.keeper_indices] = (
                self.cpu_blue_keeper_policy.get_value(k_obs, central_state=k_cen)
                .view(self.num_envs, len(self.keeper_indices))
                .cpu()
                .numpy()
            )
            f_obs = obs_t[:, self.field_indices, :].reshape(-1, OBS_DIM)
            f_cen = (
                cen_t[:, self.field_indices, :].reshape(-1, self.central_dim)
                if cen_t is not None
                else None
            )
            values[:, self.field_indices] = (
                self.cpu_blue_field_policy.get_value(f_obs, central_state=f_cen)
                .view(self.num_envs, len(self.field_indices))
                .cpu()
                .numpy()
            )
        else:
            groups = [
                (self.blue_keeper_indices, self.cpu_blue_keeper_policy),
                (self.blue_field_indices, self.cpu_blue_field_policy),
                (self.red_keeper_indices, self.cpu_red_keeper_policy),
                (self.red_field_indices, self.cpu_red_field_policy),
            ]
            for indices, policy in groups:
                cnt = len(indices)
                g_obs = obs_t[:, indices, :].reshape(-1, OBS_DIM)
                g_cen = (
                    cen_t[:, indices, :].reshape(-1, self.central_dim)
                    if cen_t is not None
                    else None
                )
                values[:, indices] = (
                    policy.get_value(g_obs, central_state=g_cen)
                    .view(self.num_envs, cnt)
                    .cpu()
                    .numpy()
                )
        return values

    def _rollout_thread_count(self) -> int:
        """Intra-op threads for rollout inference: leave a core to each environment worker.

        Idle OpenMP threads spin for a while after every operation; with more of them than spare cores they slow
        the environment workers down. Selection output does not depend on the thread count.
        """
        current = torch.get_num_threads()
        if self.num_envs <= 1:
            return current
        return max(1, min(current, (os.cpu_count() or 1) - self.num_envs - 1))

    def pool_schedule_for(self, generation: int) -> List[Dict[str, Any]]:
        """Pool schedule of `generation`: snapshots completed before it, `pool_size` newest, `pool_envs` environments."""
        if self.pool_envs <= 0:
            return []
        members = list_pool_generations(self.checkpoint_dir, generation - 1, self.pool_size)
        return pool_schedule(self.seed, generation, self.num_envs, self.pool_envs, members)

    def _load_pool_member(self, member_gen: int, team: str) -> Optional[Tuple[ActorCritic, ActorCritic]]:
        """`(keeper, field)` networks of `team` from snapshot `member_gen`, frozen and in eval mode; None when skipped.

        A snapshot whose policy head differs from the trainer's is skipped, with one printed line per generation.
        The networks are built without consuming the trainer's random streams.
        """
        key = (member_gen, team)
        if key in self._pool_members:
            return self._pool_members[key]
        if member_gen in self._pool_skipped:
            return None
        directory = os.path.join(self.checkpoint_dir, "snapshots", f"gen{member_gen:04d}")
        weights = [
            torch.load(
                os.path.join(directory, f"{POOL_TEAM_PREFIX[team]}_{role}_policy.pt"),
                map_location=self.inference_device,
                weights_only=True,
            )
            for role in ("keeper", "field")
        ]
        for w in weights:
            head = policy_head_of_weights(w)
            if head != self.policy_head:
                print(
                    f"  [Pool] Skipping snapshot gen{member_gen:04d}: its policies use the {head!r} head but the "
                    f"trainer's head is {self.policy_head!r}; environments that drew it play self-play."
                )
                self._pool_skipped.add(member_gen)
                return None
        nets: List[ActorCritic] = []
        with torch.random.fork_rng(devices=[]):
            for w in weights:
                net = self._new_policy(self.inference_device)
                self._load_adapted_weights(net, w)
                net.eval()
                net.requires_grad_(False)
                nets.append(net)
        self._pool_members[key] = (nets[0], nets[1])
        return self._pool_members[key]

    def _prepare_pool(
        self, generation: int
    ) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Optional[FrozenSeatBatch]]:
        """`(played schedule, frozen-seat mask (num_envs, 12) or None, batched frozen-seat inference or None)`.

        The frozen groups are ordered by (member generation, team, role), so the frozen draws are made in a fixed order.
        """
        self._pool_members = {}
        self._pool_skipped = set()
        played: List[Dict[str, Any]] = []
        for entry in self.pool_schedule_for(generation):
            if self._load_pool_member(entry["member_gen"], entry["frozen_team"]) is not None:
                played.append(entry)
        if not played:
            return [], None, None
        frozen = np.zeros((self.num_envs, self.num_agents), dtype=bool)
        grouped: Dict[Tuple[int, str, str], Tuple[ActorCritic, List[int], List[int]]] = {}
        for entry in played:
            team = entry["frozen_team"]
            keeper_net, field_net = self._pool_members[(entry["member_gen"], team)]
            keeper_seats = self.blue_keeper_indices if team == "A" else self.red_keeper_indices
            field_seats = self.blue_field_indices if team == "A" else self.red_field_indices
            frozen[entry["env"], keeper_seats + field_seats] = True
            for role, net, seats in (("keeper", keeper_net, keeper_seats), ("field", field_net, field_seats)):
                grouped.setdefault((entry["member_gen"], team, role), (net, seats, []))[2].append(entry["env"])
        groups = [(np.array(envs), seats, net) for _, (net, seats, envs) in sorted(grouped.items())]
        return played, frozen, FrozenSeatBatch(groups)

    def _replay_flags(self, generation: int) -> Tuple[bool, bool]:
        """Return `(write_uniform, write_regular)` for `generation` under the configured replay cap."""
        is_last_gen = self._forced_replay_generation == generation
        write_gen = (generation % self.replay_every == 0) or is_last_gen
        if not write_gen:
            return False, False
        return (
            self.replay_kind in ("both", "uniform"),
            self.replay_kind in ("both", "best"),
        )

    def _sync_export_replays(self, enabled: bool) -> None:
        """Update worker replay export/deferral gating only when the flag changes."""
        if enabled != self._export_replays_active:
            self.vec_env.set_export_replays(enabled)
            self._export_replays_active = enabled

    def collect_rollouts(self, active_generation: int) -> Dict[str, Any]:
        """Collect `self.rollout_steps` across all parallel environments and compute per-agent GAE."""
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(self._rollout_thread_count())
        try:
            return self._collect_rollouts(active_generation)
        finally:
            torch.set_num_threads(previous_threads)

    def _collect_rollouts(self, active_generation: int) -> Dict[str, Any]:
        T = self.rollout_steps
        N = self.num_envs

        buf_obs = np.zeros((T, N, self.num_agents, OBS_DIM), dtype=np.float32)
        buf_central = np.zeros((T, N, self.num_agents, self.central_dim), dtype=np.float32)
        buf_act = np.zeros((T, N, self.num_agents, self.policy_action_dim), dtype=np.float32)
        buf_logp = np.zeros((T, N, self.num_agents), dtype=np.float32)
        buf_rew = np.zeros((T, N, self.num_agents), dtype=np.float32)
        buf_done = np.zeros((T, N, self.num_agents), dtype=np.float32)
        buf_val = np.zeros((T, N, self.num_agents), dtype=np.float32)

        self._sync_bot_layout(active_generation)
        completed_episodes = 0
        max_interest = 0.0
        exported_replays: List[str] = []
        gen_completed_matches: List[Tuple[int, Dict[str, Any]]] = []

        self.vec_env.set_generation(active_generation)
        recording = bool(self.cfg.replay.enable_recording)
        _, write_regular = self._replay_flags(active_generation)
        self._sync_export_replays(recording and write_regular)

        pool_played, frozen_seats, pool_batch = (
            self._prepare_pool(active_generation) if self.pool_envs > 0 else ([], None, None)
        )
        pool_generator_ = pool_generator(self.seed, active_generation) if pool_batch is not None else None
        pool_assign = {
            e["env"]: {"frozen_team": e["frozen_team"], "member_gen": e["member_gen"]} for e in pool_played
        }
        for env_i, tag in pool_assign.items():
            self._pool_match_tags[env_i] = dict(tag)

        for t in range(T):
            buf_obs[t] = self.current_obs
            buf_central[t] = self.current_central_state
            if recording:
                actions, logprobs, values, action_means = self._select_actions(
                    self.current_obs, self.current_central_state, with_means=True
                )
            else:
                actions, logprobs, values = self._select_actions(
                    self.current_obs, self.current_central_state
                )
                action_means = None
            if pool_batch is not None:
                pool_batch.apply(
                    self.current_obs, self.current_central_state, pool_generator_, actions, logprobs, values, action_means
                )
            if self._bots_active:
                logprobs[self._bot_seats] = 0.0   # the bot plays these seats; their transitions are never trained on
            buf_act[t] = actions
            buf_logp[t] = logprobs
            buf_val[t] = values

            # hybrid7 decodes with the raw observation rows.
            if self.policy_head == "gaussian4":
                env_actions = actions
            elif self.policy_head == "hybrid7":
                env_actions = to_env_actions(
                    actions, self.cfg.mechanics.kick_trigger_threshold, obs=self.current_obs
                )
            else:
                env_actions = to_env_actions(actions, self.cfg.mechanics.kick_trigger_threshold)
            act_clipped = np.clip(env_actions, -1.0, 1.0)
            obs_batch, central_batch, rew_batch, done_batch, ep_summaries = (
                self.vec_env.step_array(act_clipped, values, action_means=action_means)
            )
            buf_rew[t] = rew_batch
            buf_done[t] = done_batch[:, None].astype(np.float32)

            if bool(np.any(done_batch)):
                done_env_indices = np.nonzero(done_batch)[0]
                for env_i in done_env_indices:
                    completed_episodes += 1
                    ep_summary = ep_summaries[env_i] or {}
                    ep_interest = float(ep_summary.get("interest_score", 0.0))
                    max_interest = max(max_interest, ep_interest)
                    rpath = ep_summary.get("last_saved_replay")
                    if rpath:
                        exported_replays.append(rpath)

                    # Record match summary entry
                    fstats = ep_summary.get("final_stats", {})
                    total_poss = max(1, sum(fstats.get("possession_frames", [1, 1])))
                    poss_pct = [
                        round(100.0 * fstats.get("possession_frames", [1, 1])[0] / total_poss, 1),
                        round(100.0 * fstats.get("possession_frames", [1, 1])[1] / total_poss, 1),
                    ]
                    total_match_frames = max(1, int(ep_summary.get("total_frames", 10800)))
                    poss_a = int(fstats.get("possession_frames", [0, 0])[0])
                    poss_b = int(fstats.get("possession_frames", [0, 0])[1])
                    stat_frames = int(fstats.get("stationary_ball_frames", 0))
                    loose_frames = max(0, total_match_frames - poss_a - poss_b)
                    true_poss_pct = [
                        round(100.0 * poss_a / total_match_frames, 1),
                        round(100.0 * poss_b / total_match_frames, 1),
                        round(100.0 * loose_frames / total_match_frames, 1),
                    ]
                    match_record = {
                        "match_id": int(ep_summary.get("match_id", self.next_match_id)),
                        "generation": int(active_generation),
                        "score": list(fstats.get("score", [0, 0])),
                        "goals": int(fstats.get("goals", 0)),
                        "interest_score": round(ep_interest, 2),
                        "possession_pct": poss_pct,
                        "true_possession_pct": true_poss_pct,
                        "stationary_ball_frames": stat_frames,
                        "shots": list(fstats.get("shots", [0, 0])),
                        "team_passes": list(fstats.get("team_passes", [0, 0])),
                        "completed_passes": int(fstats.get("completed_passes", 0)),
                        "team_tackles": list(fstats.get("team_tackles", [0, 0])),
                        "successful_tackles": int(fstats.get("successful_tackles", 0)),
                        "team_saves": list(fstats.get("team_saves", [0, 0])),
                        "keeper_saves": int(fstats.get("keeper_saves", 0)),
                        "field_5s_violations": int(fstats.get("field_5s_violations", 0)),
                        "keeper_5s_violations": int(fstats.get("keeper_5s_violations", 0)),
                        "gk_holds": int(fstats.get("gk_holds", 0)),
                        "kicks": int(fstats.get("kicks", 0)),
                        "kick_to_teammate": int(fstats.get("kick_to_teammate", 0)),
                        "kick_to_opponent": int(fstats.get("kick_to_opponent", 0)),
                        "kick_other": int(fstats.get("kick_other", 0)),
                        "pool": dict(self._pool_match_tags[env_i]) if self._pool_match_tags[env_i] else None,
                        "bot": (
                            {"bot_team": "AB"[self._bot_teams[env_i]]}
                            | ({"kind": self._bot_name(env_i)} if self._bot_name(env_i) != "scripted" else {})
                            | {k: int(fstats[k]) for k in ("drills", "drill_regains", "drill_timeouts") if k in fstats}
                            if self._bots_active and env_i in self._bot_teams
                            else None
                        ),
                        "replay_path": (rpath or "") if write_regular else None,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    self.match_history.append(match_record)
                    gen_completed_matches.append((env_i, match_record))

                    # The next match of this environment starts under this generation's pool assignment, if any.
                    self._pool_match_tags[env_i] = dict(pool_assign[env_i]) if env_i in pool_assign else None

                    # Auto-reset environment for seamless rollout collection
                    next_gen_hint = active_generation + (1 if t == T - 1 else 0)
                    reset_obs, reset_central = self.vec_env.reset_array(
                        options_list=[{
                            "generation": next_gen_hint,
                            "match_id": self._allocate_match_id(),
                        }],
                        env_indices=[env_i],
                    )
                    obs_batch[env_i] = reset_obs[0]
                    central_batch[env_i] = reset_central[0]

            self.current_obs[:] = obs_batch
            self.current_central_state[..., :CENTRAL_STATE_DIM] = central_batch

        # If save_best_only is enabled, export only the single best match replay from the winning worker
        if write_regular and self.save_best_only and gen_completed_matches and self.cfg.replay.enable_recording:
            eligible = [
                (env_idx, m)
                for env_idx, m in gen_completed_matches
                if float(m.get("interest_score", 0.0)) >= self.cfg.replay.interest_threshold and m["bot"] is None
            ]
            if eligible:
                best_env_idx, best_match = max(
                    eligible,
                    key=lambda item: (
                        float(item[1].get("interest_score", 0.0)),
                        int(item[1].get("goals", 0)),
                    ),
                )
                rpath = self.vec_env.export_replay(best_env_idx)
                if rpath:
                    best_match["replay_path"] = rpath
                    exported_replays = [rpath]

        # Compute Generalized Advantage Estimation (GAE) per agent trajectory
        next_values = self._compute_values(self.current_obs, self.current_central_state)

        gamma = self.cfg.ppo.gamma
        gae_lambda = self.cfg.ppo.gae_lambda

        advantages = gae_advantages(buf_rew, buf_val, buf_done, next_values, gamma, gae_lambda)
        returns = advantages + buf_val

        return {
            "obs": buf_obs,
            "central_state": buf_central,
            "actions": buf_act,
            "logprobs": buf_logp,
            "advantages": advantages,
            "returns": returns,
            "values": buf_val,
            "rewards": buf_rew,
            "dones": buf_done,
            "completed_episodes": completed_episodes,
            "max_interest": max_interest,
            "exported_replays": exported_replays,
            "frozen_seats": self._untrained_seats.copy() if self._bots_active else frozen_seats,
            "bot_rows": self._bot_learning.copy() if self._bots_active else None,
            "pool_schedule": pool_played,
        }

    @staticmethod
    def _bot_goals(matches: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        """Goals scored `for` and conceded `against` by each learning policy in its bot-env `matches`.

        Team A's networks (`blue_*`) learn in envs where the bot is team B, and the other way round.
        """
        totals = {"A": [0, 0], "B": [0, 0]}   # learning team -> [for, against]
        for m in matches:
            if m["bot"] is None:
                continue
            learner = "A" if m["bot"]["bot_team"] == "B" else "B"
            own, other = (0, 1) if learner == "A" else (1, 0)
            totals[learner][0] += int(m["score"][own])
            totals[learner][1] += int(m["score"][other])
        return {
            role: {"for": totals[team][0], "against": totals[team][1]}
            for role, team in (("blue_field", "A"), ("blue_keeper", "A"), ("red_field", "B"), ("red_keeper", "B"))
        }

    @staticmethod
    def _drill_outcomes(matches: List[Dict[str, Any]]) -> Dict[str, int]:
        """How the defending drills in `matches` ended; the goals are those for and against the learning teams."""
        totals = {"starts": 0, "goals_for": 0, "goals_against": 0, "regains": 0, "timeouts": 0}
        for m in matches:
            if m["bot"] is None or m["bot"].get("kind") != "attack_drill":
                continue
            learner = 0 if m["bot"]["bot_team"] == "B" else 1
            totals["starts"] += m["bot"]["drills"]
            totals["goals_for"] += int(m["score"][learner])
            totals["goals_against"] += int(m["score"][1 - learner])
            totals["regains"] += m["bot"]["drill_regains"]
            totals["timeouts"] += m["bot"]["drill_timeouts"]
        return totals

    def close(self) -> None:
        """Close vector environments and worker processes."""
        if hasattr(self, "vec_env"):
            self.vec_env.close()

    def __del__(self) -> None:
        self.close()

    def train(self, total_updates: int = 100) -> Dict[str, Any]:
        """Run `total_updates` generations of MARL PPO training."""
        start_time = time.time()
        last_metrics: Dict[str, Any] = {}
        start_gen = self.current_generation + 1
        end_gen = self.current_generation + total_updates

        try:
            for gen in range(start_gen, end_gen + 1):
                matches_before = len(self.match_history)
                recording = bool(self.cfg.replay.enable_recording)
                self._forced_replay_generation = gen if gen == end_gen else None
                write_uniform, _ = self._replay_flags(gen)
                uniform_env = uniform_env_index(self.seed, gen, self.num_envs)
                if recording and write_uniform:
                    self.vec_env.set_uniform_capture(uniform_env)
                    self._uniform_capture_active = True
                elif self._uniform_capture_active:
                    self.vec_env.set_uniform_capture(None)
                    self._uniform_capture_active = False
                rollout = self.collect_rollouts(active_generation=gen)
                uniform_replay = None
                if recording and write_uniform:
                    uniform_replay = self.vec_env.export_uniform_replay(uniform_env)
                    if uniform_replay and self._bots_active and uniform_env in self._bot_teams:
                        uniform_replay = tag_bot_replay(uniform_replay)
                    self.vec_env.set_uniform_capture(None)
                    self._uniform_capture_active = False
                teachers = {}
                if self.cfg.ppo.mark_teacher_coef:
                    teachers["mark_teacher"] = self.cfg.ppo.mark_teacher_weight(gen)
                if self.cfg.ppo.carry_teacher_coef:
                    teachers["carry_teacher"] = self.cfg.ppo.carry_teacher_weight(gen)
                metrics = self.update_policies(rollout, **teachers)
                elapsed = max(1e-6, time.time() - start_time)

                step_delta = self.rollout_steps * self.num_envs
                self.total_env_steps += step_delta
                session_steps = (gen - start_gen + 1) * step_delta
                sps = int(session_steps / elapsed)

                mean_field_rew = float(rollout["rewards"][:, :, self.field_indices].mean())
                mean_keeper_rew = float(rollout["rewards"][:, :, self.keeper_indices].mean())
                team_a_rew = float(
                    rollout["rewards"][:, :, self.blue_keeper_indices + self.blue_field_indices].mean()
                )
                team_b_rew = float(
                    rollout["rewards"][:, :, self.red_keeper_indices + self.red_field_indices].mean()
                )

                # Exploration LogStd Clamp (prevent action noise explosion / collapse)
                policies = [self.blue_field_policy, self.blue_keeper_policy]
                if self.separate_teams:
                    policies += [self.red_field_policy, self.red_keeper_policy]
                self._clamp_exploration(policies, gen)
                self._sync_cpu_policies()

                # Balanced Co-Evolution & Underdog Soft-Sync (over the rolling window of completed matches)
                self._coevolution_step(self.match_history[matches_before:])

                gen_record = {
                    "generation": gen,
                    "total_env_steps": self.total_env_steps,
                    "sps": sps,
                    "seed": int(self.seed),
                    "config_overrides": dict(self.config_overrides),
                    "git_commit": self.git_commit,
                    "red_mean_reward": round(team_a_rew, 5),
                    "blue_mean_reward": round(team_b_rew, 5),
                    "mean_field_reward": round(mean_field_rew, 5),
                    "mean_keeper_reward": round(mean_keeper_rew, 5),
                    "v_corr_lambda": {
                        role: metrics[role]["v_corr_lambda"]
                        for role in ("blue_field", "blue_keeper", "red_field", "red_keeper")
                    },
                    "v_corr_mc": {
                        role: metrics[role]["v_corr_mc"]
                        for role in ("blue_field", "blue_keeper", "red_field", "red_keeper")
                    },
                    "max_interest": round(float(rollout["max_interest"]), 2),
                    "completed_matches_in_gen": int(rollout["completed_episodes"]),
                    "num_envs": self.num_envs,
                    "rollout_steps": self.rollout_steps,
                    "total_matches_so_far": len(self.match_history),
                    "uniform_env": uniform_env,
                    "uniform_replay": uniform_replay,
                    "pool_envs": self.pool_envs,
                    "pool_size": self.pool_size,
                    "pool_schedule": list(rollout.get("pool_schedule", [])),
                    "replay_every": self.replay_every,
                    "replay_kind": self.replay_kind,
                }
                if self.policy_head in FIRE_HEADS:
                    roles = ("blue_field", "blue_keeper", "red_field", "red_keeper")
                    gen_record["fire_sat"] = {
                        role: {"kick": metrics[role]["fire_sat_kick"], "spec": metrics[role]["fire_sat_spec"]}
                        for role in roles
                    }
                    gen_record["p_kick"] = {role: metrics[role]["p_kick"] for role in roles}
                    gen_record["p_spec"] = {role: metrics[role]["p_spec"] for role in roles}
                for name, prefix in (("mark_teacher", "teacher"), ("carry_teacher", "carry")):
                    if name in teachers:
                        gen_record[name] = {
                            "weight": teachers[name],
                            **{
                                key: {role: metrics[role][f"{prefix}_{key}"] for role in ("blue_field", "red_field")}
                                for key in ("rows", "error")
                            },
                        }
                if self.cfg.ppo.mask_noop_special:
                    gen_record["spec_noop_share"] = {
                        role: metrics[role]["spec_noop_share"] for role in ("blue_field", "red_field")
                    }
                if self.policy_head == "hybrid7":
                    logstds = {
                        "blue_field": self.blue_field_policy.actor_logstd,
                        "blue_keeper": self.blue_keeper_policy.actor_logstd,
                        "red_field": self.red_field_policy.actor_logstd,
                        "red_keeper": self.red_keeper_policy.actor_logstd,
                    }
                    gen_record["aim_logstd"] = {role: float(ls[0, 3]) for role, ls in logstds.items()}
                    gen_record["steer_logstd"] = {role: float(ls[0, 1]) for role, ls in logstds.items()}
                    roles = ("blue_field", "blue_keeper", "red_field", "red_keeper")
                    gen_record["target_rows"] = {role: metrics[role]["target_rows"] for role in roles}
                    gen_record["free_share"] = {role: metrics[role]["free_share"] for role in roles}
                    gen_record["target_entropy"] = {role: metrics[role]["target_entropy"] for role in roles}
                if self._bots_active:
                    roles = ("blue_field", "blue_keeper", "red_field", "red_keeper")
                    fit_keys = ("v_corr_bot", "v_corr_self", "value_loss_share_bot", "value_loss_share_self")
                    gen_record["bot_envs"] = self.bot_envs
                    if self.combo_bot_envs:
                        gen_record["combo_bot_envs"] = self.combo_bot_envs
                    if self.keeper_bot_envs:
                        gen_record["keeper_bot_envs"] = self.keeper_bot_envs
                    if self.drill_bot_envs:
                        gen_record["drill_bot_envs"] = self.drill_bot_envs
                        gen_record["drill"] = self._drill_outcomes(self.match_history[matches_before:])
                    gen_record["bot_goals"] = self._bot_goals(self.match_history[matches_before:])
                    gen_record["bot_adv_ss_share"] = {role: metrics[role]["bot_adv_ss_share"] for role in roles}
                    gen_record["bot_critic_fit"] = {role: {k: metrics[role][k] for k in fit_keys} for role in roles}
                self.generation_history.append(gen_record)
                self.current_generation = gen

                print(
                    f"[Gen {gen:04d}/{end_gen:04d}] "
                    f"Matches: {len(self.match_history):4d} | "
                    f"Steps: {self.total_env_steps:8d} ({sps:5d} SPS) | "
                    f"Red Rew: {team_a_rew:+.4f} | Blue Rew: {team_b_rew:+.4f} | "
                    f"Interest: {rollout['max_interest']:.1f}"
                )
                for rpath in rollout["exported_replays"]:
                    print(f"  -> Saved replay: {rpath}")
                if uniform_replay:
                    print(f"  -> Saved uniform replay (env {uniform_env}): {uniform_replay}")

                last_metrics = {
                    "update": gen,
                    "generation": gen,
                    "total_env_steps": self.total_env_steps,
                    "sps": sps,
                    "field": metrics["field"],
                    "keeper": metrics["keeper"],
                    "blue_field": metrics["blue_field"],
                    "red_field": metrics["red_field"],
                    "mean_field_reward": mean_field_rew,
                    "mean_keeper_reward": mean_keeper_rew,
                    "red_mean_reward": team_a_rew,
                    "blue_mean_reward": team_b_rew,
                    "total_matches": len(self.match_history),
                }

                # Persist checkpoints and update `replays/matches_summary.md` on every generation
                self.save_checkpoints()

        except KeyboardInterrupt:
            print(
                f"\n[Training Interrupted] Caught KeyboardInterrupt / SIGINT. "
                f"Safely persisting active checkpoint at Generation {self.current_generation}..."
            )
            self.save_checkpoints()
            print(
                f"[Checkpoint Saved] State safely preserved at Generation {self.current_generation} "
                f"(Completed Matches: {len(self.match_history)}). Exiting gracefully."
            )
        finally:
            self._forced_replay_generation = None

        return last_metrics


def _positive_int(raw: str) -> int:
    """Argparse type parser accepting integers >= 1."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train 6v6 MARL Football with Independent Red vs. Blue Team PPO Policies."
    )
    parser.add_argument(
        "--total-updates",
        type=int,
        default=100,
        help="Number of PPO generations to train in this session (default: 100).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=8,
        help="Number of parallel environments (default: 8 so 1 generation = 8 full matches).",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=2700,
        help="RL steps per environment per generation (default: 2700 = 1 full 180s match).",
    )
    parser.add_argument(
        "--interest-threshold",
        type=float,
        default=0.0,
        help="Minimum episode interest_score to save a 60 FPS JSON replay (default: 0.0 = save all matches).",
    )
    parser.add_argument(
        "--save-best-only",
        "--best-match-per-gen",
        "--save-best-match-only",
        dest="save_best_only",
        action="store_true",
        help="Only save the single best match replay (highest interest score) per generation when running with num_envs > 1.",
    )
    parser.add_argument(
        "--replay-every",
        type=_positive_int,
        default=1,
        help="Write replays only when generation %% N == 0 or on the last generation of this invocation (default: 1 = every generation).",
    )
    parser.add_argument(
        "--replay-kind",
        type=str,
        choices=REPLAY_KINDS,
        default="both",
        help="Which replay kinds to write on writing generations: `both`, `uniform`, or `best` (default: both).",
    )
    parser.add_argument(
        "--shared-teams",
        action="store_true",
        help="Share a single field_policy and keeper_policy across both Red and Blue (default: False, Red and Blue train separate brains).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (`cpu` or `cuda`).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--config-override",
        dest="config_overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override one `rewards` or `ppo` config field, or an observation switch (`mechanics.obs_tackle_clearance_fix`, `obs_mark_cue`, `obs_pass_cue`), e.g. "
        "`rewards.shaping_mode=legacy` (repeatable). Applied overrides are stored with the checkpoint and must match on resume.",
    )
    parser.add_argument(
        "--pool-envs",
        type=int,
        default=0,
        help="Environments per generation whose one team is frozen to a snapshot from the opponent pool "
        "(default: 0 = pure self-play). Stored with the checkpoint and must match on resume.",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=DEFAULT_POOL_SIZE,
        help="Number of newest generation snapshots forming the opponent pool (default: 10).",
    )
    parser.add_argument(
        "--bot-envs",
        type=int,
        default=0,
        help="Number of environments (the last ones) in which one team is the scripted bot, on alternating sides "
        "(default: 0). An even number from 2 to num_envs - 2; needs separate teams and no opponent pool. "
        "Stored with the checkpoint and must match on resume.",
    )
    parser.add_argument(
        "--bot-start-gen",
        type=int,
        default=1,
        help="First generation in which the scripted bot plays in the bot envs (default: 1); before it they are "
        "self-play envs. Above 1 it needs --bot-envs and --rollout-steps a multiple of the match length. Stored with "
        "the checkpoint and must match on resume.",
    )
    parser.add_argument(
        "--combo-bot-envs",
        type=int,
        default=0,
        help="How many of the --bot-envs (the last ones) play the combining bot, which attacks with runs and passes, "
        "instead of the dribbling bot (default: 0). An even number up to --bot-envs. Stored with the checkpoint and "
        "must match on resume.",
    )
    parser.add_argument(
        "--keeper-bot-envs",
        type=int,
        default=0,
        help="How many of the --bot-envs (the last ones) train only the goalkeeper of the team that meets the bot; its "
        "field players play there without learning (default: 0). An even number up to --bot-envs. Stored with the "
        "checkpoint and must match on resume.",
    )
    parser.add_argument(
        "--drill-bot-envs",
        type=int,
        default=0,
        help="How many of the --bot-envs (the last ones) are defending drills: the combining bot starts every attack "
        "with the ball, and a new one begins after a goal, a regain or 12 s (default: 0). An even number; together with "
        "--combo-bot-envs up to --bot-envs. Stored with the checkpoint and must match on resume.",
    )
    parser.add_argument(
        "--accept-config-change",
        action="store_true",
        help="Resume even when --config-override, pool or bot-env values differ from those stored in the checkpoint.",
    )

    # Lifecycle & Batch Management Flags
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from active `checkpoints/training_state.pt` (automatic if checkpoints exist).",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Wipe active `checkpoints/` and `replays/` and start a brand-new batch from Generation 1.",
    )
    parser.add_argument(
        "--archive",
        type=str,
        nargs="?",
        const="",
        default=None,
        metavar="BATCH_NAME",
        help="Archive active `checkpoints/` and `replays/` to `archives/<BATCH_NAME>/` (defaults to a timestamp-based name if omitted) and exit.",
    )
    parser.add_argument(
        "--load-archive",
        type=str,
        default=None,
        metavar="BATCH_NAME",
        help="Restore `archives/<BATCH_NAME>/` into active `checkpoints/` and `replays/` and exit.",
    )
    parser.add_argument(
        "--list-archives",
        action="store_true",
        help="List all archived training batches in `archives/` and exit.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show current active batch generation count, match count, and top matches and exit.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    ckpt_dir = "checkpoints"
    rep_dir = DEFAULT_CONFIG.replay.save_dir

    # 1. Handle standalone management commands
    if args.status:
        print_active_status(ckpt_dir, rep_dir)
        return

    if args.list_archives:
        batches = list_archived_batches()
        if not batches:
            print("No archived batches found in `archives/`.")
        else:
            print(
                f"{'Archive Name':<28} {'Generations':<13} {'Matches':<10} "
                f"{'Best Interest':<15} {'Last Updated'}"
            )
            print("-" * 88)
            for b in batches:
                print(
                    f"{b['name']:<28} {b['generations']:<13d} {b['matches']:<10d} "
                    f"{b['best_interest']:<15.1f} {b['last_updated']}"
                )
        return

    if args.archive is not None:
        archive_name = args.archive.strip() if args.archive.strip() else None
        dest = archive_batch(archive_name, ckpt_dir, rep_dir)
        print(f"Archived active training batch (checkpoints + replays) to: {dest}")
        return

    if args.load_archive:
        src = load_archived_batch(args.load_archive, ckpt_dir, rep_dir)
        print(f"Restored archived batch from `{src}` into active `checkpoints/` and `replays/`.")
        print_active_status(ckpt_dir, rep_dir)
        return

    # 2. Build the run config first so a bad override aborts before anything on disk changes
    cfg, applied_overrides = parse_config_overrides(
        args.config_overrides,
        replace(
            DEFAULT_CONFIG,
            replay=replace(
                DEFAULT_CONFIG.replay,
                interest_threshold=args.interest_threshold,
                save_best_only=args.save_best_only,
            ),
        ),
    )

    validate_pool_settings(
        args.pool_envs, args.pool_size, args.num_envs, not args.shared_teams, args.seed
    )
    validate_pool_head(args.pool_envs, cfg.ppo.policy_head)
    validate_bot_settings(args.bot_envs, args.num_envs, not args.shared_teams, args.pool_envs)
    validate_bot_start_gen(args.bot_start_gen, args.bot_envs, args.rollout_steps, cfg.physics.max_rl_steps)
    validate_combo_bot_envs(args.combo_bot_envs, args.bot_envs)
    validate_keeper_bot_envs(args.keeper_bot_envs, args.bot_envs)
    validate_drill_bot_envs(args.drill_bot_envs, args.bot_envs, args.combo_bot_envs, args.keeper_bot_envs)
    if cfg.ppo.policy_head == "hybrid7":
        validate_hybrid7_env_config(cfg)
    validate_replay_settings(args.replay_every, args.replay_kind)

    # 3. Handle `--from-scratch` vs automatic/explicit `--resume`
    if args.from_scratch:
        print("Starting a NEW training batch from scratch (clearing active `checkpoints/` and `replays/`)...")
        reset_active_batch(ckpt_dir, rep_dir)

    trainer = ParameterSharingPPOTrainer(
        config=cfg,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        device=args.device,
        checkpoint_dir=ckpt_dir,
        seed=args.seed,
        separate_teams=not args.shared_teams,
        save_best_only=args.save_best_only,
        write_root_summary=True,
        config_overrides=applied_overrides,
        accept_config_change=args.accept_config_change,
        pool_envs=args.pool_envs,
        pool_size=args.pool_size,
        replay_every=args.replay_every,
        replay_kind=args.replay_kind,
        bot_envs=args.bot_envs,
        bot_start_gen=args.bot_start_gen,
        combo_bot_envs=args.combo_bot_envs,
        keeper_bot_envs=args.keeper_bot_envs,
        drill_bot_envs=args.drill_bot_envs,
    )

    state_file = os.path.join(ckpt_dir, "training_state.pt")
    if not args.from_scratch and (args.resume or os.path.exists(state_file)):
        mismatch = resume_num_envs_warning(ckpt_dir, args.num_envs)
        if mismatch:
            print("!" * 88)
            print(mismatch)
            print("!" * 88)
        if trainer.load_checkpoints():
            print(
                f"Resuming active batch from Generation {trainer.current_generation} "
                f"(Completed Matches: {len(trainer.match_history)}) -> "
                f"Training +{args.total_updates} generations "
                f"(Gen {trainer.current_generation + 1}..{trainer.current_generation + args.total_updates})..."
            )
    else:
        mode_label = "Independent Red vs. Blue Policies" if not args.shared_teams else "Shared Mirror Policies"
        print(
            f"Training new batch ({mode_label}) from Generation 1..{args.total_updates} "
            f"(num_envs={args.num_envs}, rollout_steps={args.rollout_steps}, "
            f"interest_threshold={args.interest_threshold})..."
        )

    trainer.train(total_updates=args.total_updates)
    print(f"\nTraining complete! View match summary at: {os.path.join(rep_dir, 'matches_summary.md')}")


if __name__ == "__main__":
    main()
