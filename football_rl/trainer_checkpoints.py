"""Trainer persistence: checkpoints, generation snapshots, history migration backups, match summaries and resume."""

from __future__ import annotations

from collections import deque
import copy
from datetime import datetime
import json
import os
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from football_rl.coevolution import COEVO_WINDOW_MATCHES
from football_rl.config import CENTRAL_STATE_DIM
from football_rl.migrations import (
    TEAM_COLOR_SCHEMA,
    adapt_optimizer_state,
    adapt_policy_weights,
    migrate_team_color_keys,
)
from football_rl.opponent_pool import DEFAULT_POOL_SIZE
from football_rl.policy import (
    OBS_TACKLE_CLEARANCE_FIX_KEY,
    ActorCritic,
    central_state_dim_of_weights,
    obs_tackle_clearance_fix_of_weights,
    policy_head_of_weights,
)


SNAPSHOT_INTERVAL = 50
SNAPSHOT_POLICY_FILES = (
    "field_policy.pt",
    "keeper_policy.pt",
    "blue_field_policy.pt",
    "blue_keeper_policy.pt",
    "red_field_policy.pt",
    "red_keeper_policy.pt",
)
_RNG_STATE_KEYS = ("torch_cpu", "torch_cuda", "numpy", "python", "env_rng_states")


def _validate_torch_rng_tensor(value: Any, name: str, expected_len: Optional[int]) -> torch.Tensor:
    """Validate a stored PyTorch RNG ByteTensor and return a detached CPU uint8 copy."""
    if not torch.is_tensor(value) or value.dtype != torch.uint8 or value.ndim != 1:
        raise ValueError(f"Malformed checkpoint rng_state[{name!r}]: expected a 1-D uint8 tensor.")
    numel = int(value.numel())
    if numel == 0:
        raise ValueError(f"Malformed checkpoint rng_state[{name!r}]: tensor is empty.")
    if expected_len is not None and numel != expected_len:
        raise ValueError(
            f"Malformed checkpoint rng_state[{name!r}]: expected length {expected_len}, got {numel}."
        )
    return value.detach().cpu().clone()


def _validate_numpy_rng_state(value: Any) -> Tuple[Any, ...]:
    """Validate a stored `np.random.get_state()` MT19937 tuple without mutating global NumPy RNG."""
    if not isinstance(value, tuple) or len(value) != 5:
        raise ValueError("Malformed checkpoint rng_state['numpy']: expected a 5-tuple.")
    alg, keys, pos, has_gauss, cached = value
    if alg != "MT19937":
        raise ValueError(f"Malformed checkpoint rng_state['numpy']: unsupported algorithm {alg!r}.")
    if not isinstance(keys, np.ndarray) or keys.dtype != np.uint32 or keys.shape != (624,):
        raise ValueError("Malformed checkpoint rng_state['numpy']: expected a (624,) uint32 key array.")
    if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)) or not (0 <= int(pos) <= 624):
        raise ValueError(f"Malformed checkpoint rng_state['numpy']: invalid pos {pos!r}.")
    if isinstance(has_gauss, bool) or not isinstance(has_gauss, (int, np.integer)) or int(has_gauss) not in (0, 1):
        raise ValueError(f"Malformed checkpoint rng_state['numpy']: invalid has_gauss {has_gauss!r}.")
    if isinstance(cached, bool) or not isinstance(cached, (int, float, np.floating)):
        raise ValueError(f"Malformed checkpoint rng_state['numpy']: invalid cached_gaussian {cached!r}.")
    normalized = (alg, keys.copy(), int(pos), int(has_gauss), float(cached))
    try:
        np.random.RandomState().set_state(normalized)
    except (ValueError, TypeError, IndexError) as exc:
        raise ValueError(f"Malformed checkpoint rng_state['numpy']: {exc}") from exc
    return normalized


def _validate_python_rng_state(value: Any) -> Tuple[Any, ...]:
    """Validate a stored `random.getstate()` tuple without mutating global Python RNG."""
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError("Malformed checkpoint rng_state['python']: expected a 3-tuple.")
    version, vec, gauss_next = value
    if type(version) is not int or version != 3:
        raise ValueError(f"Malformed checkpoint rng_state['python']: unsupported version {version!r}.")
    if not isinstance(vec, tuple) or len(vec) != 625 or not all(type(x) is int for x in vec):
        raise ValueError("Malformed checkpoint rng_state['python']: expected a 625-int state tuple.")
    if gauss_next is not None and (isinstance(gauss_next, bool) or not isinstance(gauss_next, (int, float))):
        raise ValueError(f"Malformed checkpoint rng_state['python']: invalid gauss_next {gauss_next!r}.")
    try:
        random.Random().setstate(value)
    except (ValueError, TypeError, IndexError) as exc:
        raise ValueError(f"Malformed checkpoint rng_state['python']: {exc}") from exc
    return value


def _validate_env_rng_states(value: Any) -> List[Dict[str, Any]]:
    """Validate stored per-environment PCG64 bit-generator states."""
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError("Malformed checkpoint rng_state['env_rng_states']: expected a non-empty list.")
    validated: List[Dict[str, Any]] = []
    for idx, entry in enumerate(value):
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed checkpoint rng_state['env_rng_states'][{idx}]: expected a dict.")
        if entry.get("bit_generator") != "PCG64":
            raise ValueError(
                f"Malformed checkpoint rng_state['env_rng_states'][{idx}]: expected bit_generator 'PCG64', "
                f"got {entry.get('bit_generator')!r}."
            )
        entry_copy = copy.deepcopy(entry)
        try:
            bg = np.random.PCG64()
            bg.state = entry_copy
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError(f"Malformed checkpoint rng_state['env_rng_states'][{idx}]: {exc}") from exc
        validated.append(entry_copy)
    return validated


def _validate_rng_state(rng_state: Any, device: torch.device) -> Dict[str, Any]:
    """Validate a checkpoint's `rng_state` mapping and return normalized copies ready to apply."""
    if not isinstance(rng_state, dict):
        raise ValueError(f"Malformed checkpoint rng_state: expected a dict, got {type(rng_state).__name__}.")
    missing = [key for key in _RNG_STATE_KEYS if key not in rng_state]
    if missing:
        raise ValueError(f"Malformed checkpoint rng_state: missing key(s) {missing!r}.")
    expected_cpu_len = int(torch.get_rng_state().numel())
    torch_cpu = _validate_torch_rng_tensor(rng_state["torch_cpu"], "torch_cpu", expected_cpu_len)
    raw_cuda = rng_state["torch_cuda"]
    if raw_cuda is None:
        torch_cuda = None
    else:
        expected_cuda_len = (
            int(torch.cuda.get_rng_state(device).numel()) if device.type == "cuda" else None
        )
        torch_cuda = _validate_torch_rng_tensor(raw_cuda, "torch_cuda", expected_cuda_len)
    return {
        "torch_cpu": torch_cpu,
        "torch_cuda": torch_cuda,
        "numpy": _validate_numpy_rng_state(rng_state["numpy"]),
        "python": _validate_python_rng_state(rng_state["python"]),
        "env_rng_states": _validate_env_rng_states(rng_state["env_rng_states"]),
    }


def _validate_pool_match_tags(tags: Any) -> List[Optional[Dict[str, Any]]]:
    """Validate stored per-environment `_pool_match_tags` entries."""
    if not isinstance(tags, list):
        raise ValueError(f"Malformed checkpoint pool_match_tags: expected a list, got {type(tags).__name__}.")
    validated: List[Optional[Dict[str, Any]]] = []
    for idx, entry in enumerate(tags):
        if entry is None:
            validated.append(None)
        elif isinstance(entry, dict):
            validated.append(dict(entry))
        else:
            raise ValueError(f"Malformed checkpoint pool_match_tags[{idx}]: expected a dict or None.")
    return validated


def _load_role_optimizer(
    optimizer: torch.optim.Optimizer,
    state: Dict[str, object],
    keys: Tuple[str, ...],
    policy: ActorCritic,
    weights: Optional[Dict[str, torch.Tensor]],
) -> None:
    """Load the first of `keys` that `state` holds as non-None into `optimizer`, the optimizer of `policy`.

    No such key (a state saved without optimizers, or before the team keys existed) leaves `optimizer` as it is.
    Otherwise the entry is adapted to `policy` (`adapt_optimizer_state`, with `weights` the policy checkpoint saved
    alongside it) and checked before loading; a ValueError naming the key is raised when it is not an optimizer
    state dict, its parameter groups differ in size from the optimizer's, or a moment tensor's shape differs from its
    parameter's. `Adam.load_state_dict` checks only the group sizes and would fail on a moment shape at the first `step()`.
    """
    key = next((k for k in keys if state.get(k) is not None), None)
    if key is None:
        return
    opt_state = state[key]
    if not (
        isinstance(opt_state, dict)
        and isinstance(opt_state.get("param_groups"), list)
        and isinstance(opt_state.get("state"), dict)
        and all(isinstance(g, dict) and isinstance(g.get("params"), list) for g in opt_state["param_groups"])
        and all(isinstance(s, dict) for s in opt_state["state"].values())
    ):
        raise ValueError(
            f"Checkpoint optimizer {key!r} is not an optimizer state dict with 'param_groups' (a list of groups with "
            f"'params') and 'state' (a dict of per-parameter dicts)."
        )
    adapted = adapt_optimizer_state(opt_state, policy, weights)
    saved_sizes = [len(g["params"]) for g in adapted["param_groups"]]
    own_sizes = [len(g["params"]) for g in optimizer.param_groups]
    if saved_sizes != own_sizes:
        raise ValueError(
            f"Checkpoint optimizer {key!r} has parameter groups of sizes {saved_sizes}; the optimizer's are {own_sizes}."
        )
    saved_ids = [pid for g in adapted["param_groups"] for pid in g["params"]]
    for pid, (name, param) in zip(saved_ids, policy.named_parameters()):
        for entry, value in adapted["state"].get(pid, {}).items():
            # Moments are shaped like their parameter; the 0-dim `step` counter is not.
            if torch.is_tensor(value) and value.dim() >= 1 and value.shape != param.shape:
                raise ValueError(
                    f"Checkpoint optimizer {key!r} holds {entry} of shape {tuple(value.shape)} for parameter "
                    f"{name!r} of shape {tuple(param.shape)}."
                )
    optimizer.load_state_dict(adapted)


class CheckpointMixin:
    """Checkpoint saving and loading of `ParameterSharingPPOTrainer`."""

    def _capture_rng_state(self) -> Dict[str, Any]:
        """Read every RNG state that crosses a generation boundary without advancing any stream."""
        return {
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": (
                torch.cuda.get_rng_state(self.device).clone()
                if self.device.type == "cuda"
                else None
            ),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "env_rng_states": self.vec_env.get_rng_states(),
        }

    def _restore_rng_state(self, rng_state: Optional[Dict[str, Any]]) -> None:
        """Restore validated RNG states after construction, network rebuilds, and env resets."""
        if rng_state is None:
            print("[Resume] Checkpoint has no stored random state; continuation is not exact.")
            return
        reasons: List[str] = []
        torch.set_rng_state(rng_state["torch_cpu"])
        if self.device.type == "cuda":
            if rng_state["torch_cuda"] is not None:
                torch.cuda.set_rng_state(rng_state["torch_cuda"], self.device)
            else:
                reasons.append("checkpoint has no stored CUDA random state")
        elif rng_state["torch_cuda"] is not None:
            reasons.append("checkpoint was saved on CUDA and is resuming on CPU")
        np.random.set_state(rng_state["numpy"])
        random.setstate(rng_state["python"])
        env_states = rng_state["env_rng_states"]
        if len(env_states) == self.num_envs:
            self.vec_env.set_rng_states(env_states)
        else:
            reasons.append(
                f"checkpoint holds {len(env_states)} environment RNG states but trainer has {self.num_envs}"
            )
        if reasons:
            print(f"[Resume] {'; '.join(reasons)}; continuation is not exact.")

    def save_checkpoints(self, mid_generation: bool = False) -> Tuple[str, str]:
        """Save Red and Blue policies, optimizers, generation counter, and match summaries to disk.

        `mid_generation` marks a save made while a generation is under way (Ctrl-C). Its random state is left out:
        the streams have moved past the last completed generation, and the workers may still owe a step reply that
        a state request would read as its own answer.
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        field_path = os.path.join(self.checkpoint_dir, "field_policy.pt")
        keeper_path = os.path.join(self.checkpoint_dir, "keeper_policy.pt")
        blue_field_path = os.path.join(self.checkpoint_dir, "blue_field_policy.pt")
        blue_keeper_path = os.path.join(self.checkpoint_dir, "blue_keeper_policy.pt")
        red_field_path = os.path.join(self.checkpoint_dir, "red_field_policy.pt")
        red_keeper_path = os.path.join(self.checkpoint_dir, "red_keeper_policy.pt")
        state_path = os.path.join(self.checkpoint_dir, "training_state.pt")
        history_path = os.path.join(self.checkpoint_dir, "training_history.json")

        torch.save(self.blue_field_policy.state_dict(), field_path)
        torch.save(self.blue_keeper_policy.state_dict(), keeper_path)
        torch.save(self.blue_field_policy.state_dict(), blue_field_path)
        torch.save(self.blue_keeper_policy.state_dict(), blue_keeper_path)
        torch.save(self.red_field_policy.state_dict(), red_field_path)
        torch.save(self.red_keeper_policy.state_dict(), red_keeper_path)

        random_state = {} if mid_generation else {"rng_state": self._capture_rng_state()}
        torch.save(
            {
                "current_generation": self.current_generation,
                "total_env_steps": self.total_env_steps,
                "seed": int(self.seed),
                "config_overrides": dict(self.config_overrides),
                "git_commit": self.git_commit,
                "next_match_id": self._get_max_saved_match_id() + 1,
                "separate_teams": self.separate_teams,
                "policy_head": self.policy_head,
                "pool_envs": self.pool_envs,
                "pool_size": self.pool_size,
                "bot_envs": self.bot_envs,
                "bot_start_gen": self.bot_start_gen,
                "replay_every": self.replay_every,
                "replay_kind": self.replay_kind,
                "field_policy": self.blue_field_policy.state_dict(),
                "keeper_policy": self.blue_keeper_policy.state_dict(),
                "field_optimizer": self.blue_field_optimizer.state_dict(),
                "keeper_optimizer": self.blue_keeper_optimizer.state_dict(),
                "blue_field_policy": self.blue_field_policy.state_dict(),
                "blue_keeper_policy": self.blue_keeper_policy.state_dict(),
                "blue_field_optimizer": self.blue_field_optimizer.state_dict(),
                "blue_keeper_optimizer": self.blue_keeper_optimizer.state_dict(),
                "red_field_policy": self.red_field_policy.state_dict(),
                "red_keeper_policy": self.red_keeper_policy.state_dict(),
                "red_field_optimizer": self.red_field_optimizer.state_dict(),
                "red_keeper_optimizer": self.red_keeper_optimizer.state_dict(),
                "match_history": self.match_history,
                "generation_history": self.generation_history,
                "recent_match_scores": [list(score) for score in self.recent_match_scores],
                "team_color_schema": TEAM_COLOR_SCHEMA,
                **random_state,
                "pool_match_tags": [dict(tag) if tag is not None else None for tag in self._pool_match_tags],
            },
            state_path,
        )

        history_payload = {
            "current_generation": self.current_generation,
            "total_matches": len(self.match_history),
            "total_env_steps": self.total_env_steps,
            "separate_teams": self.separate_teams,
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "team_color_schema": TEAM_COLOR_SCHEMA,
            "matches": self.match_history,
            "generations": self.generation_history,
        }
        self._backup_pre_migration_history(history_path)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history_payload, f, indent=2)

        if self.cfg.replay.enable_recording:
            self._write_matches_summary_markdown()

        self._write_generation_snapshot()

        return field_path, keeper_path

    def _write_generation_snapshot(self) -> Optional[str]:
        """Copy the policy files and training state to `snapshots/genNNNN/` on every 50th completed generation.

        A snapshot that already exists is left untouched, so resuming or saving again at the same
        generation never rewrites it. The directory appears atomically (copy to a temp name, then rename).
        """
        gen = self.current_generation
        if gen <= 0 or gen % SNAPSHOT_INTERVAL != 0:
            return None
        root = os.path.join(self.checkpoint_dir, "snapshots")
        final = os.path.join(root, f"gen{gen:04d}")
        if os.path.isdir(final):
            return final
        staging = final + ".tmp"
        if os.path.isdir(staging):
            shutil.rmtree(staging)
        os.makedirs(staging)
        for name in SNAPSHOT_POLICY_FILES + ("training_state.pt",):
            shutil.copyfile(os.path.join(self.checkpoint_dir, name), os.path.join(staging, name))
        os.replace(staging, final)
        return final

    def _backup_pre_migration_history(self, history_path: str) -> None:
        """Copy an on-disk history that predates the current team-colour schema, once per trainer."""
        if self._history_backup_checked:
            return
        self._history_backup_checked = True
        backup_path = os.path.join(self.checkpoint_dir, "training_history.pre_color_schema.json")
        if not os.path.exists(history_path) or os.path.exists(backup_path):
            return
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                on_disk_schema = json.load(f).get("team_color_schema")
        except ValueError:
            on_disk_schema = None
        if on_disk_schema != TEAM_COLOR_SCHEMA:
            shutil.copy2(history_path, backup_path)

    def _compute_series_summary(self) -> Dict[str, int]:
        """Compute cumulative Red (team A) vs. Blue (team B) wins, draws, and goals across `self.match_history`."""
        red_wins = 0
        blue_wins = 0
        draws = 0
        red_goals = 0
        blue_goals = 0
        for m in self.match_history:
            sr, sb = int(m["score"][0]), int(m["score"][1])
            red_goals += sr
            blue_goals += sb
            if sr > sb:
                red_wins += 1
            elif sb > sr:
                blue_wins += 1
            else:
                draws += 1
        return {
            "red_wins": red_wins,
            "blue_wins": blue_wins,
            "draws": draws,
            "red_goals": red_goals,
            "blue_goals": blue_goals,
        }

    def _write_root_summary_copy(self, summary_path: str, content: str) -> None:
        """Mirror the summary to `./matches_summary.md` when enabled; never writes through a symlink."""
        if not self.write_root_summary:
            return
        root_summary = "matches_summary.md"
        if os.path.islink(root_summary):
            return
        if os.path.abspath(summary_path) == os.path.abspath(root_summary):
            return
        try:
            with open(root_summary, "w", encoding="utf-8") as f:
                f.write(content)
        except OSError:
            pass

    def _write_matches_summary_markdown(self) -> Optional[str]:
        """Write a human-friendly `replays/matches_summary.md` table for quick scanning."""
        os.makedirs(self.cfg.replay.save_dir, exist_ok=True)
        summary_path = os.path.join(self.cfg.replay.save_dir, "matches_summary.md")
        series = self._compute_series_summary()
        mode_str = "Independent Team Policies (Red vs. Blue Co-Evolution)" if self.separate_teams else "Shared Mirror Policies"

        lines: List[str] = [
            "# Match & Generation Summary",
            "",
            f"- **Training Mode:** `{mode_str}`",
            f"- **Generations Trained:** `{self.current_generation}`",
            f"- **Total Completed Matches:** `{len(self.match_history)}`",
            f"- **Head-to-Head Series (Red - Draws - Blue):** `{series['red_wins']} W - {series['draws']} D - {series['blue_wins']} W` (Goals: **Red `{series['red_goals']}` - `{series['blue_goals']}` Blue**)",
            f"- **Total RL Steps:** `{self.total_env_steps:,}`",
            f"- **Last Updated:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
            "",
            "### Quick Commands",
            "- **Watch any match by number (e.g. Match #15):** `.venv/bin/python replay.py 15`",
            "- **List matches or filter in terminal:** `.venv/bin/python replay.py --list` or `.venv/bin/python replay.py --range 1 100 --top 10`",
            "- **Resume training next 100 generations:** `.venv/bin/python train_ppo.py --total-updates 100`",
            "",
        ]

        if not self.match_history:
            lines.append("_No completed matches recorded yet._\n")
            content = "\n".join(lines)
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(content)
            self._write_root_summary_copy(summary_path, content)
            return summary_path

        # 1. Top 15 Most Exciting Matches Leaderboard
        top_matches = sorted(
            self.match_history, key=lambda m: float(m["interest_score"]), reverse=True
        )[:15]
        lines.extend(
            [
                "## Top 15 Most Exciting Matches (by Interest Score)",
                "",
                "| Rank | Match # | Gen | Score (Red - Blue) | Interest | Poss% (R/B) | Shots (R/B) | Passes (R/B) | Tackles (R/B) | Saves (R/B) | Watch Command |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for rank, m in enumerate(top_matches, start=1):
            mid = m["match_id"]
            gen = m["generation"]
            sc = f"**{m['score'][0]} - {m['score'][1]}**"
            inter = f"`{m['interest_score']:.1f}`"
            poss = f"{m['possession_pct'][0]:.0f}% / {m['possession_pct'][1]:.0f}%"
            shots = f"{m['shots'][0]}/{m['shots'][1]}"
            passes = f"{m['team_passes'][0]}/{m['team_passes'][1]}"
            tackles = f"{m['team_tackles'][0]}/{m['team_tackles'][1]}"
            saves = f"{m['team_saves'][0]}/{m['team_saves'][1]}"
            cmd = f"`.venv/bin/python replay.py {mid}`" if m.get("replay_path") else "_(no replay)_"
            lines.append(
                f"| #{rank} | **Match {mid}** | Gen {gen} | {sc} | {inter} | {poss} | {shots} | {passes} | {tackles} | {saves} | {cmd} |"
            )

        # 2. Complete Chronological Match Table (1 .. N)
        lines.extend(
            [
                "",
                "---",
                "",
                "## All Matches (Chronological: Match 1 to " + str(len(self.match_history)) + ")",
                "",
                "| Match # | Gen | Score (Red - Blue) | Interest | Poss% (R/B) | Shots (R/B) | Passes (R/B) | Tackles (R/B) | Saves (R/B) | Fouls (Field 5s/GK 5s) | Replay File |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for m in self.match_history:
            mid = m["match_id"]
            gen = m["generation"]
            sc = f"**{m['score'][0]} - {m['score'][1]}**"
            inter = f"`{m['interest_score']:.1f}`"
            poss = f"{m['possession_pct'][0]:.0f}%/{m['possession_pct'][1]:.0f}%"
            shots = f"{m['shots'][0]}/{m['shots'][1]}"
            passes = f"{m['team_passes'][0]}/{m['team_passes'][1]}"
            tackles = f"{m['team_tackles'][0]}/{m['team_tackles'][1]}"
            saves = f"{m['team_saves'][0]}/{m['team_saves'][1]}"
            f_viol = m.get("field_5s_violations", 0)
            k_viol = m.get("keeper_5s_violations", 0)
            fouls = f"{f_viol}/{k_viol}"
            rfile = os.path.basename(m["replay_path"]) if m["replay_path"] else "_(not saved)_"
            lines.append(
                f"| **Match {mid}** | Gen {gen} | {sc} | {inter} | {poss} | {shots} | {passes} | {tackles} | {saves} | {fouls} | `{rfile}` |"
            )

        lines.append("")
        content = "\n".join(lines)
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(content)

        self._write_root_summary_copy(summary_path, content)

        return summary_path

    def _use_flagged_critics(self) -> None:
        """Rebuild the networks, optimizers and central-state buffer with the opponent-is-bot flag column.

        For a run without bot envs that resumes a checkpoint whose critics have that column: the flag stays 0.
        """
        self.central_dim = CENTRAL_STATE_DIM + 1
        self._build_networks()
        self.current_central_state = np.zeros((self.num_envs, self.num_agents, self.central_dim), dtype=np.float32)

    def _load_adapted_weights(self, policy: ActorCritic, weights: Dict[str, torch.Tensor]) -> None:
        """Load a state dict into `policy`, zero-padding narrower first-layer inputs (`adapt_policy_weights`).

        Raises ValueError when the checkpoint's policy head differs from the network's; heads are not convertible.
        Weights trained on the other tackle-readiness observation (`mechanics.obs_tackle_clearance_fix`) raise ValueError
        unless `accept_config_change`, which keeps the network's own flag.
        """
        saved_head = policy_head_of_weights(weights)
        if saved_head is not None and saved_head != policy.policy_head:
            raise ValueError(
                f"Checkpoint holds {saved_head!r} policies but the configured policy head is {policy.policy_head!r}; "
                "heads cannot be converted."
            )
        saved_fix = obs_tackle_clearance_fix_of_weights(weights)
        if saved_fix != policy.tackle_clearance_fix:
            if not self.accept_config_change:
                raise ValueError(
                    f"Checkpoint policies were trained with {OBS_TACKLE_CLEARANCE_FIX_KEY}={saved_fix} but the configured "
                    f"mechanics.{OBS_TACKLE_CLEARANCE_FIX_KEY} is {policy.tackle_clearance_fix}. "
                    "Pass --accept-config-change to resume anyway."
                )
            weights = {k: v for k, v in weights.items() if k != OBS_TACKLE_CLEARANCE_FIX_KEY}
        policy.load_state_dict(
            adapt_policy_weights(weights, policy.obs_dim, policy.central_state_dim), strict=False
        )

    def load_checkpoints(self) -> bool:
        """Load Red and Blue policies, optimizers, and cumulative generation/match state."""
        state_path = os.path.join(self.checkpoint_dir, "training_state.pt")
        field_path = os.path.join(self.checkpoint_dir, "field_policy.pt")
        keeper_path = os.path.join(self.checkpoint_dir, "keeper_policy.pt")

        if os.path.exists(state_path):
            state = torch.load(state_path, map_location=self.device, weights_only=False)
            stored_head = state.get("policy_head", "gaussian4")
            if stored_head != self.policy_head:
                raise ValueError(
                    f"Checkpoint was trained with policy head {stored_head!r} but the configured policy head is "
                    f"{self.policy_head!r}; heads cannot be converted."
                )
            stored_overrides = dict(sorted((state.get("config_overrides") or {}).items()))
            if stored_overrides != self.config_overrides:
                if not self.accept_config_change:
                    raise ValueError(
                        f"Config overrides differ from the checkpoint: stored {stored_overrides!r}, "
                        f"requested {self.config_overrides!r}. Pass --accept-config-change to resume anyway."
                    )
                print(
                    f"[Resume] Config overrides changed: stored {stored_overrides!r}, "
                    f"requested {self.config_overrides!r}; continuing with the requested overrides."
                )
            stored_pool = (int(state.get("pool_envs", 0)), int(state.get("pool_size", DEFAULT_POOL_SIZE)))
            requested_pool = (self.pool_envs, self.pool_size)
            if (stored_pool[0] or requested_pool[0]) and stored_pool != requested_pool:
                described = (
                    f"stored pool_envs={stored_pool[0]}, pool_size={stored_pool[1]}, "
                    f"requested pool_envs={requested_pool[0]}, pool_size={requested_pool[1]}"
                )
                if not self.accept_config_change:
                    raise ValueError(
                        f"Pool settings differ from the checkpoint: {described}. "
                        "Pass --accept-config-change to resume anyway."
                    )
                print(f"[Resume] Pool settings changed: {described}; continuing with the requested settings.")
            stored_bot_envs = int(state.get("bot_envs", 0))
            if stored_bot_envs != self.bot_envs:
                described = f"stored bot_envs={stored_bot_envs}, requested bot_envs={self.bot_envs}"
                if not self.accept_config_change:
                    raise ValueError(
                        f"Bot envs differ from the checkpoint: {described}. Pass --accept-config-change to resume anyway."
                    )
                print(f"[Resume] Bot envs changed: {described}; continuing with the requested setting.")
            stored_bot_start_gen = int(state.get("bot_start_gen", 1))
            if stored_bot_start_gen != self.bot_start_gen:
                described = f"stored bot_start_gen={stored_bot_start_gen}, requested bot_start_gen={self.bot_start_gen}"
                if not self.accept_config_change:
                    raise ValueError(
                        f"Bot start generation differs from the checkpoint: {described}. "
                        "Pass --accept-config-change to resume anyway."
                    )
                print(f"[Resume] Bot start generation changed: {described}; continuing with the requested setting.")
            validated_rng = _validate_rng_state(state["rng_state"], self.device) if "rng_state" in state else None
            validated_pool_tags = (
                _validate_pool_match_tags(state["pool_match_tags"]) if "pool_match_tags" in state else None
            )
            stored_replay_every = int(state.get("replay_every", 1))
            stored_replay_kind = str(state.get("replay_kind", "both"))
            if (stored_replay_every, stored_replay_kind) != (self.replay_every, self.replay_kind):
                print(
                    f"[Resume] Replay cap changed: "
                    f"stored replay_every={stored_replay_every}, replay_kind={stored_replay_kind!r}, "
                    f"requested replay_every={self.replay_every}, replay_kind={self.replay_kind!r}; "
                    "continuing with the requested settings."
                )
            saved_seed = state.get("seed")
            seed_changed = saved_seed is not None and int(saved_seed) != int(self.seed)
            if seed_changed:
                print(
                    f"[Resume] Checkpoint seed was {int(saved_seed)}; continuing with seed={int(self.seed)} "
                    "and its own random numbers; continuation is not exact."
                )
            self.current_generation = int(state.get("current_generation", 0))
            self.total_env_steps = int(state.get("total_env_steps", 0))
            self.match_history = list(state.get("match_history", []))
            self.generation_history = migrate_team_color_keys(
                {
                    "generations": list(state.get("generation_history", [])),
                    "team_color_schema": state.get("team_color_schema"),
                }
            )["generations"]
            self.recent_match_scores = deque(
                ((int(a), int(b)) for a, b in state.get("recent_match_scores", [])),
                maxlen=COEVO_WINDOW_MATCHES,
            )
            self.next_match_id = self._get_max_saved_match_id() + 1

            blue_f_weights = state.get("blue_field_policy", state.get("field_policy"))
            blue_k_weights = state.get("blue_keeper_policy", state.get("keeper_policy"))
            red_f_weights = state.get("red_field_policy", blue_f_weights)
            red_k_weights = state.get("red_keeper_policy", blue_k_weights)

            if (
                blue_f_weights is not None
                and self.central_dim == CENTRAL_STATE_DIM
                and central_state_dim_of_weights(blue_f_weights) > CENTRAL_STATE_DIM
            ):
                self._use_flagged_critics()

            if blue_f_weights is not None:
                self._load_adapted_weights(self.blue_field_policy, blue_f_weights)
            if blue_k_weights is not None:
                self._load_adapted_weights(self.blue_keeper_policy, blue_k_weights)
            if self.separate_teams:
                if red_f_weights is not None:
                    self._load_adapted_weights(self.red_field_policy, red_f_weights)
                if red_k_weights is not None:
                    self._load_adapted_weights(self.red_keeper_policy, red_k_weights)

            _load_role_optimizer(
                self.blue_field_optimizer, state, ("blue_field_optimizer", "field_optimizer"),
                self.blue_field_policy, blue_f_weights,
            )
            _load_role_optimizer(
                self.blue_keeper_optimizer, state, ("blue_keeper_optimizer", "keeper_optimizer"),
                self.blue_keeper_policy, blue_k_weights,
            )
            if self.separate_teams:
                _load_role_optimizer(
                    self.red_field_optimizer, state, ("red_field_optimizer",), self.red_field_policy, red_f_weights
                )
                _load_role_optimizer(
                    self.red_keeper_optimizer, state, ("red_keeper_optimizer",), self.red_keeper_policy, red_k_weights
                )

            # Re-number active environments so the next match starts cleanly at len(match_history) + 1
            self._sync_bot_layout(self.current_generation + 1)
            self._reset_all_envs(initial=True)
            self._sync_cpu_policies()
            if validated_pool_tags is not None and len(validated_pool_tags) == self.num_envs:
                self._pool_match_tags = [dict(tag) if tag is not None else None for tag in validated_pool_tags]
            if not seed_changed:
                self._restore_rng_state(validated_rng)
            return True

        loaded_any = False
        if os.path.exists(field_path):
            w = torch.load(field_path, map_location=self.device, weights_only=True)
            self._load_adapted_weights(self.blue_field_policy, w)
            if self.separate_teams:
                self._load_adapted_weights(self.red_field_policy, w)
            loaded_any = True
        if os.path.exists(keeper_path):
            w = torch.load(keeper_path, map_location=self.device, weights_only=True)
            self._load_adapted_weights(self.blue_keeper_policy, w)
            if self.separate_teams:
                self._load_adapted_weights(self.red_keeper_policy, w)
            loaded_any = True
        self._sync_cpu_policies()
        if loaded_any:
            self._restore_rng_state(None)
        return loaded_any
