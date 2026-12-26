"""Unbiased, seeded evaluation matches with step-resolution traces.

Plays full matches with the training environment settings and records one `.npz` trace per match.
Nothing is written to `checkpoints/` or `replays/`; traces go to an explicit output directory that
must lie outside every checkpoint directory and outside the repository's `checkpoints/` and
`replays/` folders.

Reproducibility: match `i` of a run with seed `s` resets the environment with seed `s * 1000 + i` and
draws policy noise from a `torch.Generator` seeded with the same value, so the traces of a match do
not depend on `n`, on the worker count or on the other matches.

Policies: team A plays the `blue_*` state dicts of the checkpoint (team B the `red_*` ones, or with
`--swap` the other way round). Opponents:
  self          team B plays the checkpoint's own other state dicts
  scripted      team B is the scripted baseline (`football_rl.baselines.scripted_actions`)
  heldout       team B is the held-out passing bot (`football_rl.baselines.passing_actions`)
  combining     team B is the combining training bot (`football_rl.baselines.combining_actions`); its match style is that
                of match id `idx`
  frozen:DIR    team B plays the `red_*` state dicts of DIR
  scripted2     both teams are the scripted baseline (no checkpoint needed)
  scripted2:heldout  team A is the held-out passing bot and team B the scripted baseline (no checkpoint needed)
A checkpoint trained with bot envs has critics that read one input more than the environment's central state
(137 = 82 + 54 + 1 instead of 136): the opponent-is-bot flag, fed as 1 to team A's network when the opponent is
`scripted` or `heldout` and as 0 otherwise (`self`, `frozen`, `scripted2`). Only the recorded critic values depend
on it.
Tackle readiness: each team observes obs[8] the way its own checkpoint was trained, read from its policy files
(`football_rl.policy.obs_tackle_clearance_fix_of_weights`): from body contact when they carry the
`obs_tackle_clearance_fix` buffer, centre to centre otherwise and for scripted or held-out teams. A team's field and
keeper files must agree. The marking and pass cues (`mechanics.obs_mark_cue`, `obs_pass_cue`) are read in the same way from a team's field file.
Modes: `sampled` draws all four action components from the policy distribution, `mixed` uses the mean
for throttle and steer and samples kick and special, `greedy` uses the mean. `--sigma-scale` multiplies
the standard deviation of the sampled components.

Policy heads: a checkpoint's head is read from the output width of its actor (4 = `gaussian4`, 5 =
`hybrid5`, 12 = `hybrid7`), so the heads can play each other. A `hybrid5` network draws throttle, steer and power from
Gaussians and fires kick and special as Bernoulli draws; the env actions are decoded from those with
`football_rl.policy.to_env_actions`. For `hybrid5`, `sampled` draws everything, `mixed` uses the means of
throttle, steer and power and samples the two fires, `greedy` uses the means and fires when the probability
exceeds 0.5; `--sigma-scale` scales the three Gaussian heads only. The trace's `mean` row of a `hybrid5` team
holds `[tanh(z_throttle), tanh(z_steer), 2 * p_kick - 1, 2 * p_special - 1]`; `act` and `mean` are always
env-space `(12, 4)` arrays.
A `hybrid7` network adds an aim Gaussian and a masked categorical kick target over the five teammate slots (in-arc
only) and FREE (the aim Gaussian), read from the raw observation by `football_rl.policy.kick_targets`. `sampled` and
`mixed` sample the target and `greedy` takes its masked argmax; `--sigma-scale` scales the four Gaussians only. Its
`mean` row is the hybrid5 one (the steer column is the steer mean); the aim mean `tanh(z_aim)` goes to `aim_mean`.

Trace layout (row t = decision t, T = steps played): `pos vel ang ball bvel holder inflight lastteam box
half side hold_t act mean val` hold the state before the step-t action (act = clipped actions applied,
mean = deterministic action means, val = critic values; scripted and held-out teams record mean = act and val = 0);
`rew`, `lastkick` and every `s_*` counter hold the value after step t. `holder` is -1 while the ball is
loose, `side` is 0 for the team defending the left goal, `box` is the active keeper box radius per side.
`aim_mean` (T, 12), `kick_target` (T, 12) int8 and `free_p` (T, 12) float32, present only when a team plays `hybrid7`,
hold `tanh(z_aim)` on those seats (NaN on every other seat), the target index `0..5` on ready fired kicks
(`K * c = 1`, else `-1`) and `pi(FREE)` on ready rows (`c = 1`, else NaN).
`final_score`, `n_steps` are scalars; `head` is `(2,)` int8 with the policy head of team A and team B per match
(0 = `gaussian4`, scripted or held-out, 1 = `hybrid5`, 3 = `hybrid7`). `--store-obs` adds `obs_s` and `cen_s` (observations of every 5th
decision); `--breakdown` enables replay recording in the environment and adds `bd` (ball advance,
individual potential, role potential, crowd potential, sparse), `role` (label index) and `phi`.

Usage:
  python tools/audit/harness.py --checkpoint-dir DIR --opp self --mode sampled --n 96 --seed 11
         --workers 10 --out-dir OUT [--sigma-scale 0.5] [--swap] [--store-obs] [--breakdown]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.audit._common import REPO_ROOT  # noqa: E402

__all__ = ["EvalSpec", "Session", "run_matches", "iter_matches", "play_match", "save_traces", "check_output_dir", "main"]

MODES = ("sampled", "mixed", "greedy")
FIXED_OPPONENTS = ("self", "scripted", "heldout", "combining", "scripted2", "scripted2:heldout", "scripted2:combining")
BOT_ONLY_OPPONENTS = ("scripted2", "scripted2:heldout", "scripted2:combining")      # no network plays: no checkpoint is needed
POLICY_FILES = ("{prefix}_field_policy.pt", "{prefix}_keeper_policy.pt")
OBS_STRIDE = 5
ROLE_LABELS = ("GK", "BALL", "CHSE", "1stP", "2ndP", "COVR", "STUN", "LNGE")
VECTOR_STATS = ("score", "team_passes", "team_tackles", "team_saves", "shots", "team_assists", "possession_frames")
SCALAR_STATS = (
    "goals", "own_goals", "completed_passes", "through_balls", "wall_passes", "interceptions",
    "successful_tackles", "failed_tackles", "keeper_saves", "field_5s_violations", "keeper_5s_violations",
    "stationary_ball_frames", "assists",
)
REPLAY_KEEP_THRESHOLD = 1e9


@dataclass(frozen=True)
class EvalSpec:
    """One evaluation: which policies play, how they act and which seeded matches are run."""

    checkpoint_dir: Optional[str] = None
    opponent: str = "self"
    mode: str = "sampled"
    n: int = 8
    seed: int = 1
    sigma_scale: float = 1.0
    swap: bool = False
    breakdown: bool = False
    store_obs: bool = False
    workers: int = 1
    max_steps: Optional[int] = None

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.opponent not in FIXED_OPPONENTS and not self.opponent.startswith("frozen:"):
            raise ValueError(f"opponent must be one of {FIXED_OPPONENTS} or frozen:DIR, got {self.opponent!r}")
        if self.n <= 0:
            raise ValueError(f"n must be positive, got {self.n}")
        if self.sigma_scale < 0.0:
            raise ValueError(f"sigma_scale must be non-negative, got {self.sigma_scale}")
        if self.workers <= 0:
            raise ValueError(f"workers must be positive, got {self.workers}")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")
        for path in self.required_files():
            if not path.is_file():
                raise FileNotFoundError(f"missing policy file: {path}")

    @property
    def opponent_dir(self) -> Optional[str]:
        return self.opponent.split(":", 1)[1] if self.opponent.startswith("frozen:") else None

    def policy_dirs(self) -> List[str]:
        """Directories the evaluation reads policies from (empty when both teams are scripted)."""
        dirs: List[str] = []
        if self.opponent not in BOT_ONLY_OPPONENTS:
            if not self.checkpoint_dir:
                raise ValueError(f"checkpoint_dir is required unless the opponent is one of {BOT_ONLY_OPPONENTS}")
            dirs.append(self.checkpoint_dir)
        if self.opponent_dir:
            dirs.append(self.opponent_dir)
        return dirs

    def team_prefixes(self) -> tuple[str, str]:
        """Checkpoint file prefixes of team A and of the `self` opponent."""
        return ("red", "blue") if self.swap else ("blue", "red")

    def required_files(self) -> List[Path]:
        prefixes = {"scripted2": (), "scripted2:heldout": (), "scripted2:combining": (), "scripted": self.team_prefixes()[:1], "self": self.team_prefixes()}.get(
            self.opponent, self.team_prefixes()[:1]
        )
        files = [Path(d) / pat.format(prefix=pre) for d in self.policy_dirs()[:1] for pre in prefixes for pat in POLICY_FILES]
        if self.opponent_dir:
            files += [Path(self.opponent_dir) / pat.format(prefix="red") for pat in POLICY_FILES]
        return files


def check_output_dir(out_dir: Path | str, protected: Sequence[Path | str]) -> Path:
    """Return the resolved `out_dir`, refusing a location inside a checkpoint or replay directory."""
    out = Path(out_dir).resolve()
    guarded = [Path(p).resolve() for p in protected]
    for root in (REPO_ROOT, Path.cwd()):
        guarded += [(root / "checkpoints").resolve(), (root / "replays").resolve()]
    for g in guarded:
        if out == g or g in out.parents:
            raise ValueError(f"refusing to write traces inside {g}")
    return out


def _linear_layers(module) -> List[tuple]:
    layers = [(m.weight, m.bias) for m in module if isinstance(m, torch.nn.Linear)]
    if len(layers) != 3:
        raise ValueError(f"expected three linear layers, found {len(layers)}")
    return layers


def _mlp(x, layers, squash_output: bool):
    """Forward pass of a 3-layer tanh network by direct functional calls (bit-identical to the module)."""
    for i, (weight, bias) in enumerate(layers):
        x = F.linear(x, weight, bias)
        if i < 2 or squash_output:
            x = torch.tanh(x)
    return x


class TeamPolicy:
    """A team's shared field and keeper networks with batched forward passes.

    `head` is 0 for `gaussian4`, 1 for `hybrid5` and 3 for `hybrid7`; a team's two networks share one head.
    """

    def __init__(self, directory: str, prefix: str, opponent_is_bot: bool = False) -> None:
        from football_rl.migrations import adapt_policy_weights
        from football_rl.policy import (
            ActorCritic,
            central_state_dim_of_weights,
            obs_mark_cue_of_weights,
            obs_pass_cue_of_weights,
            obs_tackle_clearance_fix_of_weights,
            policy_head_of_weights,
            throttle_gain_of_weights,
        )

        base = Path(directory)
        self.opponent_is_bot = bool(opponent_is_bot)
        self.heads = []
        self.fire_bounds = []
        kinds = set()
        central_dims = set()
        clearance_fixes = set()
        self.throttle_gains = {}      # first seat of the network's slice -> its gain
        for pattern, slot in ((POLICY_FILES[1], slice(0, 1)), (POLICY_FILES[0], slice(1, 6))):
            weights = torch.load(base / pattern.format(prefix=prefix), map_location="cpu", weights_only=True)
            kind = policy_head_of_weights(weights) or "gaussian4"
            kinds.add(kind)
            central_dims.add(central_state_dim_of_weights(weights))
            clearance_fix = obs_tackle_clearance_fix_of_weights(weights)
            clearance_fixes.add(clearance_fix)
            net = ActorCritic(
                policy_head=kind,
                central_state_dim=central_state_dim_of_weights(weights),
                obs_tackle_clearance_fix=clearance_fix,
                obs_mark_cue=obs_mark_cue_of_weights(weights),
                obs_pass_cue=obs_pass_cue_of_weights(weights),
                throttle_gain=throttle_gain_of_weights(weights),
            )
            self.throttle_gains[slot.start] = net.throttle_gain_value
            net.load_state_dict(adapt_policy_weights(weights, net.obs_dim, net.central_state_dim))
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            if slot.stop == 6:
                self.obs_mark_cue, self.obs_pass_cue = net.mark_cue, net.pass_cue    # the field network's: a keeper observes no cue
            self.heads.append((slot, _linear_layers(net.actor_mean), _linear_layers(net.critic), net.actor_logstd.exp()))
            self.fire_bounds.append((net.fire_prob_floor, net.fire_logit_bound) if net.hybrid else None)
        if len(kinds) != 1:
            raise ValueError(f"the field and keeper networks of {base} / {prefix} use different policy heads: {sorted(kinds)}")
        if len(central_dims) != 1:
            raise ValueError(f"the field and keeper critics of {base} / {prefix} read different central widths: {sorted(central_dims)}")
        if len(clearance_fixes) != 1:
            raise ValueError(
                f"the field and keeper networks of {base} / {prefix} disagree on obs_tackle_clearance_fix"
            )
        self.head = {"hybrid5": 1, "hybrid7": 3}.get(kinds.pop(), 0)
        self.central_dim = central_dims.pop()
        self.obs_tackle_clearance_fix = clearance_fixes.pop()

    def forward(self, obs, cen, slot, actor, critic):
        """Return `(mean, value)` of one network for its slice of the team."""
        o = torch.as_tensor(obs[slot])
        c = torch.as_tensor(cen[slot])
        return _mlp(o, actor, True), _mlp(torch.cat([o, c], dim=-1), critic, False).squeeze(-1)

    def _act_hybrid(
        self, obs, cen, mode, sigma_scale, gen, slot, actor, critic, std, bounds, actions, means, values,
        aim_out=None, kick_target_out=None, free_p_out=None,
    ):
        from football_rl.config import DEFAULT_CONFIG
        from football_rl.policy import (
            KICK_TARGET_FREE,
            fire_probability,
            kick_targets,
            sample_kick_target,
            to_env_actions,
        )

        o = torch.as_tensor(obs[slot])
        c = torch.as_tensor(cen[slot])
        z = _mlp(o, actor, False)
        values[slot] = _mlp(torch.cat([o, c], dim=-1), critic, False).squeeze(-1).numpy()
        is_hybrid7 = self.head == 3
        n_gauss = 4 if is_hybrid7 else 3
        mean3 = torch.tanh(z[:, :n_gauss])
        gain = self.throttle_gains[slot.start]
        if gain != 1.0:
            mean3[:, 0] *= gain
        floor, bound = bounds
        p_kick = fire_probability(z[:, n_gauss], floor, bound)
        p_spec = fire_probability(z[:, n_gauss + 1], floor, bound)
        noise = torch.randn(mean3.shape, generator=gen)
        uniform = torch.rand((mean3.shape[0], 2), generator=gen)
        sampled3 = mean3 + sigma_scale * std * noise
        if mode == "greedy":
            gaussian = mean3
            kick, spec = p_kick > 0.5, p_spec > 0.5
        else:
            gaussian = sampled3 if mode == "sampled" else mean3
            kick, spec = uniform[:, 0] < p_kick, uniform[:, 1] < p_spec
        if is_hybrid7:
            target_logits = z[:, 6:]
            ready, valid, _ = kick_targets(o)
            t = sample_kick_target(target_logits, valid, deterministic=(mode == "greedy"), generator=gen)
            policy_action = torch.cat(
                [
                    gaussian,
                    t.to(gaussian.dtype).unsqueeze(-1),
                    kick.to(gaussian.dtype).unsqueeze(-1),
                    spec.to(gaussian.dtype).unsqueeze(-1),
                ],
                dim=1,
            )
            actions[slot] = to_env_actions(
                policy_action.numpy(), DEFAULT_CONFIG.mechanics.kick_trigger_threshold, obs=obs[slot]
            )
            ready_np = ready.numpy()
            if kick_target_out is not None:
                kick_target_out[slot] = np.where(kick.numpy() & ready_np, t.numpy(), -1).astype(np.int8)
            if free_p_out is not None:
                probs = F.softmax(target_logits.masked_fill(~valid, float("-inf")), dim=-1)
                free_p_out[slot] = np.where(ready_np, probs[:, KICK_TARGET_FREE].numpy(), np.nan).astype(np.float32)
        else:
            policy_action = torch.cat(
                [gaussian, kick.to(gaussian.dtype).unsqueeze(-1), spec.to(gaussian.dtype).unsqueeze(-1)], dim=1
            )
            actions[slot] = to_env_actions(
                policy_action.numpy(), DEFAULT_CONFIG.mechanics.kick_trigger_threshold
            )
        means[slot] = torch.cat(
            [mean3[:, :2], (2.0 * p_kick - 1.0).unsqueeze(-1), (2.0 * p_spec - 1.0).unsqueeze(-1)], dim=1
        ).numpy()
        if aim_out is not None and is_hybrid7:
            aim_out[slot] = mean3[:, 3].numpy()

    def act(self, obs, cen, mode: str, sigma_scale: float, gen, aim_out=None, kick_target_out=None, free_p_out=None):
        """Return `(actions (6,4), values (6,), means (6,4))` for the team's six slots.

        `aim_out` (6,), `kick_target_out` (6,) and `free_p_out` (6,), when given, receive the aim means, target index
        and FREE probability of `hybrid7` slots. Other slots are unchanged.
        """
        actions = np.empty((6, 4), dtype=np.float32)
        values = np.empty(6, dtype=np.float32)
        means = np.empty((6, 4), dtype=np.float32)
        if self.central_dim > cen.shape[-1]:
            # The critic's last input is 1 against a scripted bot and 0 otherwise.
            flag = np.full((*cen.shape[:-1], self.central_dim - cen.shape[-1]), float(self.opponent_is_bot), dtype=cen.dtype)
            cen = np.concatenate([cen, flag], axis=-1)
        with torch.inference_mode():
            for (slot, actor, critic, std), bounds in zip(self.heads, self.fire_bounds):
                if bounds is not None:
                    self._act_hybrid(
                        obs, cen, mode, sigma_scale, gen, slot, actor, critic, std, bounds, actions, means, values,
                        aim_out, kick_target_out, free_p_out,
                    )
                    continue
                mean, value = self.forward(obs, cen, slot, actor, critic)
                noise = torch.randn(mean.shape, generator=gen)
                sampled = mean + sigma_scale * std * noise
                if mode == "greedy":
                    chosen = mean
                elif mode == "mixed":
                    chosen = torch.cat([mean[:, :2], sampled[:, 2:]], dim=1)
                else:
                    chosen = sampled
                actions[slot] = chosen.numpy()
                means[slot] = mean.numpy()
                values[slot] = value.numpy()
        return actions, values, means


def _build_env(spec: EvalSpec, replay_dir: str):
    from football_rl.config import DEFAULT_CONFIG
    from football_rl.env import FootballParallelEnv

    cfg = replace(
        DEFAULT_CONFIG,
        replay=replace(
            DEFAULT_CONFIG.replay,
            enable_recording=bool(spec.breakdown),
            interest_threshold=REPLAY_KEEP_THRESHOLD,
            save_dir=replay_dir,
        ),
    )
    return FootballParallelEnv(config=cfg)


def team_obs_flags(team_a: Optional[TeamPolicy], team_b: Optional[TeamPolicy]) -> tuple[bool, bool]:
    """`(team A, team B)` tackle-readiness flags for `env._team_obs_tackle_clearance_fix`; a bot team reads False."""
    return tuple(t is not None and t.obs_tackle_clearance_fix for t in (team_a, team_b))


def team_cue_flags(team_a: Optional[TeamPolicy], team_b: Optional[TeamPolicy]) -> tuple[bool, bool]:
    """`(team A, team B)` marking-cue flags for `env._team_obs_mark_cue`; a bot team reads False."""
    return tuple(t is not None and t.obs_mark_cue for t in (team_a, team_b))


def team_pass_cue_flags(team_a: Optional[TeamPolicy], team_b: Optional[TeamPolicy]) -> tuple[bool, bool]:
    """The same for the pass cue and `env._team_obs_pass_cue`."""
    return tuple(t is not None and t.obs_pass_cue for t in (team_a, team_b))


def _load_policies(spec: EvalSpec):
    if spec.opponent in BOT_ONLY_OPPONENTS:
        return None, None
    first, second = spec.team_prefixes()
    team_a = TeamPolicy(spec.checkpoint_dir, first, opponent_is_bot=spec.opponent in ("scripted", "heldout", "combining"))
    if spec.opponent == "self":
        team_b = TeamPolicy(spec.checkpoint_dir, second)
    elif spec.opponent.startswith("frozen:"):
        team_b = TeamPolicy(spec.opponent_dir, "red")
    else:
        team_b = None
    return team_a, team_b


def _alloc(steps: int, with_obs: bool, with_breakdown: bool) -> Dict[str, np.ndarray]:
    f32, i8, i32 = np.float32, np.int8, np.int32
    shapes = {
        "pos": ((12, 2), f32), "vel": ((12, 2), f32), "ang": ((12,), f32), "ball": ((2,), f32), "bvel": ((2,), f32),
        "holder": ((), i8), "inflight": ((), i8), "lastteam": ((), i8), "half": ((), i8), "side": ((2,), i8),
        "box": ((2,), f32), "hold_t": ((), f32),
        "act": ((12, 4), f32), "mean": ((12, 4), f32), "val": ((12,), f32), "rew": ((12,), f32), "lastkick": ((12,), f32),
        "aim_mean": ((12,), f32), "kick_target": ((12,), i8), "free_p": ((12,), f32),
    }
    for name in VECTOR_STATS:
        shapes["s_" + name] = ((2,), i32)
    for name in SCALAR_STATS:
        shapes["s_" + name] = ((), i32)
    if with_breakdown:
        shapes.update({"bd": ((12, 5), f32), "role": ((12,), i8), "phi": ((12,), f32)})
    out = {k: np.zeros((steps,) + shp, dt) for k, (shp, dt) in shapes.items()}
    out["aim_mean"][:] = np.nan
    out["kick_target"][:] = -1
    out["free_p"][:] = np.nan
    if with_obs:
        from football_rl.config import CENTRAL_STATE_DIM, OBS_DIM

        n_obs = (steps + OBS_STRIDE - 1) // OBS_STRIDE
        out["obs_s"] = np.zeros((n_obs, 12, OBS_DIM), f32)
        out["cen_s"] = np.zeros((n_obs, 12, CENTRAL_STATE_DIM), f32)
    return out


class Session:
    """Policies of one evaluation, reusable for any number of matches of its spec.

    Every match runs in a freshly constructed environment, so it never depends on the matches played
    before it. Torch runs single-threaded while a session is open: the intra-op thread count changes the
    floating-point summation order of the matrix products and with it the sampled trajectories.
    """

    def __init__(self, spec: EvalSpec) -> None:
        spec.validate()
        self.spec = spec
        self._threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.replay_dir = tempfile.mkdtemp(prefix="harness_replays_") if spec.breakdown else None
        self.policies = _load_policies(spec)

    def close(self) -> None:
        torch.set_num_threads(self._threads)
        if self.replay_dir:
            shutil.rmtree(self.replay_dir, ignore_errors=True)
            self.replay_dir = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def play(self, idx: int) -> Dict[str, np.ndarray]:
        env = _build_env(self.spec, self.replay_dir or tempfile.gettempdir())
        return _play(self.spec, idx, env, self.policies)


def play_match(spec: EvalSpec, idx: int) -> Dict[str, np.ndarray]:
    """Play match `idx` of `spec` in a fresh environment and return its trace."""
    with Session(spec) as session:
        return session.play(idx)


def _scripted_bots(opponent: str):
    """`(team A bot, team B bot)` that act for a team without a network; `scripted_actions` unless the opponent names the held-out bot."""
    from football_rl.baselines import combining_actions, passing_actions, scripted_actions

    return {
        "heldout": (scripted_actions, passing_actions),
        "scripted2:heldout": (passing_actions, scripted_actions),
        "combining": (scripted_actions, combining_actions),
        "scripted2:combining": (combining_actions, scripted_actions),
    }.get(opponent, (scripted_actions, scripted_actions))


def _play(spec: EvalSpec, idx: int, env, policies) -> Dict[str, np.ndarray]:
    bot_a, bot_b = _scripted_bots(spec.opponent)
    team_a, team_b = policies
    match_seed = spec.seed * 1000 + idx
    gen = torch.Generator().manual_seed(match_seed)
    env._team_obs_tackle_clearance_fix = team_obs_flags(team_a, team_b)
    env._team_obs_mark_cue = team_cue_flags(team_a, team_b)
    env._team_obs_pass_cue = team_pass_cue_flags(team_a, team_b)
    env.reset(seed=match_seed, options={"match_id": match_seed} if "combining" in spec.opponent else None)
    obs = env._get_observations_array()
    cen = env.get_centralized_state()
    horizon = int(env.cfg.physics.max_rl_steps)
    if spec.max_steps is not None:
        horizon = min(horizon, int(spec.max_steps))
    tr = _alloc(horizon, spec.store_obs, spec.breakdown)
    steps = 0
    for t in range(horizon):
        aim = tr["aim_mean"][t]
        kt = tr["kick_target"][t]
        fp = tr["free_p"][t]
        if team_a is None:
            act_a, val_a = bot_a(env, 0), np.zeros(6, np.float32)
            mean_a = act_a
        else:
            act_a, val_a, mean_a = team_a.act(
                obs[:6], cen[:6], spec.mode, spec.sigma_scale, gen,
                aim_out=aim[:6], kick_target_out=kt[:6], free_p_out=fp[:6],
            )
        if team_b is None:
            act_b, val_b = bot_b(env, 1), np.zeros(6, np.float32)
            mean_b = act_b
        else:
            act_b, val_b, mean_b = team_b.act(
                obs[6:], cen[6:], spec.mode, spec.sigma_scale, gen,
                aim_out=aim[6:], kick_target_out=kt[6:], free_p_out=fp[6:],
            )
        act = np.concatenate([act_a, act_b])
        val = np.concatenate([val_a, val_b])
        if spec.store_obs and t % OBS_STRIDE == 0:
            tr["obs_s"][t // OBS_STRIDE] = obs
            tr["cen_s"][t // OBS_STRIDE] = cen
        tr["pos"][t] = env.player_pos
        tr["vel"][t] = env.player_vel
        tr["ang"][t] = env.player_angle
        tr["ball"][t] = env.ball_pos
        tr["bvel"][t] = env.ball_vel
        tr["holder"][t] = -1 if env.ball_holder is None else env.ball_holder
        tr["inflight"][t] = env.ball_kicked_in_flight
        tr["lastteam"][t] = -1 if env.last_ball_team is None else env.last_ball_team
        tr["box"][t] = env.active_box_radius
        tr["half"][t] = env.current_half
        tr["side"][t] = env.team_side
        tr["hold_t"][t] = env.ball_hold_timer
        tr["act"][t] = np.clip(act, -1.0, 1.0)
        tr["mean"][t] = np.clip(np.concatenate([mean_a, mean_b]), -1.0, 1.0)
        tr["val"][t] = val
        obs, cen, rew, done, _ = env.step_array(act, val)
        tr["rew"][t] = rew
        tr["lastkick"][t] = env.last_kick_time
        stats = env.stats
        for name in VECTOR_STATS:
            tr["s_" + name][t] = stats[name]
        for name in SCALAR_STATS:
            tr["s_" + name][t] = stats.get(name, 0)
        if spec.breakdown:
            tr["bd"][t] = [
                [d["r_ball_adv"], d["r_pot_i"], d["phi_role"], d["phi_crowd"], d["r_sparse"]]
                for d in env.last_rew_breakdown
            ]
            tr["role"][t] = [ROLE_LABELS.index(s) for s in env.last_role_states]
            tr["phi"][t] = env._phi_curr
        steps = t + 1
        if done:
            break
    n_obs = (steps + OBS_STRIDE - 1) // OBS_STRIDE
    trace = {k: (v[:n_obs] if k in ("obs_s", "cen_s") else v[:steps]) for k, v in tr.items()}
    trace["final_score"] = np.array(env.stats["score"], dtype=np.int32)
    trace["n_steps"] = np.array(steps)
    trace["head"] = np.array([0 if t is None else t.head for t in (team_a, team_b)], dtype=np.int8)
    if 3 not in trace["head"]:
        del trace["aim_mean"]
        del trace["kick_target"]
        del trace["free_p"]
    return trace


# ----------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------
_WORKER_SESSION: Optional[Session] = None


def _init_worker(spec: EvalSpec) -> None:
    global _WORKER_SESSION
    _WORKER_SESSION = Session(spec)


def _play_in_worker(idx: int):
    t0 = time.time()
    trace = _WORKER_SESSION.play(idx)
    return idx, trace, time.time() - t0


def iter_matches(spec: EvalSpec) -> Iterator[tuple[int, Dict[str, np.ndarray], float]]:
    """Yield `(match_index, trace, seconds)` in match order; matches run in `spec.workers` processes."""
    spec.validate()
    if spec.workers == 1 or spec.n == 1:
        with Session(spec) as session:
            for idx in range(spec.n):
                t0 = time.time()
                trace = session.play(idx)
                yield idx, trace, time.time() - t0
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(spec.workers, spec.n), initializer=_init_worker, initargs=(spec,)) as pool:
        yield from pool.imap(_play_in_worker, range(spec.n), chunksize=1)


def run_matches(spec: EvalSpec) -> List[Dict[str, np.ndarray]]:
    """Play all matches of `spec` and return their traces in match order."""
    return [trace for _, trace, _ in iter_matches(spec)]


def save_trace(trace: Dict[str, np.ndarray], out_dir: Path, idx: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"m{idx:03d}.npz"
    np.savez_compressed(path, **trace)
    return path


def save_traces(traces: Sequence[Dict[str, np.ndarray]], out_dir: Path | str, protected: Sequence[Path | str] = ()) -> Path:
    """Write `m000.npz, m001.npz, ...` into `out_dir` after checking that it is not a protected location."""
    out = check_output_dir(out_dir, protected)
    for idx, trace in enumerate(traces):
        save_trace(trace, out, idx)
    return out


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint-dir", default=str(REPO_ROOT / "checkpoints"), help="directory with blue_*/red_* policies (read only)")
    ap.add_argument("--opp", default="self", help="self | scripted | heldout | scripted2 | scripted2:heldout | frozen:DIR")
    ap.add_argument("--mode", default="sampled", choices=MODES)
    ap.add_argument("--n", type=int, default=8, help="number of matches")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sigma-scale", type=float, default=1.0, help="multiplier on the policy standard deviation")
    ap.add_argument("--swap", action="store_true", help="team A plays the red_* policies, team B the blue_* ones")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--store-obs", action="store_true", help="also store observations of every 5th decision")
    ap.add_argument("--breakdown", action="store_true", help="record the reward breakdown (enables environment recording)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop each match after this many decisions")
    ap.add_argument("--out-dir", required=True, help="directory receiving m000.npz, m001.npz, ...")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    spec = EvalSpec(
        checkpoint_dir=args.checkpoint_dir,
        opponent=args.opp,
        mode=args.mode,
        n=args.n,
        seed=args.seed,
        sigma_scale=args.sigma_scale,
        swap=args.swap,
        breakdown=args.breakdown,
        store_obs=args.store_obs,
        workers=args.workers,
        max_steps=args.max_steps,
    )
    out = check_output_dir(args.out_dir, spec.policy_dirs())
    started = time.time()
    scores, elapsed = [], []
    for idx, trace, seconds in iter_matches(spec):
        save_trace(trace, out, idx)
        scores.append(trace["final_score"])
        elapsed.append(seconds)
    wall = time.time() - started
    scores_arr = np.array(scores, dtype=np.float64)
    print(
        f"harness: n={len(scores)} opp={spec.opponent} mode={spec.mode} seed={spec.seed} "
        f"mean goals A={scores_arr[:, 0].mean():.3f} B={scores_arr[:, 1].mean():.3f} "
        f"total={scores_arr.sum(1).mean():.3f} | {np.mean(elapsed):.1f} s/match, wall {wall:.0f} s -> {out}"
    )
    return 0


if __name__ == "__main__":  # required: spawned workers re-import this module
    raise SystemExit(main())
