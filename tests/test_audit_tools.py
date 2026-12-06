"""Specification tests for the read-only audit tooling in tools/audit/.

All expected values are hand-computed from tiny synthetic replay / history /
source fixtures. No production formulas are re-implemented here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.audit import frame_inspect, orphan_scan, perf_profile, training_progress  # noqa: E402

# ----------------------------------------------------------------------------
# Synthetic replay fixture helpers
# ----------------------------------------------------------------------------
# Team A (indices 0..5) defends the left goal in half 1; team B (6..11) the right.
# Slot order per team: GK, D1, D2, M1, M2, ST.
DEFAULT_A = [(40, 420), (300, 300), (300, 540), (500, 300), (500, 540), (650, 420)]
DEFAULT_B = [(1360, 420), (1100, 540), (1100, 300), (900, 540), (900, 300), (750, 420)]
FAR_BALL = (700.0, 30.0)  # far from every default player position


def make_frame(
    idx: int,
    positions: Optional[Sequence[Sequence[float]]] = None,
    ball: Sequence[float] = FAR_BALL,
    holder: Optional[int] = None,
    team_side: Sequence[int] = (0, 1),
    half: int = 1,
    role_state: Optional[List[str]] = None,
    passes: Sequence[int] = (0, 0),
    events: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    pos = list(positions) if positions is not None else DEFAULT_A + DEFAULT_B
    players = []
    for p_i, (x, y) in enumerate(pos):
        flags = 1 if holder == p_i else 0
        players.append([float(x), float(y), 0.0, flags, 0.0, 0.0])
    ball_team = -1 if holder is None else (0 if holder < 6 else 1)
    return {
        "frame": idx + 1,
        "time": round((idx + 1) / 60.0, 3),
        "half": half,
        "team_side": list(team_side),
        "box_radii": [195.0, 195.0],
        "players": players,
        "ball": [float(ball[0]), float(ball[1]), ball_team, 0.0, 0.0],
        "player_rewards": [0.0] * 12,
        "role_state": role_state,
        "grad_phi": None,
        "role_targets": None,
        "actions": None,
        "rew_breakdown": None,
        "stats": {"passes": list(passes)},
        "events": events or [],
    }


def make_replay(frames: List[Dict[str, Any]], match_id: int = 7, generation: int = 3) -> Dict[str, Any]:
    return {
        "metadata": {
            "match_id": match_id,
            "generation": generation,
            "physics_hz": 60,
            "field_width": 1400.0,
            "field_height": 840.0,
            "goal_y_min": 320.0,
            "goal_y_max": 520.0,
            "keeper_box_radius": 195.0,
            "player_radius": 18.0,
            "ball_radius": 10.0,
        },
        "frames": frames,
    }


def with_moves(moves: Dict[int, Sequence[float]]) -> List[Sequence[float]]:
    pos = list(DEFAULT_A + DEFAULT_B)
    for k, v in moves.items():
        pos[k] = v
    return pos


# ----------------------------------------------------------------------------
# training_progress
# ----------------------------------------------------------------------------
def _hist_match(gen: int, interest: float, goals: int, passes: int, shots: Any, tackles: int, saves: int,
                loose: float, stat: int) -> Dict[str, Any]:
    return {
        "generation": gen, "interest_score": interest, "goals": goals, "completed_passes": passes,
        "shots": shots, "successful_tackles": tackles, "keeper_saves": saves,
        "true_possession_pct": [10.0, 10.0, loose], "stationary_ball_frames": stat,
    }


class TestTrainingProgress:
    def test_buckets_hand_computed(self) -> None:
        hist = {"matches": [
            _hist_match(1, 10.0, 1, 2, [1, 1], 3, 0, 80.0, 100),
            _hist_match(1, 20.0, 3, 4, [2, 0], 5, 2, 90.0, 300),
            _hist_match(2, 60.0, 2, 0, [0, 0], 1, 1, 70.0, 200),
            _hist_match(3, 5.0, 0, 1, [1, 0], 0, 0, 50.0, 0),
        ]}
        rows = training_progress.bucket_progress(hist, bucket=2)
        assert [(r["gen_start"], r["gen_end"], r["n"]) for r in rows] == [(1, 2, 3), (3, 3, 1)]
        r0 = rows[0]
        assert r0["interest_mean"] == pytest.approx(30.0)
        assert r0["interest_median"] == pytest.approx(20.0)
        assert r0["interest_max"] == pytest.approx(60.0)
        assert r0["goals"] == pytest.approx(2.0)
        assert r0["passes"] == pytest.approx(2.0)
        assert r0["shots"] == pytest.approx(4.0 / 3.0)  # (2 + 2 + 0) / 3
        assert r0["tackles"] == pytest.approx(3.0)
        assert r0["saves"] == pytest.approx(1.0)
        assert r0["loose_pct"] == pytest.approx(80.0)
        assert r0["stationary_frames"] == pytest.approx(200.0)

    def test_empty_history_and_missing_keys(self) -> None:
        assert training_progress.bucket_progress({"matches": []}, bucket=100) == []
        assert training_progress.bucket_progress({}, bucket=100) == []
        rows = training_progress.bucket_progress({"matches": [{"generation": 4, "interest_score": 1.0, "shots": 3}]},
                                                 bucket=10)
        assert rows[0]["shots"] == pytest.approx(3.0)  # scalar shots accepted
        assert rows[0]["goals"] == pytest.approx(0.0)
        assert rows[0]["loose_pct"] is None

    def test_generation_range_filter_and_bucket_validation(self) -> None:
        hist = {"matches": [_hist_match(g, float(g), 0, 0, [0, 0], 0, 0, 0.0, 0) for g in range(1, 11)]}
        rows = training_progress.bucket_progress(hist, bucket=5, gen_min=3, gen_max=7)
        assert [(r["gen_start"], r["gen_end"], r["n"]) for r in rows] == [(3, 7, 5)]
        with pytest.raises(ValueError):
            training_progress.bucket_progress(hist, bucket=0)


# ----------------------------------------------------------------------------
# frame_inspect
# ----------------------------------------------------------------------------
class TestFrameInspect:
    def test_close_pairs_inclusive_threshold_and_deterministic_tie_order(self) -> None:
        pos = with_moves({1: (300, 300), 2: (300, 336), 3: (336, 300)})  # D1-D2 = 36, D1-M1 = 36 (tie)
        rep = make_replay([make_frame(0, positions=pos)])
        out = frame_inspect.inspect_frame(rep["frames"][0], close_threshold=36.0)
        pairs = [(p["i"], p["j"], p["dist"]) for p in out["close_pairs"]]
        assert pairs[:2] == [(1, 2, pytest.approx(36.0)), (1, 3, pytest.approx(36.0))]

    def test_player_on_ball_has_no_facing_cosine_and_missing_telemetry_is_none(self) -> None:
        pos = with_moves({5: (700, 30)})
        out = frame_inspect.inspect_frame(make_frame(0, positions=pos, ball=(700, 30)))
        st = out["players"][5]
        assert st["d_ball"] == pytest.approx(0.0)
        assert st["cos_to_ball"] is None
        assert st["grad"] is None and st["action"] is None and st["role_state"] is None
        assert st["slot"] == "ST" and st["team"] == 0

    def test_facing_cosine_and_holder_flag(self) -> None:
        pos = with_moves({3: (600, 30)})
        f = make_frame(0, positions=pos, ball=(700, 30), holder=3)
        out = frame_inspect.inspect_frame(f)
        assert out["players"][3]["cos_to_ball"] == pytest.approx(1.0)  # angle 0 faces +x toward ball
        assert out["players"][3]["holder"] is True
        assert out["ball"]["holder"] == 3

    def test_frame_index_out_of_range_raises(self) -> None:
        rep = make_replay([make_frame(0)])
        with pytest.raises(IndexError):
            frame_inspect.get_frame(rep, 5)
        with pytest.raises(IndexError):
            frame_inspect.get_frame(make_replay([]), 0)

    def test_viewer_index_maps_through_cinematic_timeline(self) -> None:
        frames = [make_frame(i) for i in range(5)]
        rep = make_replay(frames)
        fr, raw = frame_inspect.get_frame(rep, 3, viewer=True)
        assert raw == 3  # no transition events -> identity mapping
        frames[2]["events"] = [{"type": "GOAL!", "team": 0, "agent": "a_atk_1"}]
        fr, raw = frame_inspect.get_frame(make_replay(frames), 4 + 270, viewer=True)
        assert fr["frame"] == frames[4]["frame"]
        assert raw == 4


# ----------------------------------------------------------------------------
# orphan_scan
# ----------------------------------------------------------------------------
CFG_SRC = '''
from dataclasses import dataclass, field

@dataclass(frozen=True)
class MechCfg:
    used_a: float = 28.0
    unused_b: float = 5.0
    pass_threat_weight: float = 6.0
    pass_threat_coeff: float = 6.0
    flag: bool = True
    zero_x: float = 0.0
    zero_y: float = 0.0
    test_only: float = 3.5

DEFAULT = MechCfg()
'''

MOD_SRC = '''
import numpy as np

class Env:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dead_timer = np.zeros(2)
        self.live = 1.0
        self.buf = [0]
        self.out_only = np.zeros(2)
        self.out_dest = np.zeros(2)

    def step(self):
        self.dead_timer[0] = 1.0
        self.dead_timer.fill(0.0)
        self.dead_timer += 1.0
        np.maximum(0.0, self.out_only, out=self.out_only)
        np.maximum(0.0, self.live, out=self.out_dest)
        x = self.cfg.used_a + getattr(self.cfg, "pass_threat_weight", 0)
        self.buf.append(2)
        return x + self.live + self.buf[0]

    step_alias = step
'''


class TestOrphanScan:
    def _pkg(self, tmp_path: Path) -> Path:
        pkg = tmp_path / "pkg"
        (pkg / "tests").mkdir(parents=True)
        (pkg / "config.py").write_text(CFG_SRC)
        (pkg / "module.py").write_text(MOD_SRC)
        (pkg / "tests" / "test_x.py").write_text("def test_a(cfg):\n    assert cfg.test_only\n")
        return pkg

    def test_unread_config_fields_and_test_only_reads(self, tmp_path: Path) -> None:
        res = orphan_scan.scan(self._pkg(tmp_path))
        assert sorted(res["unread_config_fields"]) == [
            "MechCfg.flag", "MechCfg.pass_threat_coeff", "MechCfg.unused_b", "MechCfg.zero_x", "MechCfg.zero_y",
        ]
        assert res["config_fields_read_only_in_tests"] == ["MechCfg.test_only"]

    def test_write_only_attributes_treat_subscript_mutator_augassign_and_out_kw_as_writes(self, tmp_path: Path) -> None:
        res = orphan_scan.scan(self._pkg(tmp_path))
        # out_only appears both as positional input (a read) and out= target, so it is read;
        # out_dest is only ever an out= target, so it is write-only.
        assert res["write_only_attributes"] == ["Env.dead_timer", "Env.out_dest"]

    def test_duplicate_value_groups_exclude_trivial_values(self, tmp_path: Path) -> None:
        res = orphan_scan.scan(self._pkg(tmp_path))
        groups = res["duplicate_value_groups"]
        assert len(groups) == 1
        g = groups[0]
        assert g["class"] == "MechCfg" and g["value"] == 6.0
        assert g["fields"] == ["pass_threat_coeff", "pass_threat_weight"]
        assert g["similarity"] == pytest.approx(0.5)

    def test_unreferenced_class_alias_is_reported(self, tmp_path: Path) -> None:
        res = orphan_scan.scan(self._pkg(tmp_path))
        assert res["unused_class_aliases"] == ["Env.step_alias"]

    def test_missing_config_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            orphan_scan.scan(tmp_path)

    def test_real_codebase_reports_are_consistent_with_source_text(self) -> None:
        """Every reported write-only attribute must never appear in a plain read form anywhere in the package."""
        src_dir = REPO_ROOT / "football_rl"
        res = orphan_scan.scan(src_dir)
        assert res["files_scanned"] > 5
        text = "\n".join(p.read_text() for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts)
        for item in res["write_only_attributes"]:
            attr = item.split(".", 1)[1]
            assert f"self.{attr}" in text  # it is written somewhere
            assert not re.search(rf'(getattr|hasattr)\([^)]*["\']{attr}["\']', text)  # no string-based reads
        for item in res["unread_config_fields"]:
            field_name = item.split(".", 1)[1]
            assert f".{field_name}" not in text.replace(f"{field_name}:", "")


# ----------------------------------------------------------------------------
# perf_profile
# ----------------------------------------------------------------------------
class TestPerfProfile:
    def test_call_counts_follow_frame_skip_and_recording_flag(self) -> None:
        on = perf_profile.profile_env(steps=3, seed=0, record=True, count_numpy=False)
        off = perf_profile.profile_env(steps=3, seed=0, record=False, count_numpy=False)
        assert on["components"]["_physics_substep"]["calls"] == 12
        assert on["components"]["_compute_potential_shaping"]["calls"] == 3
        assert on["components"]["_record_replay_frame"]["calls"] == 12
        assert off["components"]["_record_replay_frame"]["calls"] == 0
        for comp in on["components"].values():
            assert comp["total_ms"] >= 0.0
        assert on["total_ms_per_step"] > 0.0

    def test_numpy_call_counts_are_seed_deterministic(self) -> None:
        a = perf_profile.profile_env(steps=2, seed=11, record=False, count_numpy=True)
        b = perf_profile.profile_env(steps=2, seed=11, record=False, count_numpy=True)
        assert a["numpy_calls_per_step"] == b["numpy_calls_per_step"]
        assert a["numpy_calls_per_step"] > 0
        assert a["numpy_calls_by_component"] == b["numpy_calls_by_component"]

    def test_invalid_step_count_raises(self) -> None:
        with pytest.raises(ValueError):
            perf_profile.profile_env(steps=0, seed=0)


# ----------------------------------------------------------------------------
# training_progress: matches against the scripted bot
# ----------------------------------------------------------------------------
def _bot_hist_match(gen: int, goals: int, bot: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    m = _hist_match(gen, 10.0, goals, 0, [0, 0], 0, 0, 0.0, 0)
    m["bot"] = bot
    m["pool"] = None
    return m


BOT_TAG = {"bot_team": "B"}


class TestTrainingProgressBotMatches:
    def test_bot_matches_are_counted_and_left_out_of_the_statistics(self) -> None:
        """[RED] Self-play goals 2, 4 and 0 give a bucket mean of 2.0 whatever the bot match's 30 goals; the bucket counts n 3 and n_bot 1."""
        hist = {"matches": [_bot_hist_match(1, 2), _bot_hist_match(1, 4), _bot_hist_match(1, 30, BOT_TAG), _bot_hist_match(2, 0)]}
        row = training_progress.bucket_progress(hist, bucket=2)[0]
        assert (row["n"], row["n_bot"], row["n_pooled"]) == (3, 1, 0)
        assert row["goals"] == pytest.approx(2.0)

    def test_a_bucket_of_bot_matches_only_has_no_statistics_and_the_old_rows_count_none(self) -> None:
        """[RED] A bucket whose matches are all bot matches has n 0 and no statistics; matches without a `bot` field count 0."""
        hist = {"matches": [_bot_hist_match(1, 30, BOT_TAG), _bot_hist_match(1, 25, BOT_TAG), _bot_hist_match(2, 1)]}
        rows = training_progress.bucket_progress(hist, bucket=1)
        assert (rows[0]["n"], rows[0]["n_bot"], rows[0]["goals"]) == (0, 2, None)
        legacy = {"matches": [_hist_match(1, 10.0, 1, 0, [0, 0], 0, 0, 0.0, 0)]}
        assert training_progress.bucket_progress(legacy, bucket=1)[0]["n_bot"] == 0

    def test_takeoff_ignores_bot_matches(self) -> None:
        """[RED] Self-play goals of 1 per generation never reach 5 over a 2-generation window; two bot matches of 30 goals per
        generation would, so the takeoff generation stays None. A generation with only bot matches raises."""
        hist = {"matches": [m for g in (1, 2, 3, 4) for m in (_bot_hist_match(g, 1), _bot_hist_match(g, 30, BOT_TAG), _bot_hist_match(g, 30, BOT_TAG))]}
        summary = training_progress.takeoff_summary(hist, goals=5.0, window=2)
        assert summary["gen"] is None and (summary["first_gen"], summary["last_gen"]) == (1, 4)
        only_bot = {"matches": [_bot_hist_match(1, 1), _bot_hist_match(2, 30, BOT_TAG), _bot_hist_match(3, 1)]}
        with pytest.raises(ValueError, match="generation 2"):
            training_progress.takeoff_summary(only_bot, goals=5.0, window=2)

    def test_the_report_names_the_bot_matches_it_left_out(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """[RED] The bucket line shows `bot=2`, the header and the takeoff note say how many bot matches were excluded."""
        hist = {"matches": [m for g in (1, 2) for m in (_bot_hist_match(g, 3), _bot_hist_match(g, 30, BOT_TAG))]}
        path = tmp_path / "history.json"
        path.write_text(json.dumps(hist))
        assert training_progress.main(["--history", str(path), "--bucket", "2", "--takeoff", "--takeoff-goals", "2", "--takeoff-window", "1"]) == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0] == "training_progress: 2 matches in 1 bucket(s) of 2 gens (2 bot matches excluded)"
        assert "bot=2" in out and "takeoff: self-play matches only (2 bot matches excluded)" in out
        assert "takeoff_gen=1" in out


# ----------------------------------------------------------------------------
# Network loaders: the critic's central width and the "opponent is the bot" flag
# ----------------------------------------------------------------------------
def _flag_checkpoint(directory: Path, central_dim: int, seed: int = 0) -> Path:
    import torch
    from football_rl.policy import ActorCritic

    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    for prefix in ("blue", "red"):
        for kind in ("field", "keeper"):
            torch.save(ActorCritic(central_state_dim=central_dim).state_dict(), directory / f"{prefix}_{kind}_policy.pt")
    return directory


def _team_values(team: Any, seed: int = 0):
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(6, 82)).astype(np.float32)
    cen = rng.normal(size=(6, 54)).astype(np.float32)
    _, values, _ = team.act(obs, cen, "greedy", 1.0, torch.Generator().manual_seed(0))
    return obs, cen, values


def _critic_values(directory: Path, prefix: str, obs: Any, cen: Any, flag: Optional[float]):
    """Values of the four-network team read straight from the state dicts: keeper slot 0, field slots 1-5."""
    import numpy as np
    import torch
    from football_rl.policy import ActorCritic

    out = np.zeros(6, dtype=np.float32)
    for kind, sl in (("keeper", slice(0, 1)), ("field", slice(1, 6))):
        weights = torch.load(directory / f"{prefix}_{kind}_policy.pt", weights_only=True)
        net = ActorCritic(central_state_dim=int(weights["critic.0.weight"].shape[1]) - 82)
        net.load_state_dict(weights)
        c = torch.as_tensor(cen[sl])
        if flag is not None:
            c = torch.cat([c, torch.full((c.shape[0], 1), flag)], dim=-1)
        with torch.no_grad():
            out[sl] = net.get_value(torch.as_tensor(obs[sl]), central_state=c).numpy()
    return out


class TestHarnessLoadersAndTheBotFlag:
    def test_a_137_input_critic_reads_the_flag_as_one_against_a_bot_and_zero_otherwise(self, tmp_path: Path) -> None:
        """[RED] The team's critic values equal the networks' on observation + central state + a flag column that is 1 when the
        opponent is a bot and 0 when it is not, and the two settings give different values."""
        import numpy as np
        from tools.audit import harness

        d = _flag_checkpoint(tmp_path / "c", 55, seed=2)
        obs, cen, against_bot = _team_values(harness.TeamPolicy(str(d), "blue", opponent_is_bot=True))
        _, _, against_team = _team_values(harness.TeamPolicy(str(d), "blue", opponent_is_bot=False))
        np.testing.assert_allclose(against_bot, _critic_values(d, "blue", obs, cen, 1.0), atol=1e-6)
        np.testing.assert_allclose(against_team, _critic_values(d, "blue", obs, cen, 0.0), atol=1e-6)
        assert np.abs(against_bot - against_team).min() > 1e-5

    def test_a_136_input_critic_still_loads_and_ignores_the_opponent_setting(self, tmp_path: Path) -> None:
        """[GUARD] A checkpoint with 136-input critics loads and plays bit-identically whether or not the opponent is a bot."""
        import numpy as np
        from tools.audit import harness

        d = _flag_checkpoint(tmp_path / "c", 54, seed=2)
        obs, cen, a = _team_values(harness.TeamPolicy(str(d), "blue", opponent_is_bot=True))
        _, _, b = _team_values(harness.TeamPolicy(str(d), "blue", opponent_is_bot=False))
        assert np.array_equal(a, b)
        np.testing.assert_allclose(a, _critic_values(d, "blue", obs, cen, None), atol=1e-6)

    def test_any_other_critic_width_is_refused(self, tmp_path: Path) -> None:
        """[GUARD] A critic with 138 inputs does not load."""
        from tools.audit import harness

        d = _flag_checkpoint(tmp_path / "c", 56)
        with pytest.raises(ValueError, match="138"):
            harness.TeamPolicy(str(d), "blue")

    def test_a_team_whose_two_critics_read_different_central_widths_is_refused(self, tmp_path: Path) -> None:
        """[RED] A keeper critic with 137 inputs next to a field critic with 136 does not load as one team."""
        import shutil
        from tools.audit import harness

        flagged = _flag_checkpoint(tmp_path / "flagged", 55)
        plain = _flag_checkpoint(tmp_path / "plain", 54)
        mixed = tmp_path / "mixed"
        mixed.mkdir()
        shutil.copy(flagged / "blue_keeper_policy.pt", mixed / "blue_keeper_policy.pt")
        shutil.copy(plain / "blue_field_policy.pt", mixed / "blue_field_policy.pt")
        with pytest.raises(ValueError, match="central width"):
            harness.TeamPolicy(str(mixed), "blue")

    def test_evaluation_feeds_flag_one_for_scripted_and_heldout_and_zero_for_the_rest(self, tmp_path: Path) -> None:
        """[RED] `_load_policies` marks team A's network as playing a bot for the `scripted` and `heldout` opponents, and not for
        `self`, `frozen:DIR` (whose team B is not marked either)."""
        from tools.audit import harness

        d = _flag_checkpoint(tmp_path / "c", 55)
        other = _flag_checkpoint(tmp_path / "other", 55, seed=1)
        expected = {"scripted": (True, None), "heldout": (True, None), "self": (False, False), f"frozen:{other}": (False, False)}
        for opponent, (a_flag, b_flag) in expected.items():
            team_a, team_b = harness._load_policies(harness.EvalSpec(checkpoint_dir=str(d), opponent=opponent, n=1))
            assert team_a.opponent_is_bot is a_flag, opponent
            assert (team_b is None) == (b_flag is None) and (team_b is None or team_b.opponent_is_bot is b_flag), opponent

    def test_a_scripted_match_trace_records_the_critic_values_with_the_flag_set(self, tmp_path: Path) -> None:
        """[RED] Decision 0 of a 2-step match: team A's recorded values are the critics' on the reset state with flag 1 against
        `scripted` and flag 0 against `self`."""
        import numpy as np
        from tools.audit import harness

        d = _flag_checkpoint(tmp_path / "c", 55, seed=3)
        for opponent, flag in (("scripted", 1.0), ("self", 0.0)):
            spec = harness.EvalSpec(checkpoint_dir=str(d), opponent=opponent, mode="greedy", n=1, seed=5, max_steps=2)
            env = harness._build_env(spec, str(tmp_path))
            env.reset(seed=5 * 1000)
            obs, cen = env._get_observations_array(), env.get_centralized_state()
            trace = harness.play_match(spec, 0)
            np.testing.assert_allclose(trace["val"][0, :6], _critic_values(d, "blue", obs[:6], cen[:6], flag), atol=1e-5)

    def test_the_hold_rollout_workers_load_the_same_flagged_policies(self, tmp_path: Path) -> None:
        """[RED] The counterfactual-rollout worker initialiser reads a 137-input checkpoint through the harness loader and marks
        team A as playing a bot for `--opp scripted`; a 136-input checkpoint loads as before."""
        import torch
        from tools.audit import harness, rollouts

        threads = torch.get_num_threads()
        try:
            for central, opponent, expected in ((55, "scripted", True), (55, "self", False), (54, "scripted", True)):
                d = _flag_checkpoint(tmp_path / f"c{central}{opponent}", central)
                rollouts._init_hold_worker(harness.EvalSpec(checkpoint_dir=str(d), opponent=opponent, n=1), None)
                team_a = rollouts._HOLD_POLICIES[0]
                assert team_a.opponent_is_bot is expected
                assert team_a.heads[0][2][0][0].shape[1] == 82 + central   # first critic layer: observation + central inputs
        finally:
            rollouts._HOLD_POLICIES = None
            torch.set_num_threads(threads)
