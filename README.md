# 6v6 Multi-Agent Reinforcement Learning (MARL) 2D Football

A continuous-space, discrete-time Dec-POMDP multi-agent reinforcement learning sports environment built with `PettingZoo` (`ParallelEnv`), `Gymnasium`, `NumPy`, `PyTorch`, and `Pygame`.

Simulates 6v6 competitive football matches featuring 12 autonomous agents across 4 distinct tactical roles per team, continuous 2D sub-stepped physics, dynamic coordinate canonicalization, and parameter-shared Proximal Policy Optimization (PPO) self-play.

---

## Key Architectural & Engine Features

- **60 Hz Physics & 15 Hz RL Decision Cadence (`frame_skip = 4`)**:
  Matches run for `180.0s` (2,700 RL decision steps / 10,800 physics frames) with a physical side-switch and alternating kickoff at Half-Time (`t = 90.0s`).
- **Pitch Dimensions ($1400.0 \times 840.0\text{ u}$)**:
  Expanded 6v6 pitch featuring $200.0\text{u}$ goal mouths centered at $Y = 420.0$ ($Y \in [320.0, 520.0]$), and $195.0\text{u}$ nominal radius semicircle goalkeeper boxes.
- **Dynamic Semicircle Shrinking & Expansion (Anti-Stall System)**:
  When an unclaimed loose ball rests inside the goalkeeper box and comes to a complete stop ($\le 15.0\text{ u/s}$), after a $2.0\text{s}$ grace period the semicircle boundary smoothly contracts at $55.0\text{ u/s}$ down toward $0.0\text{u}$. This enables outfield attackers to contest deadlocked loose balls cleanly without artificial foul teleports while preventing any premature shrinking when the ball is merely passing through in motion. Upon possession recovery, movement, or clearance, the box smoothly re-expands at $220.0\text{ u/s}$ back to nominal $195.0\text{u}$ radius, gently nudging outfielders outside.
- **82-Dimensional Team-Canonical Observation Space ($\mathbf{o} \in \mathbb{R}^{82}$)**:
  Dynamically transforms coordinates and velocities by $180^\circ$ for whichever team currently defends the right goal, ensuring an invariant forward-attacking perspective ($+X$ toward opponent goal) across both halves:
  - **16 Self Features (`indices 0..15`)**: Canonical position, facing angle vector $(\sin, \cos)$, normalized velocity, score differential, ball possession flag, hold/box timers, tackle/lunge cooldown, ghost/stun timer, relative goal angle and distance, `obs[13]` = role depth bias, `obs[14]` = flank bias (keepers: own active box radius), and `obs[15]` = active box radius (keepers: own loose-ball timer).
  - **60 Entity Features (`indices 16..75`)**: 12 entity slots $\times$ 5 features (Slot 0: Ball with $360^\circ$ awareness; Slots 1..5: 5 Teammates; Slots 6..10: 5 Field Opponents; Slot 11: Enemy Goalkeeper). Entities within $\pm 90^\circ$ of the facing are fully visible and the weight fades linearly to zero at $\pm 105^\circ$ ($210^\circ$ FOV, $650\text{ u}$ range).
  - **6 Match-State Features (`indices 76..81`)**: `obs[76]` possession owner (+1 own team holds the ball or its kick is in flight, -1 opponent, +0.5/-0.5 dead loose ball last touched by own/opponent team, 0 if none), `obs[77]` ball in flight after a kick, `obs[78]` fraction of the match remaining ($1 - \text{step}/2700$), `obs[79]` second half, `obs[80]` post-kick PBRS timer (`post_kick_pbrs_timer / 0.5`), `obs[81]` remaining turnover-reward cooldown (`max(0, 1.0 - (t - last_turnover_reward_time)) / 1.0`).
  - Checkpoints trained on narrower observation widths (76 or 81) load with zero weights on the appended observation columns (actor and critic first layers, plus their Adam moments), so the resumed networks compute what the old ones computed from the columns they know until they learn weights for the new columns.
- **4-Dimensional Continuous Action Space ($\mathbf{a} \in [-1, 1]^4$)**:
  - `action[0]`: Throttle: a deadzone of $[-0.10, +0.10]$ stands still; below $-0.10$ the player backpedals at up to $0.65\times$ its top speed (keepers $1.0\times$).
  - `action[1]`: Angular steering rate ($270^\circ$/s max body turn rate). Also acts as real-time **kick-steer deflection** ($\pm 35^\circ$) on kick execution.
  - `action[2]`: Kick trigger & power ($> 0.35$ kicks; launch speed rises linearly from $160\text{ u/s}$ at the threshold to the role's maximum at $1.0$: DEF $560$, MID $600$, ATK and GK $640\text{ u/s}$).
  - `action[3]`: Special ($> 0.5$): field tackle lunge / goalkeeper holonomic dive.
- **Kick-Steer Deflection ($\pm 35^\circ$) & Passing Mechanics**:
  - Outfielders and keepers can deflect their kick release by up to $\pm 35^\circ$ using `action[1]`, executing instant side-foot passes and angled clearances without waiting for full body reorientation.
- **Through-Balls**:
  - A completed forward pass (not off a wall, at least $100\text{ u}$ long, moving the ball at least $50\text{ u}$ upfield, raising the team's attacking threat) to a receiver running toward the opponent goal at $\ge 60.0\text{ u/s}$ pays passer and receiver a stride bonus of up to $+0.80$ (`through_ball_stride_bonus`), scaled by the receiver's goalward speed and the threat gained, and triggers a `"THROUGH BALL!"` visual event.
- **Heterogeneous Role Profiles & Kinematics**:
  - **Goalkeeper (`ROLE_KEEPER` / 1 per team)**: $180.0\text{ u/s}$ top speed (full-speed backpedal), $340.0\text{ u/s}$ holonomic dives/lunges in any direction (`0.25s` duration, `1.8s` cooldown), $640.0\text{ u/s}$ maximum kick speed, $5.0\text{s}$ maximum hold time, and strip-stun recovery.
  - **Center Backs (`ROLE_DEF` / 2 per team)**: $188.0\text{ u/s}$ speed, $560.0\text{ u/s}$ maximum kick speed, widest tackle reach ($85.0\text{ u}$ beyond body contact, base success $0.90$).
  - **Midfielders (`ROLE_MID` / 2 per team)**: $192.0\text{ u/s}$ speed (fastest field runners), $600.0\text{ u/s}$ maximum kick speed, mid-range tackle reach ($75.0\text{ u}$, base success $0.82$).
  - **Striker (`ROLE_ATK` / 1 per team)**: $190.0\text{ u/s}$ speed, highest field-player kick speed ($640.0\text{ u/s}$), shortest tackle reach ($65.0\text{ u}$, base success $0.74$).
- **Tackling & Possession Protection**:
  - A field tackle only acts against an opponent ball carrier within $180\text{ u}$; it always lunges the tackler forward ($320\text{ u/s}$ for $0.25\text{s}$). It can win the ball when the carrier is within the role's reach of body contact (clearance = distance $- 28\text{ u}$) and the tackler faces it ($\cos \ge 0.25$), with success probability $p = p_{\text{base}} \cdot (1 - (\text{clearance} / \text{reach})^2)$.
  - A won tackle stuns the former carrier for $1.0\text{s}$; a missed one stuns the tackler for $0.8\text{s}$.
  - The carrier cannot be tackled for $0.15\text{s}$ after picking up a free ball, $0.10\text{s}$ after receiving a teammate pass, or $1.2\text{s}$ after kickoff. A new holder must keep the ball $0.08\text{s}$ before it can kick, and a kicker cannot pick its own kick back up for $0.45\text{s}$ unless another player touches the ball first.
- **PPO Co-Evolution & Vectorized Self-Play (`train_ppo.py`)**:
  - Separate field and keeper actor-critic networks per team: team A (drawn red) plays `blue_field_policy` + `blue_keeper_policy`, team B (drawn blue) plays `red_field_policy` + `red_keeper_policy`. Actors see the 82-dim observation; critics also see a 54-dim central state (one more column, the opponent-is-bot flag, in runs with `--bot-envs`).
  - Policy heads (`--config-override ppo.policy_head=...`, stored with the checkpoint; heads cannot be converted on resume):
    - `gaussian4`: all four action components from Gaussians.
    - `hybrid5`: throttle, steer and kick power from Gaussians; kick and special fire from bounded Bernoulli heads.
    - `hybrid6`: `hybrid5` plus an aim Gaussian that sets the kick deflection when a ball holder fires the kick.
    - `hybrid7`: `hybrid6` plus a masked categorical kick target over the five teammate slots and FREE (the aim Gaussian) when a ready holder fires the kick.
  - Optional opponents: `--pool-envs` envs play one team frozen to a snapshot from the newest `--pool-size` generations; `--bot-envs` envs (the last ones, sides alternating) play one team as the scripted bot in `baselines.py`. `--shared-keepers` plays both keepers with one network.
  - Rolling co-evolution soft-sync over the last 24 completed matches (independent of `--num-envs`) to prevent runaway dominance and preserve competitive self-play parity.
  - Vectorized parallel environment multiprocessing (`--num-envs 8+`) with monotonic match persistence and `--save-best-only` replay filtering.
  - Resuming validates every saved optimizer state against its network (structure, parameter-group sizes, moment shapes) and raises a `ValueError` naming the checkpoint key on a mismatch; absent or `None` optimizer entries leave fresh optimizers.
- **Interactive 60 FPS Replay Visualizer (`replay.py`)**:
  - Pygame viewer rendering active dynamic semicircle boundaries, player vision cones ($210^\circ$ FOV), role rings, tackle radii, ghost recovery stuns, and scoreboard HUD.
  - Color-coded floating event notifications: `"GOAL!"`, `"SAVE!"`, `"TACKLE!"`, `"THROUGH BALL!"`, and `"BALL WON!"`.
  - Interactive timeline scrubbing, goal/halftime tick marks, speed controls (`1x`, `2x`, `4x`), and match filtering.

---

## Project Structure

```
football_rl/
├── football_rl/
│   ├── config.py             # Dataclass configurations: physics, mechanics, vision, rewards, PPO
│   ├── env.py                # PettingZoo ParallelEnv: state, reset/step loop; assembles the mixins below
│   ├── physics.py            #   fixed-order 60 Hz substep, collisions, boundary clamping, wall bounces
│   ├── ball_play.py          #   kicks, tackles, keeper strips, free-ball pickups
│   ├── match_rules.py        #   5-second violations, goals, halftime, kickoff, per-side box timer
│   ├── observations.py       #   team-canonical observations and the centralized critic state
│   ├── reward_shaping.py     #   team rewards, ball/role potentials, shaping telemetry
│   ├── recording.py          #   replay recorder (preallocated 60 Hz buffer) and replay-file export
│   ├── scalar_math.py        # Angle wrapping and a NumPy-free scalar clamp
│   ├── potentials.py         # Pure per-player potential field (roles, crowding, cover assignment) behind PBRS
│   ├── baselines.py          # Deterministic scripted opponents: the --bot-envs training bot and a held-out passing bot
│   ├── vec_env.py            # Subprocess vectorized environments
│   ├── train_ppo.py          # PPO trainer (rollouts, generation loop) and the training CLI
│   ├── policy.py             #   actor-critic network, Gaussian/hybrid heads, return statistics
│   ├── returns.py            #   GAE, Monte Carlo returns, critic correlation
│   ├── ppo_update.py         #   PPO losses and per-role updates
│   ├── coevolution.py        #   co-evolution soft sync
│   ├── opponent_pool.py      #   opponent snapshot pool
│   ├── trainer_checkpoints.py #  checkpoints, snapshots, summaries, resume
│   ├── migrations.py         #   history and checkpoint-weight migrations
│   ├── config_overrides.py   #   --config-override parsing
│   ├── archive.py            #   batch archive, load, list, status
│   ├── replay.py             # 60 FPS Pygame replay viewer (assembles viewer/) and the replay CLI
│   ├── viewer/               #   theme, timeline, controls, pitch, hud, overlays, telemetry
│   └── tests/                # Engine, invariant, potential, recording, replay, vec-env and trainer tests
├── tools/audit/              # Read-only evaluation tools: match harness, census, internals, rollouts, gates (see its README.md)
├── tests/                    # Tests of the audit tools and scripted baselines
├── context/                  # Architectural specs, behavioral audits, and tactical masterplans
├── replays/                  # Recorded 60 FPS match replay JSONs and matches_summary.md
├── checkpoints/              # Active policy weights and training_state.pt
├── archives/                 # Saved experiment batches and archived model snapshots
├── pyproject.toml            # Project packaging & dependencies
├── replay.py                 # Root CLI shortcut for replay visualizer
└── train_ppo.py              # Root CLI shortcut for training loop
```

---

## 1. Installation & Environment Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.12, Linux / WSL2 Ubuntu)
- NVIDIA GPU with CUDA 12+ (optional, CPU execution fully supported)

### Quick Setup
```bash
# Clone the repository
git clone https://github.com/Gabriel-Em/football_rl.git
cd football_rl

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install package and dependencies in editable mode
pip install --upgrade pip
pip install -e .

# Optional: Install CUDA-accelerated PyTorch (if running on NVIDIA GPU / WSL2)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

---

## 2. Training Workflows (`train_ppo.py`)

### Recommended Multi-Environment Training Run
To train with 8 parallel environments while recording the highest-scoring match of each generation:
```bash
.venv/bin/python train_ppo.py --num-envs 8 --save-best-only --total-updates 100
```

### Resume Training Active Batch
Loads model weights, optimizer states, and rolling statistics from `checkpoints/training_state.pt`:
```bash
.venv/bin/python train_ppo.py --resume --num-envs 8 --save-best-only --total-updates 100
```
*(Tip: Whenever `checkpoints/training_state.pt` exists, running without `--from-scratch` automatically resumes).*

### Start a Brand-New Batch from Scratch
Cleans unarchived active checkpoints and replays, reinitializes network weights, and starts at Generation 1:
```bash
.venv/bin/python train_ppo.py --from-scratch --num-envs 8 --save-best-only --total-updates 100
```

### Check Current Training Progress & Statistics
Inspect generation count, cumulative matches, total steps, and Top 10 most exciting matches in the terminal:
```bash
.venv/bin/python train_ppo.py --status
```

### Parallel & Device Execution Guidelines
- **Multi-Env Vectorization (`--num-envs 8`)**: Increases simulation throughput by running parallel environment steps across available CPU cores.
- **`--save-best-only`**: Highly recommended when `--num-envs > 1` to save disk space and retain only the single most interesting replay from each generation.
- **Device Support (`--device cpu` / `--device cuda`)**: Automatically selects CUDA if available; mini-batch PPO updates leverage GPU acceleration during policy gradient steps.

### Training CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--total-updates` | `100` | Number of PPO generations to train in this session. |
| `--num-envs` | `8` | Number of parallel environment instances (one generation = `num-envs` full matches). Resuming with a different value than the last recorded generation prints a `WARNING`. |
| `--rollout-steps` | `2700` | RL steps per env per generation (`2700` = 1 full 180s match). |
| `--interest-threshold`| `0.0` | Minimum `interest_score` to export a replay JSON (`0.0` = save all matches). |
| `--save-best-only` | `False` | When running with `num_envs > 1`, only saves the single most interesting match per generation. |
| `--replay-every` | `1` | Write replays only when `gen % N == 0` or on the final generation of the run (integer `>= 1`). |
| `--replay-kind` | `both` | Which replay kinds to write (`both`, `uniform`, or `best`). |
| `--device` | Auto | Execution device (`cpu` or `cuda`; `cuda` when available). |
| `--resume` | Auto | Resume from `checkpoints/training_state.pt`. |
| `--from-scratch` | `False` | Reset `checkpoints/` and `replays/` to start at Generation 1. |
| `--shared-teams` | `False` | Force Blue and Red to share the same policy network (mirror self-play). |
| `--shared-keepers` | `False` | Play both keepers with one network updated on both keeper seats; the field networks stay separate. Needs separate teams and no opponent pool. |
| `--config-override SECTION.KEY=VALUE` | none | Override one `rewards` or `ppo` field, e.g. `ppo.policy_head=hybrid5`, or `mechanics.obs_tackle_clearance_fix=true` (tackle readiness measured from body contact, stored in the policy weights) (repeatable). |
| `--pool-envs` | `0` | Envs per generation whose one team is frozen to a snapshot from the opponent pool. |
| `--pool-size` | `10` | Number of newest generation snapshots forming the opponent pool. |
| `--bot-envs` | `0` | Envs (the last ones) in which one team is the scripted bot, sides alternating. An even number from 2 to `num-envs - 2`; needs separate teams, no pool and no shared keepers. |
| `--accept-config-change` | `False` | Resume even when the overrides, pool, bot-env or keeper-sharing settings differ from those stored in the checkpoint (otherwise the resume is refused). |
| `--critic-only-until-gen` | `0` | Update only the critics (actors frozen, no co-evolution sync) for generations `<= N`. |
| `--seed` | `42` | Random seed. |
| `--status` | `False` | Display current training status, match count, and leaderboard, then exit. |
| `--archive [NAME]` | `None` | Save active checkpoints and replays to `archives/<NAME>/` (or timestamped name if omitted) and exit. |
| `--load-archive <NAME>` | `None` | Restore an experiment archive to active workspace and exit. |
| `--list-archives` | `False` | List all saved experiment archives in `archives/` and exit. |

---

## 3. Watching Replays & Match Analysis (`replay.py`)

### Human-Readable Match Summary
During training, <a href="./replays/matches_summary.md">replays/matches_summary.md</a> is continuously updated with:
1. **Batch Overview**: Total generations, completed matches, and cumulative RL steps.
2. **Top 15 Leaderboard**: Ranked by `interest_score` (goals, shots, saves, tackles, through balls, wall clears).
3. **Chronological Match Table**: Final scores, possession statistics, through-ball counts, and replay viewer commands.

### Scan & Filter Matches in Terminal
```bash
# List all recorded matches and summary metrics
.venv/bin/python replay.py --list

# Filter matches within a generation range (e.g. 100 to 200)
.venv/bin/python replay.py --range 100 200

# Display Top 10 most exciting matches so far
.venv/bin/python replay.py --top 10
```

### Launch Interactive 60 FPS Replay Viewer
```bash
# Watch a match by its sequential Match ID
.venv/bin/python replay.py --match 11802

# Watch the most recently saved replay
.venv/bin/python replay.py

# Watch a specific replay file
.venv/bin/python replay.py replays/match_11802_gen1477_score181_9_20261105_211148.json

# Watch an archived match replay
.venv/bin/python replay.py archives/run_baseline/replays/match_0050_gen0050_score5_2_20261103.json

# Generate and watch a heuristic bot demonstration match
.venv/bin/python replay.py --generate-demo
```

### Viewer Keyboard & Mouse Controls
| Control | Action |
| :--- | :--- |
| `Space` | Pause / Resume playback. |
| `Left / Right` | Scrub `-5.0s / +5.0s` (or single frame when paused or holding `Shift`). |
| `Mouse Click / Drag` | Scrub directly to any point on the bottom timeline (ticks indicate goals, fouls, and HT). |
| `Up / Down` | Increase / decrease playback speed (`0.25x` $\leftrightarrow$ `0.5x` $\leftrightarrow$ `0.75x` $\leftrightarrow$ `1x` $\leftrightarrow$ `2x` $\leftrightarrow$ `4x`). |
| `V` | Toggle player vision cone overlays ($210^\circ$ FOV with peripheral ramp). |
| `R` | Restart replay from kickoff ($t = 0.0\text{s}$). |
| `Q / Esc` | Exit viewer. |

---

## 4. Experiment Archiving & Lifecycle Management

Save training runs (`checkpoints/` + `replays/` + `matches_summary.md`) into self-contained named experiment archives, test parameter variations, and restore older checkpoints at any time:

```bash
# 1. Archive the current batch
.venv/bin/python train_ppo.py --archive run_gen1450_tactical_v1

# 2. List all saved experiment archives
.venv/bin/python train_ppo.py --list-archives

# 3. Modify parameters in football_rl/config.py and run a new experiment
.venv/bin/python train_ppo.py --from-scratch --num-envs 8 --save-best-only --total-updates 100
.venv/bin/python train_ppo.py --archive run_gen100_experimental

# 4. Restore an earlier archive back to the active workspace to continue training
.venv/bin/python train_ppo.py --load-archive run_gen1450_tactical_v1
.venv/bin/python train_ppo.py --resume --num-envs 8 --save-best-only --total-updates 100
```

---

## 5. Automated Verification & Testing

The project maintains a comprehensive automated test suite covering PettingZoo compliance, rotational symmetry, ball kinematics, dynamic semicircle shrinking, kick-steer deflection, through-ball detection, PPO updates, checkpoint resume, and the audit tools:

```bash
# Run full test suite
.venv/bin/python -m pytest football_rl/tests tests -q
```

---

## License

This project is licensed under the MIT License - see the <a href="./LICENSE">LICENSE</a> file for details.
