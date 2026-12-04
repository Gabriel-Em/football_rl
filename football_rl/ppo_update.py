"""PPO update: per-role advantage normalisation, clipped policy and value losses, and per-generation critic metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from football_rl.config import OBS_DIM
from football_rl.policy import (
    ActorCritic,
    FIRE_HEADS,
    FIRE_STATS_STRIDE,
    HOLDING_OBS_INDEX,
    KICK_TARGET_FREE,
    _validate_hybrid7_targets,
    hybrid_entropy_bonus,
    kick_targets,
    masked_target_log_probs_and_entropy,
    special_noop_floors,
    special_noop_rows,
)
from football_rl.returns import compute_mc_returns, pearson_correlation


def role_rows_index(
    frozen_seats: Optional[np.ndarray], role_indices: List[int], num_envs: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Env and seat of each learning row of a role: env-major, then in the role's seat order, frozen seats left out.

    Indexing a rollout array `(T, num_envs, 12, ...)` with `[:, env, seat]` gives the role's rows `(T, rows, ...)` in
    one copy, in the order of `arr[:, :, role_indices][:, ~frozen_seats[:, role_indices]]`.
    """
    seats = np.asarray(role_indices, dtype=np.intp)
    env = np.repeat(np.arange(num_envs, dtype=np.intp), seats.size)
    seat = np.tile(seats, num_envs)
    if frozen_seats is not None:
        learning = ~np.asarray(frozen_seats, dtype=bool)[:, seats].reshape(-1)
        env, seat = env[learning], seat[learning]
    return env, seat


def special_fire_log_prob(actions: torch.Tensor, p_spec: torch.Tensor) -> torch.Tensor:
    """`log Bern(S)` of the special fire `S`, the last column of hybrid `actions`, at fire probability `p_spec`."""
    return torch.log(torch.where(actions[..., -1] > 0.5, p_spec, 1.0 - p_spec))


class PPOUpdateMixin:
    """PPO update of `ParameterSharingPPOTrainer`."""

    @staticmethod
    def _standardise(advantages: torch.Tensor) -> torch.Tensor:
        """Zero mean and unit (unbiased) SD; a single row or none is returned as it is."""
        if advantages.numel() <= 1:
            return advantages
        mean = advantages.mean()
        std = advantages.std()
        return (advantages - mean) / (std + 1e-8)

    @staticmethod
    def _normalize_advantages_per_role(
        obs: torch.Tensor, advantages: torch.Tensor, bot_rows: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Normalize advantages across the pooled team unit without intra-role zero-sum washing.

        With `bot_rows` (bool, one per row) holding at least one True, the rows of matches against the scripted bot and
        the self-play rows are each standardised on their own mean and SD, so a source's weight in the update is its
        row share whatever its goal count. Without bot rows this is the single pooled standardisation.
        """
        if bot_rows is None or not bool(bot_rows.any()):
            return PPOUpdateMixin._standardise(advantages)
        out = advantages.clone()
        for rows in (bot_rows, ~bot_rows):
            out[rows] = PPOUpdateMixin._standardise(advantages[rows])
        return out

    def _value_loss(self, newvalue: torch.Tensor, mb_values: torch.Tensor, mb_returns: torch.Tensor) -> torch.Tensor:
        """Critic loss of a minibatch: PPO's value clip around `mb_values` when `ppo.value_clip`, else the plain squared error."""
        if not self.cfg.ppo.value_clip:
            return 0.5 * ((newvalue - mb_returns) ** 2).mean()
        clip_coef = self.cfg.ppo.clip_coef
        v_loss_unclipped = (newvalue - mb_returns) ** 2
        v_clipped = mb_values + torch.clamp(
            newvalue - mb_values, -clip_coef, clip_coef
        )
        v_loss_clipped = (v_clipped - mb_returns) ** 2
        return 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

    def _ppo_update_role(
        self,
        policy: ActorCritic,
        optimizer: optim.Optimizer,
        b_obs: torch.Tensor,
        b_actions: torch.Tensor,
        b_logprobs: torch.Tensor,
        b_advantages: torch.Tensor,
        b_returns: torch.Tensor,
        b_values: torch.Tensor,
        b_central: Optional[torch.Tensor] = None,
        critic_only: bool = False,
        b_bot: Optional[torch.Tensor] = None,
        mask_special: bool = False,
    ) -> Dict[str, float]:
        """Run multi-epoch minibatch PPO update on pooled role transitions.

        A role without any learning transition (every seat frozen) is left untouched: no optimizer step is taken and
        its statistics are NaN. `b_bot` marks the rows played against the scripted bot; their advantages are
        normalised apart from the self-play rows' (once, over the whole batch), and `bot_adv_ss_share` reports their
        share of the sum of squared deviations of the batch's advantages from the batch mean before normalisation:
        the weight they would carry under one pooled normalisation. With `mask_special` the special fire's
        log-probability is left out of the ratio on the rows where a press cannot start a tackle (`special_noop_rows`),
        and `spec_noop_share` reports their share of the batch.
        """
        batch_size = b_obs.shape[0]
        if batch_size == 0:
            nan = float("nan")
            empty = {"pg_loss": nan, "v_loss": nan, "entropy": nan}
            if self.policy_head in FIRE_HEADS:
                empty.update({"fire_sat_kick": nan, "fire_sat_spec": nan, "p_kick": nan, "p_spec": nan})
            if self.policy_head == "hybrid7":
                empty.update({"target_rows": 0, "free_share": nan, "target_entropy": nan})
            if mask_special:
                empty["spec_noop_share"] = nan
            return empty
        num_minibatches = min(self.cfg.ppo.num_minibatches, batch_size)
        clip_coef = self.cfg.ppo.clip_coef
        separate_fire_entropy = self.policy_head in FIRE_HEADS and self.cfg.ppo.fire_entropy == "separate"
        if mask_special and not separate_fire_entropy:
            raise ValueError("mask_special needs a hybrid head with fire_entropy 'separate'")

        # Fire statistics of the policy that produced this batch, taken before any update.
        fire_metrics: Dict[str, float] = {}
        if self.policy_head in FIRE_HEADS:
            sat_kick, sat_spec, p_kick_mean, p_spec_mean = policy.fire_stats(b_obs[::FIRE_STATS_STRIDE])
            fire_metrics = {
                "fire_sat_kick": sat_kick,
                "fire_sat_spec": sat_spec,
                "p_kick": p_kick_mean,
                "p_spec": p_spec_mean,
            }

        # The rollout's log-probabilities include the special fire on every row; on the masked rows it comes out here,
        # at the fire probability of the policy that played the batch (no optimizer step has run yet), and out of the
        # new log-probability in each minibatch, so those rows' ratio and gradient ignore the special head.
        b_noop: Optional[torch.Tensor] = None
        if mask_special:
            b_noop = special_noop_rows(b_obs, *special_noop_floors(self.cfg))
            fire_metrics["spec_noop_share"] = float(b_noop.to(torch.float32).mean().item())
            with torch.no_grad():
                p_spec_old = policy.hybrid_heads(b_obs)[2]
            b_logprobs = b_logprobs - torch.where(
                b_noop, special_fire_log_prob(b_actions, p_spec_old), torch.zeros_like(b_logprobs)
            )

        source_metrics: Dict[str, float] = {}
        if b_bot is not None:
            advantages64 = b_advantages.double()
            squares = (advantages64 - advantages64.mean()) ** 2
            total = float(squares.sum())
            source_metrics["bot_adv_ss_share"] = float(squares[b_bot].sum()) / total if total > 0.0 else float("nan")

        # Normalize once across the full rollout batch for the team unit
        if not critic_only:
            b_advantages = self._normalize_advantages_per_role(b_obs, b_advantages, b_bot)

        # Critic targets and the rollout's value estimates move to the policy's standardised return units, with the
        # statistics already updated by this batch; the critic head is read in those units too.
        value_kwargs: Dict[str, bool] = {}
        if self.cfg.ppo.value_norm:
            if not policy.value_norm:
                raise ValueError("ppo.value_norm is on but the policy has no return statistics")
            stat = policy.return_stat(self.cfg.ppo.value_norm_momentum)
            stat.update(b_returns)
            policy.set_return_stat(stat)
            b_returns = (b_returns - policy.ret_mean) / policy.ret_std
            b_values = (b_values - policy.ret_mean) / policy.ret_std
            value_kwargs = {"normalized_value": True}

        target_metrics: Dict[str, Any] = {}
        b_ready: Optional[torch.Tensor] = None
        b_valid: Optional[torch.Tensor] = None
        b_multi: Optional[torch.Tensor] = None
        if self.policy_head == "hybrid7":
            b_ready, b_valid, _ = kick_targets(b_obs)
            _validate_hybrid7_targets(b_actions, b_ready, b_valid)
            b_multi = b_ready & (b_valid.sum(dim=-1) > 1)
            t_mask = (b_actions[..., 5] > 0.5) & b_multi
            t_rows = int(t_mask.sum().item())
            t_free = (
                float((torch.round(b_actions[t_mask, 4]).to(torch.int64) == KICK_TARGET_FREE).to(torch.float32).mean().item())
                if t_rows > 0
                else float("nan")
            )
            target_metrics = {"target_rows": t_rows, "free_share": t_free}

        pg_losses: List[float] = []
        v_losses: List[float] = []
        entropy_losses: List[float] = []
        device = b_obs.device
        target_ent_sum = torch.zeros((), dtype=torch.float64, device=device)
        target_ent_count = torch.zeros((), dtype=torch.int64, device=device)

        last_epoch = self.cfg.ppo.update_epochs - 1
        for epoch in range(self.cfg.ppo.update_epochs):
            if num_minibatches > 1:
                b_inds = torch.randperm(batch_size, device=device)
            else:
                b_inds = None

            # Exactly `num_minibatches` contiguous slices whose sizes differ by at most one row: no small tail
            # minibatch when the batch does not divide, and the plain equal split when it does.
            for i in range(num_minibatches):
                start = i * batch_size // num_minibatches
                end = (i + 1) * batch_size // num_minibatches
                if b_inds is not None:
                    mb_inds = b_inds[start:end]
                    mb_obs = b_obs[mb_inds]
                    mb_actions = b_actions[mb_inds]
                    mb_logprobs = b_logprobs[mb_inds]
                    mb_advantages = b_advantages[mb_inds]
                    mb_returns = b_returns[mb_inds]
                    mb_values = b_values[mb_inds]
                    cen_mb = b_central[mb_inds] if b_central is not None else None
                    mb_ready = b_ready[mb_inds] if b_ready is not None else None
                    mb_valid = b_valid[mb_inds] if b_valid is not None else None
                    mb_multi = b_multi[mb_inds] if b_multi is not None else None
                    mb_noop = b_noop[mb_inds] if b_noop is not None else None
                else:
                    mb_obs = b_obs
                    mb_actions = b_actions
                    mb_logprobs = b_logprobs
                    mb_advantages = b_advantages
                    mb_returns = b_returns
                    mb_values = b_values
                    cen_mb = b_central
                    mb_ready = b_ready
                    mb_valid = b_valid
                    mb_multi = b_multi
                    mb_noop = b_noop

                if critic_only:
                    newvalue = policy.get_value(mb_obs, central_state=cen_mb, **value_kwargs)
                    v_loss = self._value_loss(newvalue, mb_values, mb_returns)
                    loss = v_loss * self.cfg.ppo.vf_coef

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), self.cfg.ppo.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(0.0)
                    v_losses.append(float(v_loss.item()))
                    entropy_losses.append(0.0)
                    continue

                if separate_fire_entropy:
                    extra = (
                        {"ready": mb_ready, "valid": mb_valid, "validate_targets": False}
                        if policy.kick_target
                        else {}
                    )
                    _, newlogprob, entropy, newvalue, heads = policy.get_action_and_value(
                        mb_obs, mb_actions, central_state=cen_mb, return_heads=True, **extra, **value_kwargs
                    )
                else:
                    _, newlogprob, entropy, newvalue = policy.get_action_and_value(
                        mb_obs, mb_actions, central_state=cen_mb, **value_kwargs
                    )
                if mb_noop is not None:
                    newlogprob = newlogprob - torch.where(
                        mb_noop, special_fire_log_prob(mb_actions, heads[1][..., 1]), torch.zeros_like(newlogprob)
                    )
                logratio = newlogprob - mb_logprobs
                ratio = logratio.exp()

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1.0 - clip_coef, 1.0 + clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                v_loss = self._value_loss(newvalue, mb_values, mb_returns)

                entropy_loss = entropy.mean()
                if separate_fire_entropy:
                    if policy.kick_target:
                        head_logstd, head_p, head_target_logits = heads
                        bonus = hybrid_entropy_bonus(
                            head_logstd,
                            head_p,
                            self.cfg.ppo.ent_coef,
                            "separate",
                            self.cfg.ppo.fire_ent_coef,
                            target_logits=head_target_logits,
                            target_ent_coef=self.cfg.ppo.target_ent_coef,
                            target=mb_actions[..., 4],
                            ready=mb_ready,
                            valid=mb_valid,
                        ).mean()
                        if epoch == last_epoch:
                            with torch.no_grad():
                                _, h_pi = masked_target_log_probs_and_entropy(head_target_logits.detach(), mb_valid)
                                target_ent_sum = target_ent_sum + torch.where(
                                    mb_multi, h_pi.to(torch.float64), torch.zeros_like(h_pi, dtype=torch.float64)
                                ).sum()
                                target_ent_count = target_ent_count + mb_multi.sum()
                    else:
                        head_logstd, head_p = heads
                        # hybrid6 weights its aim entropy by each row's holding flag, read from the raw minibatch observations.
                        holding = mb_obs[..., HOLDING_OBS_INDEX] > 0.5 if policy.aim else None
                        bonus = hybrid_entropy_bonus(
                            head_logstd, head_p, self.cfg.ppo.ent_coef, "separate", self.cfg.ppo.fire_ent_coef, holding
                        ).mean()
                    loss = pg_loss - bonus + v_loss * self.cfg.ppo.vf_coef
                else:
                    loss = (
                        pg_loss
                        - self.cfg.ppo.ent_coef * entropy_loss
                        + v_loss * self.cfg.ppo.vf_coef
                    )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), self.cfg.ppo.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropy_losses.append(float(entropy_loss.item()))

        if self.policy_head == "hybrid7":
            cnt = int(target_ent_count.item())
            target_metrics["target_entropy"] = (
                float(target_ent_sum.item() / cnt) if cnt > 0 else float("nan")
            )

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropy_losses)),
            **fire_metrics,
            **target_metrics,
            **source_metrics,
        }

    def update_policies(
        self, rollout: Dict[str, Any], critic_only: bool = False
    ) -> Dict[str, Dict[str, float]]:
        """Update Red and Blue role networks independently (or pooled if `separate_teams=False`)."""
        obs = rollout["obs"]
        central_state = rollout.get("central_state")
        actions = rollout["actions"]
        logprobs = rollout["logprobs"]
        advantages = rollout["advantages"]
        returns = rollout["returns"]
        values = rollout["values"]
        rewards = rollout.get("rewards")
        mc_returns = (
            compute_mc_returns(rewards, rollout.get("dones"), self.cfg.ppo.gamma)
            if rewards is not None
            else None
        )
        frozen_seats = rollout.get("frozen_seats")
        bot_rows = rollout.get("bot_rows")
        # (T, num_envs, 12) mask of the rows played against the scripted bot, laid out like the rollout arrays.
        bot_source = (
            np.broadcast_to(np.asarray(bot_rows, dtype=bool)[None], values.shape) if bot_rows is not None else None
        )

        num_envs = values.shape[1]

        def _role_rows(role_indices: List[int]) -> Dict[str, Optional[np.ndarray]]:
            """Every rollout array restricted to the role's learning rows, `(T, rows, ...)`, each selected in one copy."""
            env, seat = role_rows_index(frozen_seats, role_indices, num_envs)
            flat = env * values.shape[2] + seat

            def take(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
                # `np.take` along the merged (env, seat) axis returns a C-contiguous array, so the flattening reshapes
                # below are views; `arr[:, env, seat]` would come back transposed in memory and be copied again.
                if arr is None:
                    return None
                return np.take(arr.reshape(arr.shape[0], -1, *arr.shape[3:]), flat, axis=1)

            return {
                "obs": take(obs),
                "central_state": take(central_state),
                "actions": take(actions),
                "logprobs": take(logprobs),
                "advantages": take(advantages),
                "returns": take(returns),
                "values": take(values),
                "mc_returns": take(mc_returns),
                "bot": take(bot_source),
            }

        def _critic_fit(rows: Dict[str, Optional[np.ndarray]]) -> Dict[str, float]:
            """Value / return correlation of the role's rows from the rollout's values and returns and, with bot rows,
            the critic fit of the rows against the bot and the self-play rows: correlation and each source's share of
            the value loss `0.5 (v - return)^2`."""
            role_val, role_ret = rows["values"], rows["returns"]
            fit: Dict[str, float] = {
                "v_corr_lambda": pearson_correlation(role_val, role_ret),
                "v_corr_mc": (
                    pearson_correlation(role_val, rows["mc_returns"]) if rows["mc_returns"] is not None else 0.0
                ),
            }
            if rows["bot"] is None:
                return fit
            flat_val = role_val.reshape(-1)
            flat_ret = role_ret.reshape(-1)
            is_bot = rows["bot"].reshape(-1)
            half_squares = 0.5 * (flat_val.astype(np.float64) - flat_ret.astype(np.float64)) ** 2
            total = float(half_squares.sum())
            for source, sel in (("bot", is_bot), ("self", ~is_bot)):
                fit[f"v_corr_{source}"] = pearson_correlation(flat_val[sel], flat_ret[sel])
                fit[f"value_loss_share_{source}"] = float(half_squares[sel].sum()) / total if total > 0.0 else float("nan")
            return fit

        def _update_role(
            policy: ActorCritic, optimizer: optim.Optimizer, role_indices: List[int], mask_special: bool = False
        ) -> Dict[str, float]:
            rows = _role_rows(role_indices)
            # The fit is read before the update: the update's tensors share memory with these arrays.
            fit = _critic_fit(rows)

            def as_float(arr: np.ndarray, *shape: int) -> torch.Tensor:
                return torch.as_tensor(arr.reshape(-1, *shape), dtype=torch.float32, device=self.device)

            role_metrics = self._ppo_update_role(
                policy,
                optimizer,
                as_float(rows["obs"], OBS_DIM),
                as_float(rows["actions"], self.policy_action_dim),
                as_float(rows["logprobs"]),
                as_float(rows["advantages"]),
                as_float(rows["returns"]),
                as_float(rows["values"]),
                b_central=as_float(rows["central_state"], self.central_dim) if rows["central_state"] is not None else None,
                critic_only=critic_only,
                b_bot=torch.as_tensor(rows["bot"].reshape(-1), device=self.device) if rows["bot"] is not None else None,
                mask_special=mask_special,
            )
            role_metrics.update(fit)
            return role_metrics

        # Only field networks take the special-fire mask: a keeper's special is its dive, gated differently.
        mask_field = self.cfg.ppo.mask_noop_special
        if not self.separate_teams:
            field_metrics = _update_role(
                self.blue_field_policy, self.blue_field_optimizer, self.field_indices, mask_special=mask_field
            )
            keeper_metrics = _update_role(self.blue_keeper_policy, self.blue_keeper_optimizer, self.keeper_indices)
            metrics = {
                "field": field_metrics,
                "keeper": keeper_metrics,
                "blue_field": field_metrics,
                "blue_keeper": keeper_metrics,
                "red_field": field_metrics,
                "red_keeper": keeper_metrics,
            }
            self._sync_cpu_policies()
            return metrics

        blue_field_m = _update_role(
            self.blue_field_policy, self.blue_field_optimizer, self.blue_field_indices, mask_special=mask_field
        )
        # Shared keepers take one update per generation on the rows of both keeper seats.
        keeper_seats = self.keeper_indices if self.shared_keepers else self.blue_keeper_indices
        blue_keeper_m = _update_role(self.blue_keeper_policy, self.blue_keeper_optimizer, keeper_seats)
        red_field_m = _update_role(
            self.red_field_policy, self.red_field_optimizer, self.red_field_indices, mask_special=mask_field
        )
        if self.shared_keepers:
            red_keeper_m = blue_keeper_m
        else:
            red_keeper_m = _update_role(self.red_keeper_policy, self.red_keeper_optimizer, self.red_keeper_indices)
        metrics = {
            "field": blue_field_m,
            "keeper": blue_keeper_m,
            "blue_field": blue_field_m,
            "blue_keeper": blue_keeper_m,
            "red_field": red_field_m,
            "red_keeper": red_keeper_m,
        }
        self._sync_cpu_policies()
        return metrics
