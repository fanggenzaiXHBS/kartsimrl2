"""Multi-discrete PPO with GAE, independent actor and critic."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import ActorCritic, RunningMeanStd
from .protocol import ACTION_DIMS, MASK_FLAT_DIM, OBS_DIM


@dataclass
class PPOConfig:
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    epochs: int = 4
    minibatch_size: int = 256
    lr: float = 3e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantage: bool = True
    # Per-head multipliers on entropy_coef (direction, throttle, drift, nitro,
    # instant). Heads the policy has collapsed to a constant (throttle, drift)
    # get a larger share so PPO can still explore them where it is indifferent.
    entropy_head_scale: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)
    # 0 leaves only the entropy term (and the critic) training the actor: with a
    # negative entropy_coef that sharpens the logits without moving the policy.
    policy_loss_scale: float = 1.0
    # Margin regulariser: relu(margin - (top1 - top2))^2 per head, mean over the
    # batch. Its gradient lifts the greedy logit and lowers the runner-up, so
    # the greedy action does not change; what changes is how easily a small
    # weight perturbation can flip the decision.
    margin_coef: float = 0.0
    margin: float = 1.0
    # Critic-only updates: the surrogate, the entropy term and the margin term
    # are left out, so the actor does not move (used to re-fit a critic after
    # the reward definition changed).
    actor_frozen: bool = False
    # The entropy term is assembled as entropy_coef * mean(entropy * head_coef)
    # with head_coef = entropy_coef * scale, i.e. the coefficient enters twice
    # and the effective bonus is entropy_coef^2. `entropy_single_coef` applies
    # it once, which is what the configured value says.
    entropy_single_coef: bool = False


class RolloutBuffer:
    def __init__(self, steps: int, envs: int, obs_dim: int = OBS_DIM):
        self.steps = steps
        self.envs = envs
        self.obs = np.zeros((steps, envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((steps, envs, 5), dtype=np.int64)
        self.logp_heads = np.zeros((steps, envs, 5), dtype=np.float32)
        self.rewards = np.zeros((steps, envs), dtype=np.float32)
        self.dones = np.zeros((steps, envs), dtype=np.float32)
        self.values = np.zeros((steps, envs), dtype=np.float32)
        self.raw_obs = np.zeros((steps, envs, obs_dim), dtype=np.float32)
        self.masks = np.zeros((steps, envs, MASK_FLAT_DIM), dtype=bool)
        # Per-head weight of the policy loss (1 = ordinary on-policy sample).
        self.weights = np.ones((steps, envs, 5), dtype=np.float32)

    def compute_gae(self, last_value: np.ndarray, gamma: float, lam: float):
        advantages = np.zeros_like(self.rewards)
        last_adv = np.zeros(self.envs, dtype=np.float32)
        for t in reversed(range(self.steps)):
            if t == self.steps - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
            last_adv = delta + gamma * lam * nonterminal * last_adv
            advantages[t] = last_adv
        returns = advantages + self.values
        return advantages, returns


def ppo_update(policy: ActorCritic, optimizer: torch.optim.Optimizer,
               buffer: RolloutBuffer, advantages: np.ndarray, returns: np.ndarray,
               cfg: PPOConfig, rng: np.random.Generator) -> dict:
    device = policy.device
    total = buffer.steps * buffer.envs
    b_obs = torch.as_tensor(buffer.obs.reshape(total, -1), device=device)
    b_actions = torch.as_tensor(buffer.actions.reshape(total, 5), device=device)
    b_logp_heads = torch.as_tensor(buffer.logp_heads.reshape(total, 5), device=device)
    b_adv = torch.as_tensor(advantages.reshape(total), device=device)
    b_ret = torch.as_tensor(returns.reshape(total), device=device)
    b_mask = torch.as_tensor(buffer.masks.reshape(total, -1), device=device)
    b_weight = torch.as_tensor(buffer.weights.reshape(total, 5), device=device)
    raw_adv_abs = float(np.abs(advantages).mean())
    with torch.no_grad():
        # Explained variance of the critic on this rollout, before any update:
        # 1 is a perfect value function, 0 is predicting the mean.
        residual = policy.critic(b_obs) - b_ret
        explained = 1.0 - float(torch.var(residual) / (torch.var(b_ret) + 1e-8))
    if cfg.normalize_advantage:
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
             "approx_kl": 0.0, "clip_frac": 0.0, "updates": 0, "gradNorm": 0.0,
             "margin_violation": 0.0,
             "explainedVariance": round(explained, 5),
             "meanAbsAdv": round(raw_adv_abs, 5),
             "meanReturn": round(float(b_ret.mean()), 3),
             "returnStd": round(float(b_ret.std()), 3)}
    entropy_heads_sum = np.zeros(len(ACTION_DIMS), dtype=np.float64)
    head_coef = torch.as_tensor(
        [cfg.entropy_coef * float(s) for s in cfg.entropy_head_scale], device=device)
    indices = np.arange(total)
    policy.train()
    for _ in range(cfg.epochs):
        rng.shuffle(indices)
        for start in range(0, total, cfg.minibatch_size):
            batch = torch.as_tensor(indices[start:start + cfg.minibatch_size], device=device)
            logp_heads, entropy_heads, value = policy.evaluate_actions(
                b_obs[batch], b_actions[batch], b_mask[batch])
            logp = logp_heads.sum(dim=-1)
            b_logp = b_logp_heads[batch].sum(dim=-1)
            entropy = entropy_heads.sum(dim=-1)
            ratio = torch.exp(logp - b_logp)
            # Per-head ratios and weights: the clipped surrogate is applied to
            # every head on its own and weighted by that head's sample weight.
            ratio_heads = torch.exp(logp_heads - b_logp_heads[batch])
            advantage = b_adv[batch].unsqueeze(-1)
            surr1 = ratio_heads * advantage
            surr2 = torch.clamp(ratio_heads, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantage
            policy_loss = -(torch.min(surr1, surr2) * b_weight[batch]).sum(dim=-1).mean()
            if cfg.policy_loss_scale != 1.0:
                policy_loss = policy_loss * cfg.policy_loss_scale
            value_loss = torch.nn.functional.mse_loss(value, b_ret[batch])
            entropy_loss = -(entropy_heads * head_coef).sum(dim=-1).mean()
            entropy_heads_batch = entropy_heads
            if cfg.actor_frozen:
                loss = cfg.value_coef * value_loss
            else:
                entropy_weight = 1.0 if cfg.entropy_single_coef else cfg.entropy_coef
                loss = (policy_loss + cfg.value_coef * value_loss
                        + entropy_weight * entropy_loss)
            if cfg.margin_coef > 0 and not cfg.actor_frozen:
                margin_loss = 0.0
                for logit in policy.actor(b_obs[batch]):
                    top2 = logit.topk(2, dim=-1).values
                    gap = top2[:, 0] - top2[:, 1]
                    violation = torch.relu(cfg.margin - gap)
                    margin_loss = margin_loss + violation.pow(2).mean()
                    stats["margin_violation"] += float(violation.mean())
                loss = loss + cfg.margin_coef * margin_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            total_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            stats["gradNorm"] += float(total_norm)
            optimizer.step()
            with torch.no_grad():
                # Trust-region statistics over ordinary on-policy samples only:
                # an exploration sample's ratio pi_new/pi_old is far from 1 by
                # construction (pi_old of a random joint action is tiny).
                on_policy = (b_weight[batch].min(dim=-1).values >= 1.0).float()
                denom = on_policy.sum().clamp(min=1.0)
                approx_kl = ((((ratio - 1.0) - (logp - b_logp)) * on_policy).sum() / denom).item()
                clip_frac = ((((ratio - 1.0).abs() > cfg.clip_eps).float() * on_policy).sum() / denom).item()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.mean().item()
            entropy_heads_sum += entropy_heads_batch.mean(dim=0).detach().cpu().numpy()
            stats["approx_kl"] += approx_kl
            stats["clip_frac"] += clip_frac
            stats["updates"] += 1
    n = max(1, stats["updates"])
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "gradNorm",
                "margin_violation"):
        stats[key] /= n
    stats["gradNorm"] = round(stats["gradNorm"], 4)
    stats["entropy_heads"] = [round(float(v), 4) for v in entropy_heads_sum / n]
    return stats
