"""Exploration on top of the policy: sticky perturbations and no-lift practice.

Pure PPO with a tiny entropy bonus rarely discovers multi-step manoeuvres
(re-drifting before the gauge overflows, a short drift on a straight to earn
a booster): the first key press that starts them is punished immediately and
the sequence never gets off the ground. `StickyExplorer` perturbs the policy
with a random *valid* action (drawn under the same mask as everything else),
holds the perturbed heads for a few decisions, and hands control back.

Perturbation modes are domain-independent: one head (direction / throttle /
drift), the two driving heads together, or the full joint action. The other
heads keep following the policy, so most samples are minimal deviations from
what the policy would have done rather than unrelated flailing.

`NoLiftPractice` is the targeted variant for the one skill the 1:37.2 policy
is missing: whenever the policy wants to lift the throttle while a booster is
running (the lift cancels the booster), the throttle is held down for a random
number of decisions. Steering and drift stay on-policy and learn to get through
the corner on thrust; only the forced throttle head is down-weighted.

PPO bookkeeping: the rollout stores log pi_old(a|s) of the action that was
really executed, per head (the forced heads' log-probs are recomputed), so a
forced action with a positive advantage raises its probability by at most the
clip range per update. `train.py` gives the forced heads of such a sample the
reduced policy-loss weight `--explore-weight` (both signs of the advantage);
the other heads keep weight 1. Evaluation never explores.

`--explore-where poor` restricts the sticky perturbations to states with no
booster in the inventory, no booster running and a gauge below 0.6, and
`--explore-mode slide` forces "drift key + left/right" there: a drift tap in a
state where the policy would never drift. Measured 2026-12-11: with eps 0.03
this pushes the drift head towards tapping within 50 updates and the
deterministic policy then hits walls (98.5 s, 34 wall ticks over 8 races).
"""
from __future__ import annotations

import numpy as np
import torch

from .protocol import ACTION_DIMS

HEAD_INDEX = {"direction": 0, "throttle": 1, "drift": 2, "nitro": 3, "instant": 4}
# name -> heads that get a random valid action during the segment
MODES = {
    "direction": (0,),
    "throttle": (1,),
    "drift": (2,),
    "drive": (0, 2),
    "all": (0, 1, 2, 3, 4),
    # Drift key + one steering key (a drift needs a steering key to start).
    "slide": (0, 2),
}
# Per-mode restriction of the random draw: head -> allowed action indices.
RESTRICT = {
    "slide": {0: (1, 2), 2: (1,)},
}
# Observation columns of the 88-wide layout (env/observation.mjs).
OBS_GAUGE, OBS_NITRO, OBS_BOOSTING = 14, 15, 16
# Native physics states that are a running booster (env/worker.mjs boostState).
BOOST_STATES = (3, 4, 10)


def poor_state(raw_obs, gauge_max: float = 0.6) -> bool:
    """No booster in the inventory, no booster running, gauge not near full:
    the states where the 1:37.264 race spends 11-13 s in grip per race."""
    return (raw_obs[OBS_NITRO] <= 0.0 and raw_obs[OBS_BOOSTING] <= 0.0
            and raw_obs[OBS_GAUGE] < gauge_max)


WHERE = {"poor": poor_state}


def _relabel(policy, obs_norm, actions, logp_heads, mask, forced):
    """log pi_old of the executed actions per head (forced rows recomputed)."""
    idx = np.flatnonzero(forced.any(axis=1))
    if len(idx):
        logp_heads = logp_heads.copy()
        logp_heads[idx] = policy.logp_of(obs_norm[idx], actions[idx], mask[idx])
    return actions, logp_heads, forced


class StickyExplorer:
    def __init__(self, eps, hold_choices, rng: np.random.Generator, mode: str = "mixed",
                 where=None):
        self.eps = np.asarray(eps, dtype=np.float64).copy()
        self.hold_choices = np.asarray(hold_choices, dtype=np.int64)
        if self.hold_choices.size == 0 or np.any(self.hold_choices < 1):
            raise ValueError("hold choices must be positive integers")
        self.rng = rng
        self.where = where
        if mode == "mixed":
            self.mode_names = list(MODES)
        elif mode in MODES:
            self.mode_names = [mode]
        else:
            raise ValueError(f"unknown exploration mode {mode!r}")
        n = len(self.eps)
        self.n_heads = len(ACTION_DIMS)
        self.offsets = np.concatenate([[0], np.cumsum(ACTION_DIMS)])
        self.held = np.zeros((n, self.n_heads), dtype=np.int64)
        self.heads = np.zeros((n, self.n_heads), dtype=bool)
        self.remaining = np.zeros(n, dtype=np.int64)
        self.random_steps = 0
        self.total_steps = 0

    def set_eps(self, eps):
        self.eps = np.asarray(eps, dtype=np.float64).copy()

    def apply(self, policy, obs_norm: np.ndarray, actions: np.ndarray,
              logp_heads: np.ndarray, mask: np.ndarray, raw_obs: np.ndarray | None = None,
              batch=None):
        """actions / logp_heads come from pi(.|s) (one row per head). Returns
        (executed actions, per-head log pi_old of them, forced-head mask (n, heads)).
        raw_obs (un-normalised observation) is only needed by `where`."""
        n = len(actions)
        forced = np.zeros((n, self.n_heads), dtype=bool)
        for i in range(n):
            self.total_steps += 1
            if self.remaining[i] <= 0:
                if not (self.eps[i] > 0 and self.rng.random() < self.eps[i]):
                    continue
                if self.where is not None and raw_obs is not None and not self.where(raw_obs[i]):
                    continue
                name = self.mode_names[int(self.rng.integers(len(self.mode_names)))]
                mode = MODES[name]
                restrict = RESTRICT.get(name, {})
                self.heads[i, :] = False
                self.heads[i, list(mode)] = True
                for head in mode:
                    start, end = self.offsets[head], self.offsets[head + 1]
                    choices = np.flatnonzero(mask[i, start:end])
                    allowed = restrict.get(head)
                    if allowed is not None:
                        choices = np.asarray([c for c in choices if c in allowed], dtype=np.int64)
                    if choices.size == 0:
                        choices = np.flatnonzero(mask[i, start:end])
                    self.held[i, head] = int(self.rng.choice(choices))
                self.remaining[i] = int(self.rng.choice(self.hold_choices)) - 1
            # Only the perturbed heads are forced; the rest keep following pi.
            for head in range(self.n_heads):
                if not self.heads[i, head]:
                    continue
                start, end = self.offsets[head], self.offsets[head + 1]
                value = int(self.held[i, head])
                if not mask[i, start + value]:
                    choices = np.flatnonzero(mask[i, start:end])
                    value = int(self.rng.choice(choices))
                    self.held[i, head] = value
                actions[i, head] = value
                forced[i, head] = True
            self.remaining[i] -= 1
            self.random_steps += 1
        return _relabel(policy, obs_norm, actions, logp_heads, mask, forced)

    def fraction_random(self) -> float:
        return self.random_steps / max(1, self.total_steps)


class NoLiftPractice:
    """Hold the throttle down whenever the policy wants to lift it while a
    booster is running (native state 3 / 4 / 10 with more than
    `min_remaining_ms` left), for a random number of decisions.

    Why: lifting is the policy's only brake and the way it triggers the 0.5 s
    drift-exit mini boost, but forward-up also cancels the running nitro /
    dual. Forcing the throttle through those corners lets the steering and
    drift heads learn, on-policy, how to get round on thrust; the forced
    throttle head itself is down-weighted so the deterministic policy does not
    adopt no-lift before the steering can support it."""

    def __init__(self, hold_choices, rng: np.random.Generator, active: int,
                 min_remaining_ms: int = 0):
        self.hold_choices = np.asarray(hold_choices, dtype=np.int64)
        if self.hold_choices.size == 0 or np.any(self.hold_choices < 1):
            raise ValueError("hold choices must be positive integers")
        self.rng = rng
        self.active = int(active)
        self.min_remaining_ms = int(min_remaining_ms)
        self.remaining = None
        self.random_steps = 0
        self.total_steps = 0
        self.triggers = 0

    def apply(self, policy, obs_norm: np.ndarray, actions: np.ndarray,
              logp_heads: np.ndarray, mask: np.ndarray, raw_obs: np.ndarray | None = None,
              batch=None):
        n = len(actions)
        if self.remaining is None:
            self.remaining = np.zeros(n, dtype=np.int64)
        forced = np.zeros((n, len(ACTION_DIMS)), dtype=bool)
        boost_state = batch.boost_state
        boost_remain = batch.boost_remain_ms
        for i in range(min(n, self.active)):
            self.total_steps += 1
            boosting = (int(boost_state[i]) in BOOST_STATES
                        and float(boost_remain[i]) > self.min_remaining_ms)
            if self.remaining[i] > 0:
                if not boosting:
                    self.remaining[i] = 0
                    continue
                self.remaining[i] -= 1
            elif boosting and actions[i, 1] != 0:
                self.remaining[i] = int(self.rng.choice(self.hold_choices)) - 1
                self.triggers += 1
            else:
                continue
            actions[i, 1] = 0  # throttle head: 0 accelerate / 1 release / 2 brake
            forced[i, 1] = True
            self.random_steps += 1
        return _relabel(policy, obs_norm, actions, logp_heads, mask, forced)

    def fraction_random(self) -> float:
        return self.random_steps / max(1, self.total_steps)


class TemperExplorer:
    """Draw one head from a flattened policy pi^(1/tau) and reweight it.

    The drift head of the 1:37.2 policy is a constant (p ~ 0.98-0.99), so PPO
    never sees a drift tap in a state where the policy does not drift. This
    explorer samples that head from softmax(logit / tau) in the selected states
    and stores the importance ratio pi / pi^tau (clipped) as the PPO loss
    weight of the head, so the gradient stays an estimate of the *un-tempered*
    policy's gradient: nothing is forced and nothing is down-weighted, the
    head simply gets explored. `apply` returns a float weight matrix instead of
    the forced-head mask of the other explorers."""

    def __init__(self, tau: float, rng: np.random.Generator, active: int,
                 head: int = 2, where=None, ratio_clip=(0.1, 2.0)):
        if not (tau > 0):
            raise ValueError("tau must be positive")
        self.tau = float(tau)
        self.rng = rng
        self.active = int(active)
        self.head = int(head)
        self.where = where
        self.ratio_clip = (float(ratio_clip[0]), float(ratio_clip[1]))
        self.random_steps = 0
        self.total_steps = 0
        self.flipped = 0

    def apply(self, policy, obs_norm: np.ndarray, actions: np.ndarray,
              logp_heads: np.ndarray, mask: np.ndarray, raw_obs: np.ndarray | None = None,
              batch=None):
        n = len(actions)
        weights = np.ones((n, len(ACTION_DIMS)), dtype=np.float32)
        active = min(n, self.active)
        self.total_steps += active
        rows = [i for i in range(active)
                if self.where is None or raw_obs is None or self.where(raw_obs[i])]
        if not rows:
            return actions, logp_heads, weights
        idx = np.asarray(rows, dtype=np.int64)
        start = int(sum(ACTION_DIMS[:self.head]))
        size = int(ACTION_DIMS[self.head])
        obs_t = torch.as_tensor(obs_norm[idx], dtype=torch.float32, device=policy.device)
        mask_t = torch.as_tensor(mask[idx, start:start + size], dtype=torch.bool,
                                 device=policy.device)
        with torch.no_grad():
            logit = policy.actor(obs_t)[self.head].masked_fill(~mask_t, -1e9)
            p = torch.softmax(logit, dim=-1).cpu().numpy().astype(np.float64)
            p_t = torch.softmax(logit / self.tau, dim=-1).cpu().numpy().astype(np.float64)
        cdf = np.cumsum(p_t, axis=1)
        u = self.rng.random(len(idx))[:, None]
        drawn = np.minimum((u > cdf).sum(axis=1), size - 1)
        ar = np.arange(len(idx))
        p_drawn = np.maximum(p[ar, drawn], 1e-8)
        ratio = np.clip(p_drawn / np.maximum(p_t[ar, drawn], 1e-8), *self.ratio_clip)
        actions = actions.copy()
        logp_heads = logp_heads.copy()
        actions[idx, self.head] = drawn
        logp_heads[idx, self.head] = np.log(p_drawn).astype(np.float32)
        weights[idx, self.head] = ratio.astype(np.float32)
        self.random_steps += len(idx)
        self.flipped += int((drawn != p.argmax(axis=1)).sum())
        return actions, logp_heads, weights

    def fraction_random(self) -> float:
        return self.random_steps / max(1, self.total_steps)

    def fraction_flipped(self) -> float:
        return self.flipped / max(1, self.total_steps)
