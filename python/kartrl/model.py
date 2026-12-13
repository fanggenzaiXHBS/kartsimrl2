"""Policy / value networks and observation normalisation."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .protocol import ACTION_DIMS, OBS_DIM


class RunningMeanStd:
    """Parallel-accumulated observation statistics, saved with the model."""

    def __init__(self, dim: int = OBS_DIM, epsilon: float = 1e-4):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4
        self.epsilon = epsilon

    def update(self, batch: np.ndarray):
        batch = np.asarray(batch, dtype=np.float64)
        if batch.size == 0:
            return
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / total
        self.mean = new_mean
        self.var = np.maximum(m2 / total, 0.0)
        self.count = total

    def normalize(self, obs: np.ndarray, clip: float = 5.0) -> np.ndarray:
        out = (np.asarray(obs, dtype=np.float32) - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(out, -clip, clip).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, state):
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.var = np.asarray(state["var"], dtype=np.float64).copy()
        self.count = float(state["count"])
        if self.mean.shape[0] != self.var.shape[0]:
            raise ValueError("rms mean/var dimension mismatch")

    def expand_to(self, dim: int):
        """Pad new observation columns with mean 0 / var 1 (identity stats)."""
        if self.mean.shape[0] == dim:
            return
        if self.mean.shape[0] > dim:
            raise ValueError(f"cannot shrink rms from {self.mean.shape[0]} to {dim}")
        pad = dim - self.mean.shape[0]
        self.mean = np.concatenate([self.mean, np.zeros(pad, dtype=np.float64)])
        self.var = np.concatenate([self.var, np.ones(pad, dtype=np.float64)])

    def expand_to_repeated(self, dim: int, base_dim: int):
        """Grow a stacked observation by repeating the base-frame statistics."""
        current = self.mean.shape[0]
        if current == dim:
            return
        if current != base_dim or dim % base_dim != 0:
            raise ValueError(
                f"cannot repeat rms {current} -> {dim} with base {base_dim}")
        copies = dim // base_dim
        self.mean = np.tile(self.mean, copies)
        self.var = np.tile(self.var, copies)


def mlp(in_dim: int, hidden: int = 256, out_dim: int = 1, out_gain: float = 0.01):
    layers = []
    last = in_dim
    for _ in range(2):
        linear = nn.Linear(last, hidden)
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.LayerNorm(hidden), nn.SiLU()]
        last = hidden
    head = nn.Linear(last, out_dim)
    nn.init.orthogonal_(head.weight, gain=out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Independent actor: one linear head per discrete action dimension."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256, action_dims=ACTION_DIMS):
        super().__init__()
        self.action_dims = tuple(action_dims)
        # Shared trunk, then one independent small head per action dimension.
        self.trunk = mlp(obs_dim, hidden, hidden, out_gain=math.sqrt(2))
        self.heads = nn.ModuleList([
            nn.Linear(hidden, size) for size in self.action_dims
        ])
        for head in self.heads:
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, obs: torch.Tensor) -> list[torch.Tensor]:
        features = self.trunk(obs)
        return [head(features) for head in self.heads]


class Critic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 1, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class ActorCritic:
    """Multi-discrete stochastic policy with an independent value head.

    Every entry point (act / evaluate_actions) takes the same flattened action
    mask the environment produced for that observation, so sampling, the PPO
    update, evaluation and exploration all see one action space.
    """

    MASK_FILL = -1e9

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256, device: str = "cpu",
                 actor_hidden: int | None = None, critic_hidden: int | None = None,
                 logit_temperature: float = 1.0):
        actor_size = int(actor_hidden if actor_hidden else hidden)
        critic_size = int(critic_hidden if critic_hidden else hidden)
        self.actor = Actor(obs_dim, actor_size).to(device)
        self.critic = Critic(obs_dim, critic_size).to(device)
        self.device = torch.device(device)
        # Sampling temperature of the behaviour policy: softmax(logits / T). The
        # greedy action (what every evaluation uses) does not depend on T, so a
        # checkpoint is valid for any T; T < 1 only makes the training rollouts
        # stay closer to the deterministic trajectory the evaluation measures.
        self.logit_temperature = float(logit_temperature)

    def _dists(self, obs_t: torch.Tensor, mask=None):
        logits = self.actor(obs_t)
        if self.logit_temperature != 1.0:
            logits = [logit / self.logit_temperature for logit in logits]
        if mask is not None:
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=obs_t.device)
            logits = [logit.masked_fill(~mask_t[:, start:start + size], self.MASK_FILL)
                      for logit, (start, size) in zip(logits, self._head_slices())]
        return [torch.distributions.Categorical(logits=logit) for logit in logits]

    @staticmethod
    def _head_slices():
        start = 0
        for size in ACTION_DIMS:
            yield start, size
            start += size

    def act(self, obs_norm: np.ndarray, deterministic: bool = False, mask=None):
        obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            dists = self._dists(obs_t, mask)
            if deterministic:
                actions = torch.stack([dist.probs.argmax(dim=-1) for dist in dists], dim=-1)
            else:
                actions = torch.stack([dist.sample() for dist in dists], dim=-1)
            logp = sum(dist.log_prob(actions[:, i]) for i, dist in enumerate(dists))
            entropy = sum(dist.entropy() for dist in dists)
            value = self.critic(obs_t)
        return (actions.cpu().numpy().astype(np.int64), logp.cpu().numpy().astype(np.float32),
                value.cpu().numpy().astype(np.float32), entropy.cpu().numpy().mean().item())

    def greedy_actions(self, obs_norm: np.ndarray, mask=None):
        """argmax per head only: no distributions, log-probs, entropy or critic.

        Same actions as act(deterministic=True); a search that evaluates
        thousands of candidates pays for the forward pass, not for the rest."""
        obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
        mask_t = None
        if mask is not None:
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        with torch.no_grad():
            logits = self.actor(obs_t)
            heads = []
            for logit, (start, size) in zip(logits, self._head_slices()):
                if mask_t is not None:
                    logit = logit.masked_fill(~mask_t[:, start:start + size], self.MASK_FILL)
                heads.append(logit.argmax(dim=-1))
            return torch.stack(heads, dim=-1).cpu().numpy().astype(np.int64)

    def act_heads(self, obs_norm: np.ndarray, mask=None):
        """Like act(deterministic=False) but returns per-head log-probabilities
        (n, heads) of the sampled actions, so a caller that overrides some
        heads can recompute log pi_old of the action it really executes."""
        obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            dists = self._dists(obs_t, mask)
            actions = torch.stack([dist.sample() for dist in dists], dim=-1)
            logp_heads = torch.stack(
                [dist.log_prob(actions[:, i]) for i, dist in enumerate(dists)], dim=-1)
            value = self.critic(obs_t)
        return (actions.cpu().numpy().astype(np.int64),
                logp_heads.cpu().numpy().astype(np.float32),
                value.cpu().numpy().astype(np.float32))

    def logp_of(self, obs_norm: np.ndarray, actions: np.ndarray, mask=None):
        """log pi(a|s) per head for given actions."""
        obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        with torch.no_grad():
            dists = self._dists(obs_t, mask)
            logp_heads = torch.stack(
                [dist.log_prob(actions_t[:, i]) for i, dist in enumerate(dists)], dim=-1)
        return logp_heads.cpu().numpy().astype(np.float32)

    def evaluate_actions(self, obs_t: torch.Tensor, actions_t: torch.Tensor, mask=None):
        """Returns (per-head logp (n, heads), per-head entropy (n, heads), value).

        Per-head log-probabilities let the PPO loss weight heads separately
        (an exploration sample can down-weight the head it forced while the
        other heads keep learning at full weight)."""
        dists = self._dists(obs_t, mask)
        logp_heads = torch.stack(
            [dist.log_prob(actions_t[:, i]) for i, dist in enumerate(dists)], dim=-1)
        entropy_heads = torch.stack([dist.entropy() for dist in dists], dim=-1)
        value = self.critic(obs_t)
        return logp_heads, entropy_heads, value

    def parameters(self):
        return list(self.actor.parameters()) + list(self.critic.parameters())

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])

    def train(self):
        self.actor.train()
        self.critic.train()

    def eval(self):
        self.actor.eval()
        self.critic.eval()


def widen_actor_state_dict(state, new_hidden: int):
    """Function-preserving Net2Wider for an Actor's 2x hidden MLP trunk.

    Each old hidden unit is duplicated `copies` times. Incoming weights,
    biases and LayerNorm params are duplicated; the outgoing columns of
    trunk.3 and trunk.6 are split by 1/copies so the pre-activations (and
    therefore the policy output) are unchanged at initialisation.
    """
    old_h = int(state["trunk.0.weight"].shape[0])
    new_h = int(new_hidden)
    if new_h == old_h:
        return state
    if new_h % old_h != 0:
        raise ValueError(f"new hidden {new_h} is not a multiple of {old_h}")
    copies = new_h // old_h
    src = torch.div(torch.arange(new_h), copies, rounding_mode="floor")
    out = dict(state)
    out["trunk.0.weight"] = state["trunk.0.weight"][src].clone()
    out["trunk.0.bias"] = state["trunk.0.bias"][src].clone()
    out["trunk.1.weight"] = state["trunk.1.weight"][src].clone()
    out["trunk.1.bias"] = state["trunk.1.bias"][src].clone()
    out["trunk.3.weight"] = (state["trunk.3.weight"][src][:, src] / copies).clone()
    out["trunk.3.bias"] = state["trunk.3.bias"][src].clone()
    out["trunk.4.weight"] = state["trunk.4.weight"][src].clone()
    out["trunk.4.bias"] = state["trunk.4.bias"][src].clone()
    out["trunk.6.weight"] = (state["trunk.6.weight"][src][:, src] / copies).clone()
    out["trunk.6.bias"] = state["trunk.6.bias"][src].clone()
    for key in list(out):
        if key.startswith("heads.") and key.endswith(".weight"):
            out[key] = (state[key][:, src] / copies).clone()
    return out


def expand_obs_state_dict(state, new_dim: int, prefix: str):
    """Function-preserving observation growth.

    The first layer of an Actor trunk (prefix "trunk") or a Critic net
    (prefix "net") gets new input columns of zeros, so the old policy remains
    bit-identical at initialisation and the new features only start to matter
    once training moves their weights.
    """
    key = f"{prefix}.0.weight"
    weight = state.get(key)
    if weight is None:
        return state
    old_dim = int(weight.shape[1])
    if old_dim == new_dim:
        return state
    if old_dim > new_dim:
        raise ValueError(f"cannot shrink {prefix} input {old_dim} -> {new_dim}")
    out = dict(state)
    pad = torch.zeros((weight.shape[0], new_dim - old_dim),
                      dtype=weight.dtype, device=weight.device)
    out[key] = torch.cat([weight, pad], dim=1).clone()
    return out


def warm_far_lookahead_columns(state, prefix: str, *, new_start: int = 97,
                               base_start: int = 73, width: int = 5,
                               groups: int = 3, scale: float = 0.5):
    """Give appended far look-ahead points the learned far-point encoder.

    The observation keeps the near look-ahead block at 43..77 and appends
    three far points at 97..111. Copying the farthest near point's input
    columns (73..77) into each new group lets the policy use the new preview
    immediately; training then adjusts the scale and shape.
    """
    key = f"{prefix}.0.weight"
    weight = state.get(key)
    if weight is None or int(weight.shape[1]) < new_start + groups * width:
        return state
    out = dict(state)
    w = weight.clone()
    base = w[:, base_start:base_start + width]
    for g in range(groups):
        start = new_start + g * width
        w[:, start:start + width] = base * float(scale)
    out[key] = w
    return out
