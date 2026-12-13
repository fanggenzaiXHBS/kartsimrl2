"""Two-stage PPO training for KartSim (configurable 16/32 ms decisions, no behaviour cloning)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from .explore import NoLiftPractice, StickyExplorer, TemperExplorer, WHERE
from .model import (ActorCritic, RunningMeanStd, expand_obs_state_dict,
                    warm_far_lookahead_columns, widen_actor_state_dict)
from .pool import WorkerPool, merge_batches
from .ppo import PPOConfig, RolloutBuffer, ppo_update
from .protocol import ACTION_DIMS, BASE_OBS_DIM, OBS_DIM, OBS_STACK_LAGS
from .variants import VARIANT_SETS

RL_ROOT = Path(__file__).resolve().parents[2]


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def code_fingerprint() -> dict:
    """Content hash of the code that shapes a run. The repo is not versioned,
    so a run directory has to say which trainer and environment it ran with."""
    files = sorted(list((RL_ROOT / "python" / "kartrl").glob("*.py"))
                   + list((RL_ROOT / "env").glob("*.mjs"))
                   + list((RL_ROOT / "scripts").glob("*.sh")))
    digest = hashlib.sha256()
    per_file = {}
    for path in files:
        data = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(data)
        per_file[path.name] = hashlib.sha256(data).hexdigest()[:12]
    return {"sha256": digest.hexdigest()[:16], "files": per_file}


def read_new_lines(path: Path, offset: int) -> tuple[list[dict], int]:
    """Complete JSON lines appended to `path` since byte `offset`."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            text = handle.read()
    except OSError:
        return [], offset
    end = text.rfind(b"\n")
    if end < 0:
        return [], offset
    rows = []
    for line in text[:end].split(b"\n"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return rows, offset + end + 1


def compact_telemetry(row: dict | None) -> dict | None:
    """One episode's telemetry with the sectors as parallel arrays."""
    if not row:
        return None
    sectors = row.get("sectors", [])
    return {
        "spawn": row.get("spawn"), "finishMs": row.get("finishMs"),
        "failed": row.get("failed"), "failReason": row.get("failReason"),
        "endS": row.get("endS"), "wallTicks": row.get("wallTicks"),
        "boostUses": row.get("boostUses"), "instantUses": row.get("instantUses"),
        "minis": row.get("minis"), "lifts": row.get("lifts"),
        "driftStarts": row.get("driftStarts"),
        "gaugeGenerated": row.get("gaugeGenerated"), "gaugeWasted": row.get("gaugeWasted"),
        "stateMs": row.get("stateMs"), "driftMs": row.get("driftMs"),
        "instantMs": row.get("instantMs"),
        "sectorS": [s["s"] for s in sectors], "sectorMs": [s["ms"] for s in sectors],
        "sectorMeanKmh": [s["meanKmh"] for s in sectors],
        "sectorMinKmh": [s["minKmh"] for s in sectors],
        "sectorWalls": [s["walls"] for s in sectors],
        "sectorStateMs": [s.get("stateMs") for s in sectors],
    }


def summarize_episodes(rows: list[dict]) -> dict | None:
    """Why and where the training episodes of one update ended."""
    if not rows:
        return None
    out: dict = {"n": len(rows)}
    for kind in ("start", "mid"):
        group = [r for r in rows if (r.get("spawn") or {}).get("kind") == kind]
        if not group:
            continue
        finished = [r for r in group if r.get("finished")]
        failed = [r for r in group if r.get("failed")]
        entry = {
            "n": len(group), "finished": len(finished), "failed": len(failed),
            "meanDistance": round(sum(r.get("distance", 0) for r in group) / len(group)),
            "wallTicks": int(sum(r.get("wallTicks", 0) for r in group)),
        }
        if finished:
            entry["meanFinishMs"] = round(sum(r["finishMs"] for r in finished) / len(finished))
        if failed:
            entry["meanEndS"] = round(sum(r.get("endS", 0) for r in failed) / len(failed))
        out[kind] = entry
    reasons = Counter(r.get("failReason") for r in rows if r.get("failed"))
    out["failReasons"] = dict(reasons)
    where = Counter(int(r.get("endS", 0) // 100) * 100 for r in rows if r.get("failed"))
    out["failTopS"] = [[s, n] for s, n in where.most_common(5)]
    out["meanMinis"] = round(sum(r.get("minis", 0) for r in rows) / len(rows), 2)
    return out


class RunningStats:
    """Throughput and reward telemetry for the dashboard."""

    def __init__(self, window: int = 20):
        self.window = window
        self.recent = []
        self.best = None
        self.eval_history = []

    def push(self, fps: float, reward: float):
        self.recent.append({"fps": fps, "reward": reward, "t": time.time()})
        if len(self.recent) > self.window:
            self.recent.pop(0)

    @property
    def fps(self):
        if not self.recent:
            return 0.0
        return float(np.mean([row["fps"] for row in self.recent]))

    def median_eval(self):
        """Median of the perturbed-start mean over the last 10 evaluations."""
        times = [row["meanMs"] for row in self.eval_history[-10:] if row.get("meanMs")]
        if not times:
            return None
        return float(np.median(times))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="KartSim PPO training")
    parser.add_argument("--stage", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--hours", type=float, default=1.5)
    parser.add_argument("--decision-ms", type=int, default=32,
                        help="16 or 32 ms decision interval; must be a multiple of 4")
    parser.add_argument("--time-cost-per-second", type=float, default=0.0,
                        help="stage 3 time cost c (reward per second); per-decision cost is c*dt")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=5e-5)
    parser.add_argument("--lr-sign", type=float, default=1.0,
                        help="multiply the learning rate by this sign; -1 walks against the PPO "
                             "gradient (diagnostic: does the step have a usable linear component?)")
    parser.add_argument("--policy-loss-scale", type=float, default=1.0,
                        help="scale of the PPO surrogate; 0 trains the actor on the entropy term "
                             "only (use a negative --entropy to sharpen the logits in place)")
    parser.add_argument("--margin-coef", type=float, default=0.0,
                        help="weight of the top-2 logit margin regulariser (0 = off)")
    parser.add_argument("--margin", type=float, default=1.0,
                        help="target top-2 logit gap of the margin regulariser")
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--entropy-end", type=float, default=0.003)
    parser.add_argument("--entropy-head-scale", type=str, default="1,1,1,1,1",
                        help="per-head multipliers on the entropy coefficient "
                             "(direction,throttle,drift,nitro,instant)")
    parser.add_argument("--logit-temperature", type=float, default=1.0,
                        help="sampling temperature of the behaviour policy, softmax(logits / T); "
                             "the greedy action used by every evaluation does not depend on it")
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--reward-timego", action="store_true",
                        help="KART_REWARD_TIMEGO=1: potential-based shaping with Phi = "
                             "remaining distance, so the return of a finished race is "
                             "-c*T and the critic predicts time-to-go (use --gamma 1)")
    parser.add_argument("--critic-only-updates", type=int, default=0,
                        help="freeze the actor and the observation normaliser for the "
                             "first N updates (critic re-fit after a reward change)")
    parser.add_argument("--critic-lr", type=float, default=0.0,
                        help="critic learning rate after the critic-only phase (0 = --lr)")
    parser.add_argument("--critic-warmup-lr", type=float, default=3e-4,
                        help="critic learning rate during the critic-only phase")
    parser.add_argument("--entropy-single", action="store_true",
                        help="apply the entropy coefficient once; without it the effective "
                             "entropy bonus is entropy_coef^2")
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--reward-scale", type=float, default=1.0,
                        help="multiply env rewards before GAE; keeps critic targets small")
    parser.add_argument("--actor-hidden", type=int, default=0,
                        help="actor trunk hidden size; 0 = 256")
    parser.add_argument("--far-init-scale", type=float, default=0.5,
                        help="copy the farthest near look-ahead encoder into the 3 appended far points at this scale")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--init", default=None, help="checkpoint with model+rms (+optimizer)")
    parser.add_argument("--no-init-optimizer", action="store_true",
                        help="do not restore Adam's moments from --init (a cold Adam takes "
                             "full lr-sized steps in the first update, which kicks a "
                             "converged policy off its optimum)")
    parser.add_argument("--resume", default=None, help="full checkpoint (optimizer state)")
    parser.add_argument("--eval-interval", type=float, default=480.0, help="seconds")
    parser.add_argument("--eval-set", default="legacy8",
                        choices=("legacy8", "select18", "holdout18"),
                        help="perturbed-start variant set used by every evaluation "
                             "(python/kartrl/variants.py); select18 is the wider ruler")
    parser.add_argument("--eval-episodes", type=int, default=8,
                        help="number of perturbed-start races per evaluation")
    parser.add_argument("--eval-max-steps", type=int, default=0,
                        help="0 = 288 s worth of decisions at the selected decision interval")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="updates")
    parser.add_argument("--keep-eval-checkpoints", action="store_true",
                        help="save ckpt-u{update}.pt after every evaluation (pretraining)")
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--smoke", type=float, default=0.0, help="override hours for smoke tests")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--webhook", default="")
    # Sticky epsilon-greedy exploration on the first N envs (0 = off).
    parser.add_argument("--explore-envs", type=int, default=0,
                        help="number of envs that use sticky epsilon-greedy exploration")
    parser.add_argument("--explore-eps", type=float, default=0.05)
    parser.add_argument("--explore-eps-end", type=float, default=None,
                        help="epsilon at the end of the run (default: constant)")
    parser.add_argument("--explore-hold", default="4,8,16,32",
                        help="comma separated segment lengths in decisions")
    parser.add_argument("--explore-weight", type=float, default=0.3,
                        help="policy-loss weight of a forced (exploration) head; the other "
                             "heads of that sample keep weight 1")
    parser.add_argument("--explore-weight-end", type=float, default=None,
                        help="forced-head weight at the end of the run (default: constant)")
    parser.add_argument("--explore-mode", default="mixed",
                        choices=("mixed", "direction", "throttle", "drift", "drive", "all",
                                 "slide", "nolift", "temper"),
                        help="which heads a random segment perturbs; nolift = hold the throttle "
                             "whenever the policy wants to lift while a booster is running; "
                             "temper = sample the drift head from softmax(logit / tau) with an "
                             "importance-weighted loss instead of forcing an action")
    parser.add_argument("--explore-tau", type=float, default=2.0,
                        help="temper: temperature of the drift-head sampling distribution")
    parser.add_argument("--explore-min-remaining", type=int, default=0,
                        help="nolift: only hold when the booster has more than this many ms left")
    parser.add_argument("--explore-where", default="", choices=("", "poor"),
                        help="restrict perturbations to a state predicate on the raw "
                             "observation (poor: no booster, no boost running, gauge < 0.6)")
    parser.add_argument("--eval-every-updates", type=int, default=0,
                        help="if > 0, evaluate every N updates instead of --eval-interval seconds")
    parser.add_argument("--rollback", action="store_true",
                        help="after an evaluation that is worse than the best mean by more than "
                             "--rollback-margin, or has more wall hits than the best policy or "
                             "a DNF, reload best.pt (policy + observation normaliser) and "
                             "continue from there")
    parser.add_argument("--rollback-margin", type=float, default=0.05,
                        help="seconds of mean regression that triggers a rollback")
    parser.add_argument("--no-export", action="store_true",
                        help="never write .ksv / action-log exports (smoke tests)")
    parser.add_argument("--eval-noise", type=float, default=0.0,
                        help="probability per decision of overriding one random head with a "
                             "random key for one to three decisions in the noisy evaluation "
                             "episodes (mulberry32 seeded per episode, as in "
                             "tools/noise-eval.mjs, so every checkpoint sees the same noise)")
    parser.add_argument("--eval-noise-episodes", type=int, default=0,
                        help="how many evaluation episodes get action noise: the last N. "
                             "Episode 0 is the benchmark race and always stays clean. "
                             "Default with --eval-noise: half of the episodes")
    return parser.parse_args(argv)


def stage_defaults(args):
    if args.stage == 2:
        if args.lr == 3e-4:
            args.lr = 3e-4
        if args.entropy == 0.01:
            args.entropy = 0.01
    return args


class Trainer:
    def __init__(self, args):
        self.args = args
        self.decision_ms = int(args.decision_ms)
        if self.decision_ms <= 0 or self.decision_ms % 4 != 0:
            raise SystemExit("--decision-ms must be a positive multiple of 4")
        self.decision_seconds = self.decision_ms / 1000.0
        # Workers and the export subprocess both import env/env.mjs; set the
        # decision interval before the pool or any child process is created.
        os.environ["KART_DECISION_MS"] = str(self.decision_ms)
        self.eval_max_steps = int(args.eval_max_steps or (9000 * 32 / self.decision_ms))
        self.stage = args.stage
        self.time_cost_per_second = (float(args.time_cost_per_second)
                                     if self.stage == 3 else 0.0)
        # Workers inherit this and pass it to KartSimEnv.
        os.environ["KART_TIME_COST_PER_SECOND"] = str(self.time_cost_per_second)
        if args.reward_timego:
            os.environ["KART_REWARD_TIMEGO"] = "1"
        self.reward_scale = float(args.reward_scale)
        self.hours = args.smoke if args.smoke > 0 else args.hours
        self.device = args.device
        torch.set_num_threads(max(1, args.threads))
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        self.rng = np.random.default_rng(args.seed)
        self.stats = RunningStats()
        self.stop_requested = False
        self.gauge_bonus = self.stage == 1
        self.stage_elapsed_base = 0.0
        self.global_steps = 0
        self.update_count = 0
        self.best = {"finishMs": None, "meanMs": None, "file": None, "exported": None,
                     "stage": None}
        # Plateau bookkeeping: how the evaluations of this run went.
        self.eval_count = 0
        self.accept_count = 0
        self.reject_count = 0
        self.last_accept_update = 0
        self.last_accept_eval = 0
        self._train_log_offset = 0
        self._eval_log_offset = 0
        self.eval_history = []
        self.start_time = time.time()
        self.last_eval_time = time.time()  # first eval after one interval
        self.last_status_time = 0.0
        self.latest_metrics = {}
        self.pool = None
        self.peak_rss_mb = 0.0
        self.last_mem_check = 0.0

        name = args.run_name or f"s{self.stage}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.run_dir = Path(args.run_dir) if args.run_dir else RL_ROOT / "runs" / name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.export_dir = RL_ROOT / "exports"
        self.export_dir.mkdir(parents=True, exist_ok=True)
        (RL_ROOT / "runs" / "latest.json").write_text(json.dumps({"runDir": str(self.run_dir)}))

        self.actor_hidden = int(args.actor_hidden) if args.actor_hidden else 256
        entropy_head_scale = tuple(
            float(v) for v in str(args.entropy_head_scale).split(","))
        if len(entropy_head_scale) != 5:
            raise SystemExit("--entropy-head-scale needs 5 comma-separated numbers")
        self.far_init_scale = float(args.far_init_scale)
        self.policy = ActorCritic(OBS_DIM, 256, device=self.device,
                                  actor_hidden=self.actor_hidden, critic_hidden=256,
                                  logit_temperature=float(args.logit_temperature))
        self.rms = RunningMeanStd(OBS_DIM)
        self.ppo = PPOConfig(gamma=args.gamma, gae_lambda=args.gae_lambda,
                             clip_eps=args.clip, epochs=args.epochs,
                             minibatch_size=args.minibatch, lr=args.lr,
                             entropy_coef=args.entropy, value_coef=args.value_coef,
                             max_grad_norm=args.max_grad_norm,
                             entropy_head_scale=entropy_head_scale,
                             policy_loss_scale=float(args.policy_loss_scale),
                             margin_coef=float(args.margin_coef), margin=float(args.margin),
                             entropy_single_coef=bool(args.entropy_single))
        # Group 0 is the actor, group 1 the critic, so the critic can be
        # re-fitted at its own rate without touching the actor.
        self.optimizer = torch.optim.Adam(
            [{"params": list(self.policy.actor.parameters()), "lr": args.lr},
             {"params": list(self.policy.critic.parameters()), "lr": args.lr}], eps=1e-5)
        self.explorer = None
        self.explore_eps = float(args.explore_eps)
        self.explore_eps_end = (float(args.explore_eps_end) if args.explore_eps_end is not None
                                else float(args.explore_eps))
        self.explore_hold = [int(part) for part in str(args.explore_hold).split(",") if part.strip()]
        self.explore_weight = float(args.explore_weight)

        if args.init:
            self.init_optimizer = not args.no_init_optimizer
            self.load_init(args.init)
        if args.resume:
            self.load_checkpoint(args.resume)

        self.config = {
            "stage": self.stage, "hours": self.hours, "workers": args.workers,
            "envsPerWorker": args.envs_per_worker, "rollout": args.rollout,
            "epochs": args.epochs, "minibatch": args.minibatch,
            "lr": args.lr, "lrEnd": args.lr_end, "entropy": args.entropy,
            "rewardTimego": bool(args.reward_timego), "entropySingle": bool(args.entropy_single),
            "criticOnlyUpdates": int(args.critic_only_updates), "criticLr": float(args.critic_lr),
            "criticWarmupLr": float(args.critic_warmup_lr), "evalSet": args.eval_set,
            "entropyEnd": args.entropy_end, "entropyHeadScale": list(entropy_head_scale),
            "logitTemperature": float(args.logit_temperature),
            "gamma": args.gamma,
            "gaeLambda": args.gae_lambda, "clip": args.clip,
            "device": self.device, "threads": args.threads, "seed": args.seed,
            "gaugeBonus": self.gauge_bonus, "decisionMs": self.decision_ms,
            "timeCostPerSecond": self.time_cost_per_second,
            "rewardScale": self.reward_scale,
            "actorHidden": self.actor_hidden,
            "obsDim": OBS_DIM,
            "farInitScale": self.far_init_scale,
            "exploreEnvs": int(args.explore_envs),
            "exploreEps": self.explore_eps,
            "exploreEpsEnd": self.explore_eps_end,
            "exploreHold": self.explore_hold,
            "exploreWeight": self.explore_weight,
            "exploreMode": args.explore_mode,
            "runEnv": {key: os.environ.get(key) for key in (
                "KART_SPAWN_BIAS", "KART_SPAWN_BIAS_FRAC", "KART_SPAWN_BOOST_FRAC",
                "KART_SPAWN_POOR_BIAS", "KART_SPAWN_BIAS_GAUGE", "KART_SPAWN_BIAS_NITRO",
                "KART_SPAWN_BIAS_INSTANT", "KART_OBS_EXTRA", "KART_OBS_TERRAIN",
                "KART_GAUGE_BONUS", "KART_MINI_BONUS", "KART_WALL_PENALTY",
                "KART_SPAWN_INSTANT", "KART_SPAWN_GAUGE", "KART_SPAWN_NITRO",
                "KART_SPAWN_SPEED_PROFILE", "KART_SPAWN_SPEED_SIGMA",
                "KART_SPAWN_SPEED_MIN", "KART_SPAWN_SPEED_MAX",
                "KART_SPAWN_POOR_FRAC", "KART_SPAWN_NITRO_P1", "KART_SPAWN_NITRO_P2",
                "KART_OBS_DUAL", "KART_OBS_HOLD", "KART_OBS_STACK",
                "KART_REWARD_ROUTE", "KART_MASK_BOOST", "KART_MASK_BOOST_MS",
                "KART_START_SLOT")},
            # Everything else that can change what a run means: the command
            # line, every KART_* variable (not only the known ones) and the
            # hash of the trainer / environment sources.
            "command": list(sys.argv),
            "env": {key: value for key, value in sorted(os.environ.items())
                    if key.startswith("KART_")},
            "codeHash": code_fingerprint(),
        }
        atomic_json(self.run_dir / "config.json", self.config)
        (self.run_dir / "metrics.jsonl").touch()

    # --- checkpointing -------------------------------------------------
    def checkpoint_payload(self):
        return {
            "model": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rms": self.rms.state_dict(),
            "meta": {
                "stage": self.stage, "globalSteps": self.global_steps,
                "updates": self.update_count, "stageElapsed": self.stage_elapsed(),
                "best": self.best, "evalHistory": self.eval_history[-20:],
                "config": self.config, "savedAt": now_iso(),
            },
        }

    def save_checkpoint(self, name="ckpt.pt"):
        tmp = self.run_dir / (name + ".tmp")
        torch.save(self.checkpoint_payload(), tmp)
        os.replace(tmp, self.run_dir / name)

    def load_init(self, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        state = data.get("model", data)
        state_changed = False
        if isinstance(state, dict) and "actor" in state and "critic" in state:
            old_dim = int(state["actor"]["trunk.0.weight"].shape[1])
            actor_state = expand_obs_state_dict(state["actor"], OBS_DIM, "trunk")
            critic_state = expand_obs_state_dict(state["critic"], OBS_DIM, "net")
            if self.far_init_scale and old_dim < OBS_DIM:
                actor_state = warm_far_lookahead_columns(
                    actor_state, "trunk", scale=self.far_init_scale)
                critic_state = warm_far_lookahead_columns(
                    critic_state, "net", scale=self.far_init_scale)
                print(f"[train] warm far look-ahead columns at scale {self.far_init_scale}",
                      flush=True)
            old_h = int(actor_state["trunk.0.weight"].shape[0])
            if old_h != self.actor_hidden:
                actor_state = widen_actor_state_dict(actor_state, self.actor_hidden)
                print(f"[train] widened actor {old_h} -> {self.actor_hidden}", flush=True)
            state_changed = old_dim != OBS_DIM or old_h != self.actor_hidden
            self.policy.actor.load_state_dict(actor_state)
            self.policy.critic.load_state_dict(critic_state)
        else:
            self.policy.load_state_dict(state)
        if "rms" in data:
            self.rms.load_state_dict(data["rms"])
            if (OBS_STACK_LAGS and self.rms.mean.shape[0] == BASE_OBS_DIM
                    and OBS_DIM > BASE_OBS_DIM):
                self.rms.expand_to_repeated(OBS_DIM, BASE_OBS_DIM)
            else:
                self.rms.expand_to(OBS_DIM)
        # A cold Adam has no second-moment estimate, so its first update moves
        # every weight by ~lr per minibatch in the sign of a noisy gradient:
        # a 2e-3 kick that a converged policy does not recover from. The
        # checkpoint's moments make the first steps small and well-directed.
        # An expanded observation/actor has different parameter shapes; the old
        # moments cannot be loaded, so start with a fresh optimizer instead of
        # crashing on the first update.
        if self.init_optimizer and data.get("optimizer") and not state_changed:
            try:
                self.optimizer.load_state_dict(data["optimizer"])
                print("[train] restored Adam moments from the init checkpoint", flush=True)
            except Exception as error:  # noqa: BLE001
                print(f"[train] init optimizer state not restored: {error}", flush=True)
        elif state_changed:
            print("[train] init optimizer skipped after model expansion", flush=True)
        print(f"[train] initialised from {path}", flush=True)

    def load_checkpoint(self, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(data["model"])
        self.rms.load_state_dict(data["rms"])
        try:
            self.optimizer.load_state_dict(data["optimizer"])
        except Exception as error:  # noqa: BLE001
            print(f"[train] optimizer state not restored: {error}", flush=True)
        meta = data.get("meta", {})
        self.global_steps = int(meta.get("globalSteps", 0))
        self.update_count = int(meta.get("updates", 0))
        self.stage_elapsed_base = float(meta.get("stageElapsed", 0.0))
        self.best = meta.get("best", self.best)
        self.eval_history = meta.get("evalHistory", [])
        print(f"[train] resumed {path} update={self.update_count} steps={self.global_steps}",
              flush=True)

    def stage_elapsed(self):
        return self.stage_elapsed_base + (time.time() - self.start_time)

    def schedule(self):
        progress = 0.0
        total = max(1.0, self.hours * 3600.0)
        progress = min(1.0, max(0.0, self.stage_elapsed() / total))
        if self.stage >= 2:
            lr = self.args.lr + (self.args.lr_end - self.args.lr) * progress
            ent = self.args.entropy + (self.args.entropy_end - self.args.entropy) * progress
        else:
            lr, ent = self.args.lr, self.args.entropy
        return lr, ent, progress

    # --- evaluation ----------------------------------------------------
    # Evaluation runs in its own worker pool: E full races from the official
    # start that differ only by a tiny launch perturbation (grid slot 0/1 and
    # one forced steering decision 48 ms after GO). A single deterministic
    # race is one trajectory of a chaotic drift system; the spread over
    # perturbations is what tells whether the policy really got better.
    EVAL_VARIANTS = ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 0), (1, 0))
    PERTURB_STEPS = (3, 4)
    # With 16 evaluation episodes the same eight variants run again with the
    # forced steering two decisions later, so the mean covers twice as many
    # perturbations and a policy that only survives the first set is rejected.
    PERTURB_STEPS_B = (5, 6)
    DNF_PENALTY_MS = 240_000
    # Score of a noisy race that does not finish, at the finish line (progress 1).
    NOISY_DNF_BASE_MS = 97_000
    # How far the clean races may fall behind the best policy before a segment
    # is rejected (milliseconds of clean mean; the means are in milliseconds).
    CLEAN_REGRESSION_MS = 100.0
    # Action noise for the robustness half of an evaluation: per head, the key
    # values a random override may take (direction 4, throttle 3, the rest 2).
    NOISE_HEAD_SETS = ((0, 1, 2, 3), (0, 1, 2), (0, 1), (0, 1), (0, 1))

    @staticmethod
    def _mulberry(seed: int):
        """mulberry32, the generator tools/noise-eval.mjs uses."""
        state = seed & 0xFFFFFFFF

        def rand() -> float:
            nonlocal state
            state = (state + 0x6D2B79F5) & 0xFFFFFFFF
            t = state
            t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
            t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
            return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

        return rand

    def evaluate(self) -> dict:
        self.policy.eval()
        pool = self.eval_pool
        count = pool.n_envs
        noise_p = float(getattr(self.args, "eval_noise", 0.0) or 0.0)
        noisy_count = int(getattr(self.args, "eval_noise_episodes", 0) or 0)
        if noise_p > 0 and noisy_count <= 0:
            noisy_count = count // 2
        noisy_from = count - min(count, noisy_count) if noise_p > 0 else count
        spawns = []
        eval_variants = self.eval_variants()
        for i in range(count):
            slot, _pattern = eval_variants[i % len(eval_variants)]
            # The worker reads the grid slot from the `lane` field of a start
            # spawn; startSlot keeps the exported action log self-describing.
            spawns.append({"kind": "start", "s": 0.0, "lane": float(slot), "speed": 0.0,
                           "nitro": 0, "instant": 0.0, "gauge": 0.0, "lap": 0,
                           "startWindow": True, "startSlot": int(slot)})
        seed = self.args.seed + 900000
        # Telemetry of this round only: the workers append one line per
        # finished episode to the evaluation log.
        try:
            self._eval_log_offset = self.eval_episode_log.stat().st_size
        except OSError:
            self._eval_log_offset = 0
        batch = merge_batches([pool.reset_one(i, 3, seed + i, spawns[i]) for i in range(count)])
        frozen = np.zeros(count, dtype=bool)
        steps = np.zeros(count, dtype=np.int64)
        actions_log = [[] for _ in range(count)]
        records = [None] * count
        noise_rand = [self._mulberry(seed + i) if i >= noisy_from else None for i in range(count)]
        noise_left = [0] * count
        noise_head = [0] * count
        noise_value = [0] * count
        lean = bool(getattr(self, "lean_eval", False))
        try:
            for _ in range(self.eval_max_steps):
                if frozen.all():
                    break
                obs = self.rms.normalize(batch.obs)
                if lean:
                    actions = self.policy.greedy_actions(obs, mask=batch.mask)
                else:
                    actions, _, _, _ = self.policy.act(obs, deterministic=True, mask=batch.mask)
                for i in range(count):
                    if frozen[i]:
                        continue
                    for pstep, psteer in eval_variants[i % len(eval_variants)][1]:
                        if int(steps[i]) == pstep:
                            actions[i, 0] = psteer
                    if noise_rand[i] is not None:
                        if noise_left[i] > 0:
                            noise_left[i] -= 1
                        elif noise_rand[i]() < noise_p:
                            head = min(4, int(noise_rand[i]() * 5))
                            values = self.NOISE_HEAD_SETS[head]
                            noise_head[i] = head
                            noise_value[i] = values[min(len(values) - 1,
                                                        int(noise_rand[i]() * len(values)))]
                            noise_left[i] = int(noise_rand[i]() * 3)
                        if noise_left[i] > 0:
                            actions[i, noise_head[i]] = noise_value[i]
                    if not lean or i == 0:
                        actions_log[i].append([int(a) for a in actions[i]])
                batch = pool.step(actions)
                steps += (~frozen).astype(np.int64)
                for i in range(count):
                    if frozen[i] or not batch.done[i]:
                        continue
                    frozen[i] = True
                    records[i] = {
                        "finished": bool(batch.finished[i]),
                        "finishMs": int(batch.finish_ms[i]) if batch.finished[i] else None,
                        "wallTicks": int(batch.wall_ticks[i]),
                        "failCode": int(batch.fail[i]),
                        "distance": float(batch.distance[i]),
                        "speed": float(batch.speed[i]),
                        "boostUses": int(batch.boost_uses[i]),
                        "instantUses": int(batch.instant_uses[i]),
                        "gaugeWasted": float(batch.gauge_wasted[i]),
                    }
        finally:
            self.policy.train()
        # First finished episode per environment index in this round. A worker
        # auto-resets an environment the moment its race ends, so later lines
        # for the same index belong to the next training-distribution episode.
        rows, self._eval_log_offset = read_new_lines(self.eval_episode_log,
                                                     self._eval_log_offset)
        pid_to_worker = {int(w.hello.get("pid", -1)): i for i, w in enumerate(pool._workers)}
        telemetry: dict[int, dict] = {}
        for row in rows:
            worker = pid_to_worker.get(int(row.get("pid", -2)))
            if worker is None or row.get("kind") != "eval":
                continue
            index = worker * pool.envs_per_worker + int(row.get("env", -1))
            if 0 <= index < count and index not in telemetry:
                telemetry[index] = row
        for i, record in enumerate(records):
            if i in telemetry:
                record["telemetry"] = telemetry[i]
            if record is None:
                record = {"finished": False, "finishMs": None, "wallTicks": 0, "failCode": -1,
                          "distance": float(batch.distance[i]), "speed": 0.0, "boostUses": 0,
                          "instantUses": 0, "gaugeWasted": 0.0}
                records[i] = record
            slot, pattern = eval_variants[i % len(eval_variants)]
            steer = pattern[0][1] if pattern else 0
            record.update({"at": now_iso(), "slot": slot, "steer": steer,
                           "pattern": pattern,
                           "noisy": bool(i >= noisy_from),
                           "seed": seed + i, "steps": int(steps[i]),
                           "spawn": spawns[i], "actions": actions_log[i]})
        scored = []
        race_distance = float(pool.hello.get("lapLength", 3454.97)) * float(pool.hello.get("lapTarget", 2))
        for r in records:
            if r["finished"]:
                scored.append(r["finishMs"])
            elif r["noisy"]:
                # A noisy race that ends on a wall is scored by how far it got:
                # one race length at the finish line, two at the start line.
                # A flat 240 s would only count DNFs and say nothing about the
                # ones that nearly made it.
                progress = min(1.0, max(0.0, r["distance"] / race_distance))
                scored.append(self.NOISY_DNF_BASE_MS * (2.0 - progress))
            else:
                scored.append(self.DNF_PENALTY_MS)
        finished = [r for r in records if r["finished"]]
        # The exported record is always a clean race; episode 0 is the benchmark.
        clean = [r for r in records if not r["noisy"]]
        best_record = min(clean, key=lambda r: (not r["finished"],
                                                r["finishMs"] if r["finished"] else 10**9))
        return {
            "finished": len(finished) == count,
            "nFinished": len(finished),
            "episodes": count,
            "finishMs": best_record["finishMs"],
            "meanMs": round(float(np.mean(scored)), 1),
            "cleanMeanMs": round(float(np.mean(scored[:noisy_from])), 1),
            "cleanWallTicks": int(sum(r["wallTicks"] for r in records[:noisy_from])),
            "noisyFinished": int(sum(1 for r in records[noisy_from:] if r["finished"])),
            "noisyEpisodes": int(count - noisy_from),
            "medianMs": round(float(np.median(scored)), 1),
            "wallTicks": int(sum(r["wallTicks"] for r in records)),
            "boostUses": round(float(np.mean([r["boostUses"] for r in records])), 1),
            "instantUses": round(float(np.mean([r["instantUses"] for r in records])), 1),
            "gaugeWasted": round(float(np.mean([r["gaugeWasted"] for r in records])), 2),
            "variants": [{"slot": r["slot"], "steer": r["steer"], "noisy": r["noisy"],
                          "finished": r["finished"], "finishMs": r["finishMs"],
                          "wallTicks": r["wallTicks"], "failCode": r["failCode"]}
                         for r in records],
            "best": best_record,
            # Episode 0 is the benchmark configuration (slot 0, no forced
            # steering). Only this race can be a record; "best" above is just
            # the fastest race of the round and may be a perturbed start.
            "benchmarkRecord": records[0],
            "benchmarkMs": (int(records[0]["finishMs"]) if records[0]["finished"] else None),
            # Episode 0 is the benchmark race: its sector times say where the
            # policy loses time, in every evaluation and not only in the best.
            "benchmark": compact_telemetry(records[0].get("telemetry")),
            "telemetry": [compact_telemetry(r.get("telemetry")) for r in records],
        }

    def eval_variants(self):
        """(slot, [(decision, forced direction), ...]) per evaluation episode."""
        if getattr(self.args, "eval_set", "legacy8") == "legacy8":
            # The historical protocol: decisions 3-4 for the first eight
            # episodes, 5-6 for the next eight (PERTURB_STEPS_B).
            out = [(slot, [] if steer == 0 else [(s, steer) for s in self.PERTURB_STEPS])
                   for slot, steer in self.EVAL_VARIANTS]
            out += [(slot, [] if steer == 0 else [(s, steer) for s in self.PERTURB_STEPS_B])
                    for slot, steer in self.EVAL_VARIANTS]
            return out
        return VARIANT_SETS[self.args.eval_set]()

    def log_event(self, event: dict):
        """Append one accept / rollback event to metrics.jsonl."""
        with open(self.run_dir / "metrics.jsonl", "a") as handle:
            handle.write(json.dumps({"t": now_iso(), **event}) + "\n")

    def log_eval(self, result: dict) -> dict:
        entry = {
            "update": self.update_count,
            "finished": result["finished"],
            "nFinished": result["nFinished"],
            "finishMs": result["finishMs"],
            "benchmarkMs": result.get("benchmarkMs"),
            "meanMs": result["meanMs"],
            "cleanMeanMs": result["cleanMeanMs"],
            "noisyFinished": result["noisyFinished"],
            "noisyEpisodes": result["noisyEpisodes"],
            "medianMs": result["medianMs"],
            "wallTicks": result["wallTicks"],
            "boostUses": result["boostUses"],
            "instantUses": result["instantUses"],
            "gaugeWasted": result["gaugeWasted"],
            "variants": result["variants"],
            "benchmark": result.get("benchmark"),
            "at": now_iso(),
        }
        self.stats.eval_history.append(entry)
        self.eval_history = self.stats.eval_history[-20:]
        with open(self.run_dir / "metrics.jsonl", "a") as handle:
            handle.write(json.dumps({"type": "eval", "t": now_iso(), **entry}) + "\n")
        print(f"[train] eval mean {result['meanMs']:.0f}ms "
              f"clean {result['cleanMeanMs']:.0f}ms "
              f"noisy {result['noisyFinished']}/{result['noisyEpisodes']} "
              f"median {result['medianMs']:.0f}ms best {result['finishMs']} "
              f"finished {result['nFinished']}/{result['episodes']} "
              f"walls {result['wallTicks']} boost {result['boostUses']} "
              f"waste {result['gaugeWasted']}", flush=True)
        return entry

    def maybe_export_best(self, result: dict):
        out_name = None
        # Only the benchmark race (slot 0, no forced steering) is a record. A
        # perturbed-start variant that happens to be the fastest race of an
        # evaluation is not: relay9a once "exported" 97,080 ms from a variant
        # whose policy took 103 s with 7 wall ticks on the benchmark start.
        record = result.get("benchmarkRecord") or result["best"]
        if int(record.get("slot", -1)) != 0 or int(record.get("steer", -1)) != 0:
            return None
        if not record["finished"] or not record["finishMs"]:
            return None
        # Promote on the perturbed-start mean (robust), not on one race.
        previous = self.best.get("meanMs")
        mean_ms = float(result["meanMs"])
        clean_ms = float(result.get("cleanMeanMs", mean_ms))
        previous_clean = self.best.get("cleanMeanMs")
        clean_ok = (previous_clean is None
                    or clean_ms <= float(previous_clean) + self.CLEAN_REGRESSION_MS)
        improved_mean = (previous is None or mean_ms < previous) and clean_ok
        faster = (self.best.get("finishMs") is None
                  or record["finishMs"] < self.best["finishMs"])
        if not (improved_mean or faster):
            return None
        ms = int(record["finishMs"])
        minutes, rest = divmod(ms, 60000)
        seconds, centis = divmod(rest, 1000)
        centis //= 10
        tag = f"s{self.stage}_{minutes:02d}m{seconds:02d}s{centis:02d}"
        out_name = f"best_{tag}.ksv"
        actions_path = self.export_dir / f"best_{tag}.actions.json"
        if actions_path.exists():
            # A different race with the same finish time must not replace an
            # exported record under the same name.
            try:
                existing = json.loads(actions_path.read_text()).get("actions")
            except Exception:  # noqa: BLE001
                existing = None
            if existing != record["actions"]:
                suffix = 2
                while (self.export_dir / f"best_{tag}_r{suffix}.actions.json").exists():
                    suffix += 1
                tag = f"{tag}_r{suffix}"
                out_name = f"best_{tag}.ksv"
                actions_path = self.export_dir / f"best_{tag}.actions.json"
        payload = {
            "version": 1, "stage": self.stage, "track": "village_R01",
            "decisionMs": self.decision_ms,
            "spawn": record["spawn"], "actions": record["actions"],
            "finishTimeMs": ms, "wallTicks": record["wallTicks"],
            "startSlot": int(record["slot"]), "slot": record["slot"], "steer": record["steer"],
            "evalMeanMs": mean_ms, "evalVariants": result["variants"],
            "exportedAt": now_iso(),
        }
        actions_path.write_text(json.dumps(payload))
        out_path = self.export_dir / out_name
        if not self.export_ksv(actions_path, out_path):
            # The fresh-process replay did not finish. Keep the action
            # log for debugging, but do not promote a fake record.
            print(f"[train] discard unreproducible record {out_name}; "
                  f"actions kept at {actions_path}", flush=True)
            return None
        self.best = {"finishMs": (ms if faster else self.best.get("finishMs")),
                     "meanMs": (mean_ms if improved_mean else previous),
                     "cleanMeanMs": (clean_ms if improved_mean
                                     else self.best.get("cleanMeanMs")),
                     "cleanWallTicks": (int(result["cleanWallTicks"]) if improved_mean
                                        else self.best.get("cleanWallTicks", 0)),
                     "wallTicks": (int(result["wallTicks"]) if improved_mean
                                   else self.best.get("wallTicks", 0)),
                     "file": str(actions_path),
                     "exported": out_name, "stage": self.stage, "at": now_iso()}
        # best.pt is the policy with the best perturbed-start mean. A run that
        # only produced a faster single race still gets its .ksv exported, but
        # must not replace best.pt with a policy whose mean is worse.
        if improved_mean:
            self.save_checkpoint("best.pt")
        self.notify_webhook(record, result)
        return out_name

    def export_ksv(self, actions_path: Path, out_path: Path):
        cmd = [os.environ.get("KART_NODE", "node"),
               "--import", "./env/register-raw.mjs", "--import", "tsx",
               "tools/export-ksv.mjs", str(actions_path), str(out_path)]
        try:
            proc = subprocess.run(cmd, cwd=str(RL_ROOT), capture_output=True, text=True,
                                  timeout=300)
            if proc.returncode != 0:
                print(f"[train] ksv export failed: {proc.stderr[-800:]}", flush=True)
                return False
            print(f"[train] exported {out_path.name}", flush=True)
            return True
        except Exception as error:  # noqa: BLE001
            print(f"[train] ksv export error: {error}", flush=True)
            return False

    def notify_webhook(self, record, result=None):
        url = self.args.webhook or os.environ.get("KART_WEBHOOK", "")
        if not url:
            return
        try:
            import urllib.request
            mean = result["meanMs"] / 1000 if result else float("nan")
            body = json.dumps({
                "text": f"KartSim PPO 新纪录 {record['finishMs'] / 1000:.2f}s "
                        f"(8 变体均值 {mean:.2f}s) stage {self.stage} "
                        f"walls {record['wallTicks']}",
            }).encode()
            request = urllib.request.Request(url, data=body,
                                             headers={"Content-Type": "application/json"})
            urllib.request.urlopen(request, timeout=5).read()
        except Exception as error:  # noqa: BLE001
            print(f"[train] webhook failed: {error}", flush=True)

    # --- status --------------------------------------------------------
    def memory_usage(self):
        now = time.time()
        if self.pool is not None and now - self.last_mem_check > 10:
            self.last_mem_check = now
            try:
                stats = self.pool.worker_stats()
                total = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + stats["workerRss"]
            except Exception:
                total = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            self.peak_rss_mb = max(self.peak_rss_mb, total / 1048576)
        return self.peak_rss_mb

    def write_status(self, extra=None):
        fps = self.stats.fps
        exports = [p.name for p in sorted(self.export_dir.glob("*.ksv"),
                                          key=lambda p: p.stat().st_mtime)][-12:]
        status = {
            "stage": self.stage,
            "stageLabel": ("阶段1 · 从零学习集气" if self.stage == 1
                           else "阶段2 · 纯冲圈速" if self.stage == 2
                           else "阶段3 · 时间成本冲圈"),
            "runDir": str(self.run_dir),
            "startedAt": self.start_time,
            "elapsedSec": self.stage_elapsed(),
            "stageHours": self.hours,
            "update": self.update_count,
            "globalSteps": self.global_steps,
            "fps": fps,
            "simX": fps * self.decision_seconds,
            "bestFinishMs": self.best.get("finishMs"),
            "bestMeanMs": self.best.get("meanMs"),
            "bestExport": self.best.get("exported"),
            "medianEvalMs": self.stats.median_eval(),
            "lastEval": self.eval_history[-1] if self.eval_history else None,
            "evalHistory": self.eval_history[-20:],
            "metrics": self.latest_metrics,
            "exports": exports[-12:],
            "device": self.device,
            "rssMB": round(self.memory_usage(), 1),
            "peakRssMB": round(self.memory_usage(), 1),
            "workers": self.args.workers,
            "envsPerWorker": self.args.envs_per_worker,
            "plateau": {
                "evals": self.eval_count, "accepts": self.accept_count,
                "rejects": self.reject_count,
                "lastAcceptUpdate": self.last_accept_update,
                "updatesSinceAccept": self.update_count - self.last_accept_update,
                "evalsSinceAccept": self.eval_count - self.last_accept_eval,
                "bestMeanMs": self.best.get("meanMs"),
                "bestCleanMeanMs": self.best.get("cleanMeanMs"),
                "verdict": ("no evaluation yet" if self.eval_count == 0
                            else "starting" if self.accept_count == 0
                            and self.eval_count - self.last_accept_eval < 4
                            else "improving" if self.eval_count - self.last_accept_eval < 4
                            else "plateau"),
            },
            "updatedAt": now_iso(),
        }
        if extra:
            status.update(extra)
        atomic_json(self.run_dir / "status.json", status)

    # --- training ------------------------------------------------------
    def run(self):
        args = self.args
        self.train_episode_log = self.run_dir / "episodes-train.jsonl"
        self.eval_episode_log = self.run_dir / "episodes-eval.jsonl"
        self.pool = WorkerPool(workers=args.workers, envs_per_worker=args.envs_per_worker,
                               seed=args.seed, gauge_bonus=self.gauge_bonus,
                               log_name=f"s{self.stage}-worker",
                               episode_log=self.train_episode_log, episode_kind="train")
        eval_envs = max(1, int(args.eval_episodes))
        # One process per four evaluation races: the evaluation is a serial
        # physics replay, and with short hill-climb segments it is the part
        # that sets the wall-clock cost of a segment.
        eval_workers = max(1, min(4, eval_envs // 4))
        self.eval_pool = WorkerPool(workers=eval_workers,
                                    envs_per_worker=eval_envs // eval_workers,
                                    seed=args.seed + 900000,
                                    gauge_bonus=self.gauge_bonus, log_name="eval-worker",
                                    episode_log=self.eval_episode_log, episode_kind="eval")
        print(f"[train] pool ready: {self.pool.n_envs} envs, "
              f"{self.pool.startup_seconds:.1f}s startup, device={self.device}; "
              f"eval pool {eval_envs} perturbed starts on {eval_workers} workers", flush=True)
        n_envs = self.pool.n_envs
        buffer = RolloutBuffer(args.rollout, n_envs)
        if args.init and not args.resume and not args.no_eval:
            # A run that starts from a checkpoint must not promote a worse
            # policy over it: evaluate the starting policy and seed the run's
            # best with it. best.pt is a copy of the init until something
            # beats it on the perturbed-start mean.
            print("[train] evaluating the starting policy...", flush=True)
            result = self.evaluate()
            self.log_eval(result)
            self.best["meanMs"] = float(result["meanMs"])
            self.best["cleanMeanMs"] = float(result["cleanMeanMs"])
            self.best["wallTicks"] = int(result["wallTicks"])
            self.best["cleanWallTicks"] = int(result["cleanWallTicks"])
            if result["benchmarkRecord"]["finished"]:
                self.best["finishMs"] = int(result["benchmarkRecord"]["finishMs"])
            shutil.copyfile(args.init, self.run_dir / "best.pt")
            self.write_status({"lastEval": self.eval_history[-1]})
        batch = self.pool.reset_all(mode=2, seed=args.seed + 500000 + self.update_count)
        obs_raw = batch.obs
        deadline = self.start_time + max(0.0, self.hours * 3600.0 - self.stage_elapsed_base)
        last_log = time.time()
        if args.explore_envs > 0:
            active = min(n_envs, args.explore_envs)
            if args.explore_mode == "nolift":
                self.explorer = NoLiftPractice(self.explore_hold, self.rng, active,
                                               args.explore_min_remaining)
                print(f"[train] no-lift practice on {active} envs hold={self.explore_hold} "
                      f"weight={self.explore_weight}->{args.explore_weight_end} "
                      f"min_remaining_ms={args.explore_min_remaining}", flush=True)
            elif args.explore_mode == "temper":
                self.explorer = TemperExplorer(
                    args.explore_tau, self.rng, active,
                    where=WHERE[args.explore_where] if args.explore_where else None)
                print(f"[train] tempered drift sampling on {active} envs tau={args.explore_tau} "
                      f"where={args.explore_where or 'anywhere'}", flush=True)
            else:
                eps = np.zeros(n_envs, dtype=np.float64)
                eps[:active] = self.explore_eps
                self.explorer = StickyExplorer(
                    eps, self.explore_hold, self.rng, args.explore_mode,
                    where=WHERE[args.explore_where] if args.explore_where else None)
                print(f"[train] sticky exploration on {active} envs "
                      f"eps={self.explore_eps}->{self.explore_eps_end} hold={self.explore_hold} "
                      f"mode={args.explore_mode} where={args.explore_where or 'anywhere'}",
                      flush=True)

        while not self.stop_requested:
            if time.time() >= deadline:
                print("[train] stage time budget reached", flush=True)
                break
            if args.max_updates and self.update_count >= args.max_updates:
                break
            lr, ent, progress = self.schedule()
            critic_only = self.update_count < int(args.critic_only_updates)
            critic_lr = (float(args.critic_warmup_lr) if critic_only
                         else (float(args.critic_lr) or lr))
            for index, group in enumerate(self.optimizer.param_groups):
                group["lr"] = (lr if index == 0 else critic_lr) * float(args.lr_sign)
            self.ppo.entropy_coef = ent
            self.ppo.actor_frozen = critic_only
            eps_now = None
            if isinstance(self.explorer, StickyExplorer):
                eps_now = self.explore_eps + (self.explore_eps_end - self.explore_eps) * progress
                eps_vec = np.zeros(n_envs, dtype=np.float64)
                eps_vec[:min(n_envs, args.explore_envs)] = eps_now
                self.explorer.set_eps(eps_vec)
            forced_steps = np.zeros((args.rollout, n_envs, 5), dtype=bool)
            if isinstance(self.explorer, TemperExplorer):
                # float per-head PPO weights (importance ratios), 1.0 elsewhere
                forced_steps = np.ones((args.rollout, n_envs, 5), dtype=np.float32)
            rollout_start = time.time()
            reward_sum = 0.0
            episode_rewards = []
            running_reward = np.zeros(n_envs, dtype=np.float64)
            for t in range(args.rollout):
                norm = self.rms.normalize(obs_raw)
                actions, logp_heads, values = self.policy.act_heads(norm, mask=batch.mask)
                if self.explorer is not None:
                    actions, logp_heads, forced = self.explorer.apply(
                        self.policy, norm, actions, logp_heads, batch.mask, obs_raw, batch)
                    forced_steps[t] = forced
                buffer.obs[t] = norm
                buffer.raw_obs[t] = obs_raw
                buffer.actions[t] = actions
                buffer.logp_heads[t] = logp_heads
                buffer.values[t] = values
                buffer.masks[t] = batch.mask
                batch = self.pool.step(actions)
                buffer.rewards[t] = batch.reward * self.reward_scale
                buffer.dones[t] = batch.done.astype(np.float32)
                running_reward += batch.reward * self.reward_scale
                for i, done in enumerate(batch.done):
                    if done:
                        episode_rewards.append(float(running_reward[i]))
                        running_reward[i] = 0.0
                obs_raw = batch.obs
                reward_sum += float(batch.reward.mean()) * self.reward_scale
                self.global_steps += n_envs
            rollout_time = time.time() - rollout_start

            norm_last = self.rms.normalize(obs_raw)
            with torch.no_grad():
                last_value = self.policy.critic(
                    torch.as_tensor(norm_last, dtype=torch.float32, device=self.policy.device)
                ).cpu().numpy()
            advantages, returns = buffer.compute_gae(last_value, args.gamma, args.gae_lambda)
            # A forced head takes part in the policy loss at a reduced weight
            # (both signs of the advantage): it is an off-policy counterfactual,
            # and at full weight the symmetric log-space pushes on rare actions
            # inflate the entropy within a few hundred updates. The other heads
            # of that sample keep weight 1 and keep learning on-policy.
            buffer.weights[:] = 1.0
            explore_weight_now = self.explore_weight
            if self.explorer is not None:
                if args.explore_weight_end is not None:
                    explore_weight_now = self.explore_weight + (
                        float(args.explore_weight_end) - self.explore_weight) * progress
                if forced_steps.dtype == bool:
                    buffer.weights[forced_steps] = explore_weight_now
                else:
                    buffer.weights[:] = forced_steps
            update_start = time.time()
            stats = ppo_update(self.policy, self.optimizer, buffer, advantages, returns,
                               self.ppo, self.rng)
            update_time = time.time() - update_start
            if not critic_only:
                self.rms.update(buffer.raw_obs.reshape(-1, OBS_DIM))
            self.update_count += 1

            fitness = float(np.mean(episode_rewards)) if episode_rewards else 0.0
            fps = (args.rollout * n_envs) / max(1e-6, rollout_time + update_time)
            self.stats.push(fps, fitness if episode_rewards else reward_sum / args.rollout)
            self.latest_metrics = {
                **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in stats.items()},
                "lr": lr, "entropyCoef": ent, "criticLr": critic_lr,
                "actorFrozen": bool(critic_only), "rolloutSec": round(rollout_time, 3),
                "updateSec": round(update_time, 3), "fps": round(fps, 1),
                "episodes": len(episode_rewards), "progress": round(progress, 3),
                "meanEpisodeReward": round(fitness, 2),
            }
            if self.explorer is not None:
                self.latest_metrics["exploreRandomFrac"] = round(
                    self.explorer.fraction_random(), 4)
                self.latest_metrics["exploreWeight"] = round(explore_weight_now, 5)
                if eps_now is not None:
                    self.latest_metrics["exploreEps"] = round(eps_now, 5)
                if isinstance(self.explorer, TemperExplorer):
                    self.latest_metrics["exploreFlippedFrac"] = round(
                        self.explorer.fraction_flipped(), 4)
            episode_rows, self._train_log_offset = read_new_lines(
                self.train_episode_log, self._train_log_offset)
            self.latest_metrics["episodeLog"] = summarize_episodes(episode_rows)
            line = {"type": "update", "update": self.update_count, "t": now_iso(),
                    "globalSteps": self.global_steps, **self.latest_metrics}
            with open(self.run_dir / "metrics.jsonl", "a") as handle:
                handle.write(json.dumps(line) + "\n")
            self.write_status()
            if time.time() - last_log > 20:
                last_log = time.time()
                print(json.dumps(line), flush=True)

            due = (self.update_count % args.eval_every_updates == 0
                   if args.eval_every_updates > 0
                   else time.time() - self.last_eval_time >= args.eval_interval)
            if (not args.no_eval and due and time.time() + 30 < deadline):
                self.last_eval_time = time.time()
                print("[train] evaluating...", flush=True)
                result = self.evaluate()
                self.log_eval(result)
                if getattr(args, "keep_eval_checkpoints", False):
                    self.save_checkpoint(f"ckpt-u{self.update_count}.pt")
                self.eval_count += 1
                mean_before = self.best.get("meanMs")
                if result["best"]["finished"] and not args.no_export:
                    self.maybe_export_best(result)
                if self.best.get("meanMs") != mean_before:
                    self.accept_count += 1
                    self.last_accept_update = self.update_count
                    self.last_accept_eval = self.eval_count
                    self.log_event({"type": "accept", "update": self.update_count,
                                    "meanMs": self.best.get("meanMs"),
                                    "cleanMeanMs": self.best.get("cleanMeanMs"),
                                    "previousMeanMs": mean_before,
                                    "finishMs": self.best.get("finishMs"),
                                    "exported": self.best.get("exported")})
                self.write_status({"lastEval": self.eval_history[-1]})
                best_mean = self.best.get("meanMs")
                best_walls = int(self.best.get("wallTicks", 0))
                best_clean = self.best.get("cleanMeanMs")
                # With action noise in the evaluation a DNF is an expected
                # outcome, already priced into the mean; only the clean
                # evaluation treats any DNF as a reason to roll back.
                noisy_eval = float(getattr(args, "eval_noise", 0.0) or 0.0) > 0
                if noisy_eval:
                    # Wall hits are part of a noisy race; only the clean races
                    # have to stay free of them.
                    best_walls = int(self.best.get("cleanWallTicks", 0))
                    wall_ticks = int(result["cleanWallTicks"])
                else:
                    wall_ticks = int(result["wallTicks"])
                reasons = []
                if best_mean is not None:
                    if float(result["meanMs"]) > float(best_mean) + args.rollback_margin:
                        reasons.append("mean")
                    if not noisy_eval and result["nFinished"] < result["episodes"]:
                        reasons.append("dnf")
                    if wall_ticks > best_walls:
                        reasons.append("walls")
                    if (best_clean is not None
                            and float(result["cleanMeanMs"])
                            > float(best_clean) + self.CLEAN_REGRESSION_MS):
                        reasons.append("clean-mean")
                if args.rollback and reasons:
                    self.reject_count += 1
                    self.log_event({"type": "rollback", "update": self.update_count,
                                    "reasons": reasons, "meanMs": result["meanMs"],
                                    "bestMeanMs": best_mean, "cleanMeanMs": result["cleanMeanMs"],
                                    "bestCleanMeanMs": best_clean, "wallTicks": wall_ticks,
                                    "bestWallTicks": best_walls,
                                    "nFinished": result["nFinished"],
                                    "episodes": result["episodes"]})
                    data = torch.load(self.run_dir / "best.pt", map_location="cpu",
                                      weights_only=False)
                    self.policy.load_state_dict(data["model"])
                    self.rms.load_state_dict(data["rms"])
                    # The optimiser state of the rejected segment would keep
                    # pushing the policy the same way after the rollback;
                    # best.pt carries the moments that produced the best policy.
                    if data.get("optimizer"):
                        try:
                            self.optimizer.load_state_dict(data["optimizer"])
                        except Exception as error:  # noqa: BLE001
                            print(f"[train] optimizer state not restored on rollback: {error}",
                                  flush=True)
                    print(f"[train] rolled back to best.pt ({', '.join(reasons)}; "
                          f"best mean {float(best_mean):.1f} ms, "
                          f"this eval {float(result['meanMs']):.1f} ms)", flush=True)

            if self.update_count % args.checkpoint_every == 0:
                self.save_checkpoint("ckpt.pt")

        self.save_checkpoint("ckpt.pt")
        self.write_status({"stoppedAt": now_iso()})
        self.eval_pool.close()
        self.pool.close()
        print(f"[train] finished stage {self.stage} updates={self.update_count} "
              f"best={self.best}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    trainer = Trainer(args)

    def handle_signal(signum, frame):
        print(f"[train] signal {signum}, stopping after current update", flush=True)
        trainer.stop_requested = True

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    trainer.write_status()
    trainer.run()


if __name__ == "__main__":
    main()
