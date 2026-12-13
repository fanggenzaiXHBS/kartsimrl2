"""(1+1) evolution strategy on the 8-variant criterion with KL-matched directions.

The hill-climb of relay8-10 never improved the record: every PPO segment, and
every random perturbation of the same size, lands 70-220 ms worse on the
8-variant mean than the current best (relay6b, 97,152 ms). The best policy is
a lucky draw inside a chaotic neighbourhood, so the expected value of any step
is positive. This script does the only thing that still works on such a
landscape: it draws many cheap candidates and keeps the rare one that is better.

Each candidate is a random Gaussian direction over the actor's parameters,
scaled so that the mean KL(pi || pi+delta) on the greedy policy's own states
equals a target drawn log-uniformly from [--kl-min, --kl-max]. It is screened on
the 4 distinct races behind the trainer's 8 perturbed starts (2 per worker
process, weighted 3:3:1:1): all finish, no wall, the mean beats the best mean
so far and the benchmark race is not slower. With --confirm-set-b a candidate
that passes the screen is then judged by tools/eval-variants.sh on the real 8
variants and on a second set of perturbed starts (16-variant mean better, no
more walls than the starting policy).

usage:
  PYTHONPATH=python .venv/bin/python tools/es-search.py \
      runs/relay6b-climb-20261211/best.pt --run-dir runs/es1 --hours 1
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))

from kartrl.pool import WorkerPool  # noqa: E402
from kartrl.train import Trainer, parse_args  # noqa: E402

# Screen: the trainer's 8 variants contain only 4 distinct races. The forced
# steer 1 at decisions 3/4 is what the policy picks anyway, so (0, 1) repeats
# (0, 0) and (1, 1) repeats (1, 0); the distinct races are (0, 0) and (1, 0)
# three times each, (0, 2) and (1, 2) once. Evaluating the 4 once and weighting
# them 3:3:1:1 costs half as much as the 8. A candidate that passes the screen
# is then judged on the real 8 variants by tools/eval-variants.sh.
VARIANT_SPLIT = (
    ((0, 0), (1, 0)),
    ((0, 2), (1, 2)),
)
VARIANT_WEIGHTS = {(0, 0): 3, (1, 0): 3, (0, 2): 1, (1, 2): 1}


def export_policy_json(trainer, path: Path) -> None:
    """Actor + observation normaliser in the format tools/policy-js.mjs loads."""
    payload = {
        "actor": {name: tensor.detach().cpu().tolist()
                  for name, tensor in trainer.policy.actor.state_dict().items()},
        "rms": {name: (tensor.tolist() if hasattr(tensor, "tolist") else tensor)
                for name, tensor in trainer.rms.state_dict().items()},
    }
    path.write_text(json.dumps(payload))


def eval_set(policy_json: Path, steps: str) -> dict:
    """The trainer's 8 variants with the forced steering at the given decisions.

    tools/eval-variants.sh drives the JavaScript environment with the exported
    policy; it reproduces the Python evaluation bit for bit.
    """
    out = subprocess.run([str(RL_ROOT / "tools" / "eval-variants.sh"), str(policy_json), steps],
                         cwd=RL_ROOT, capture_output=True, text=True, check=True)
    row = json.loads(out.stdout.strip().splitlines()[-1])
    return {"finished": row["finished"], "meanMs": row["meanMs"], "walls": row["walls"],
            "times": row["times"]}


def worker(rank: int, argv: list[str], init: str, per: int, seed: int, conn) -> None:
    trainer = Trainer(parse_args(argv))
    run_dir = Path(argv[argv.index("--run-dir") + 1])
    trainer.eval_episode_log = run_dir / "episodes-eval.jsonl"
    # One environment per variant of this rank. trainer.evaluate() switches to
    # the second perturbation set for environments past the variant list, so a
    # larger pool would silently evaluate set B races as if they were set A.
    pool = WorkerPool(workers=1, envs_per_worker=len(VARIANT_SPLIT[rank]), seed=seed + 900000,
                      gauge_bonus=False, log_name=f"es{rank}",
                      episode_log=str(trainer.eval_episode_log), episode_kind="eval")
    trainer.eval_pool = pool
    trainer.EVAL_VARIANTS = VARIANT_SPLIT[rank]
    trainer.lean_eval = True
    try:
        while True:
            message = conn.recv()
            if message is None:
                break
            trainer.policy.actor.load_state_dict(message)
            trainer.policy.eval()
            result = trainer.evaluate()
            record = result["benchmarkRecord"]
            conn.send({
                "variants": [{"slot": v["slot"], "steer": v["steer"], "finished": v["finished"],
                              "finishMs": v["finishMs"], "wallTicks": v["wallTicks"]}
                             for v in result["variants"]],
                "benchmark": {"finishMs": record["finishMs"], "wallTicks": record["wallTicks"],
                              "slot": record["slot"], "steer": record["steer"],
                              "spawn": record["spawn"], "actions": record["actions"]},
            })
    finally:
        pool.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("--run-dir", default=str(RL_ROOT / "runs" / "es-search"))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--kl-min", type=float, default=0.0005)
    ap.add_argument("--kl-max", type=float, default=0.008)
    ap.add_argument("--per", type=int, default=2, help="environments per physics worker")
    ap.add_argument("--states", type=int, default=4096)
    ap.add_argument("--scope", default="all", choices=("all", "dir", "heads", "last", "trunk"),
                    help="which actor parameters get the random direction")
    ap.add_argument("--mean-target", type=float, default=None,
                    help="only accept a candidate whose 8-variant mean is below this (ms); "
                         "default: the starting policy's own mean")
    ap.add_argument("--benchmark-target", type=int, default=None,
                    help="only accept a candidate whose benchmark race is at least this fast "
                         "(ms); default: the starting policy's own time")
    ap.add_argument("--confirm-set-b", action="store_true",
                    help="a candidate that passes on set A must also pass on set B "
                         "(16-variant mean better, no more walls than the start policy)")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    base_argv = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
                 "--actor-hidden", "512", "--no-export", "--init", args.init]

    trainer = Trainer(parse_args(base_argv + ["--seed", str(args.seed), "--run-dir", str(run_dir)]))
    actor = trainer.policy.actor
    params = [p for p in actor.parameters()]
    names = [n for n, _ in actor.named_parameters()]
    scope_prefix = {"all": ("trunk.", "heads."), "dir": ("heads.0.",), "heads": ("heads.",),
                    "last": ("trunk.6.",), "trunk": ("trunk.",)}[args.scope]
    noisy = {i for i, name in enumerate(names) if name.startswith(scope_prefix)}
    print(f"[es] scope {args.scope}: {len(noisy)} of {len(params)} tensors", flush=True)

    # Greedy states of the starting policy, for the KL that sets the step size.
    pool = WorkerPool(workers=1, envs_per_worker=1, seed=args.seed + 500000, gauge_bonus=False,
                      log_name="es-states")
    batch = pool.reset_all(mode=1, seed=args.seed + 500000)
    states = []
    for _ in range(args.states):
        obs = trainer.rms.normalize(batch.obs)
        states.append(obs[0].copy())
        actions, _, _, _ = trainer.policy.act(obs, deterministic=True, mask=batch.mask)
        batch = pool.step(actions)
        if batch.done[0]:
            break
    pool.close()
    obs_t = torch.as_tensor(np.stack(states), dtype=torch.float32)
    sub_idx = torch.arange(0, obs_t.shape[0], max(1, obs_t.shape[0] // 512))
    print(f"[es] {len(states)} greedy states", flush=True)

    def probs(idx: torch.Tensor) -> list[torch.Tensor]:
        with torch.no_grad():
            return [torch.softmax(logit, dim=-1) for logit in actor(obs_t[idx])]

    def kl(p1, p2) -> float:
        return float(sum((a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())).sum(-1).mean()
                         for a, b in zip(p1, p2)))

    base_sub = probs(sub_idx)

    def scale_for(direction, target: float) -> float:
        backup = [p.detach().clone() for p in params]

        def measure(scale: float) -> float:
            with torch.no_grad():
                for p, d, b in zip(params, direction, backup):
                    p.copy_(b).add_(d, alpha=scale)
            value = kl(base_sub, probs(sub_idx))
            with torch.no_grad():
                for p, b in zip(params, backup):
                    p.copy_(b)
            return value

        probe = 1e-3
        k = max(measure(probe), 1e-12) / (probe * probe)
        scale = float(np.sqrt(target / k))
        for _ in range(3):
            got = measure(scale)
            if got <= 1e-9:
                break
            scale *= float(np.sqrt(target / got))
        return scale

    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    for rank in range(2):
        parent, child = ctx.Pipe()
        w_argv = base_argv + ["--seed", str(args.seed + rank + 1),
                              "--run-dir", str(run_dir / f"w{rank}")]
        proc = ctx.Process(target=worker, args=(rank, w_argv, args.init, args.per,
                                                args.seed + rank, child), daemon=True)
        proc.start()
        conns.append(parent)
        procs.append(proc)

    def evaluate_candidate() -> dict:
        state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
        for conn in conns:
            conn.send(state)
        results = [conn.recv() for conn in conns]
        variants = [v for r in results for v in r["variants"]]
        finished = all(v["finished"] for v in variants)
        walls = int(sum(v["wallTicks"] for v in variants))
        times = [int(v["finishMs"]) for v in variants if v["finished"]]
        weights = [VARIANT_WEIGHTS[(v["slot"], v["steer"])] for v in variants]
        mean = float(np.dot(times, weights) / sum(weights)) if finished else float("nan")
        benchmark = next(r["benchmark"] for r in results
                         if r["benchmark"]["slot"] == 0 and r["benchmark"]["steer"] == 0)
        return {"finished": finished, "walls": walls, "meanMs": mean, "times": times,
                "benchmark": benchmark}

    log = open(run_dir / "es.jsonl", "a")
    best_mean = None
    best_benchmark = None
    # Seed the best with the starting policy itself.
    start = evaluate_candidate()
    best_mean = start["meanMs"]
    best_benchmark = start["benchmark"]["finishMs"]
    log.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "start", **start}) + "\n")
    log.flush()
    print(f"[es] start mean {best_mean:.1f} ms, benchmark {best_benchmark} ms, "
          f"walls {start['walls']}", flush=True)
    base_set_b = None
    if args.confirm_set_b:
        # The numbers every run reports are the real 8 variants, so the starting
        # best comes from them and not from the 4-race screen.
        start_json = run_dir / "start.json"
        export_policy_json(trainer, start_json)
        canon = eval_set(start_json, "3,4")
        base_set_b = eval_set(start_json, "5,6")
        best_mean = canon["meanMs"]
        best_benchmark = canon["times"][0]
        if args.mean_target is not None:
            best_mean = min(best_mean, float(args.mean_target))
        if args.benchmark_target is not None:
            best_benchmark = min(best_benchmark, int(args.benchmark_target))
        log.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "startCanonical",
                              **canon}) + "\n")
        log.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "startSetB",
                              **base_set_b}) + "\n")
        log.flush()
        print(f"[es] start, 8 variants: mean {canon['meanMs']:.1f} ms (target {best_mean:.1f}), "
              f"benchmark {canon['times'][0]} ms (target {best_benchmark} ms), "
              f"walls {canon['walls']}; "
              f"set B mean {base_set_b['meanMs']:.1f} ms, walls {base_set_b['walls']}", flush=True)

    rng = np.random.default_rng(args.seed)
    deadline = time.time() + args.hours * 3600.0
    count = 0
    accepts = 0
    try:
        while time.time() < deadline:
            count += 1
            target = float(np.exp(rng.uniform(np.log(args.kl_min), np.log(args.kl_max))))
            gen = torch.Generator().manual_seed(args.seed * 100003 + count)
            direction = [torch.randn(p.shape, generator=gen) if i in noisy
                         else torch.zeros_like(p) for i, p in enumerate(params)]
            scale = scale_for(direction, target)
            backup = [p.detach().clone() for p in params]
            with torch.no_grad():
                for p, d, b in zip(params, direction, backup):
                    p.copy_(b).add_(d, alpha=scale)
            t0 = time.time()
            result = evaluate_candidate()
            eval_sec = time.time() - t0
            accepted = bool(result["finished"] and result["walls"] == 0
                            and result["meanMs"] < best_mean
                            and result["benchmark"]["finishMs"] is not None
                            and result["benchmark"]["finishMs"] <= best_benchmark)
            row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "candidate", "n": count,
                   "seed": args.seed * 100003 + count, "klTarget": target, "scale": scale,
                   "accepted": accepted, "bestMeanMs": best_mean, "evalSec": round(eval_sec, 2),
                   **result}
            if accepted and args.confirm_set_b:
                # Judge on the real 8 variants (set A) and then on set B.
                cand_json = run_dir / f"cand{count}.json"
                export_policy_json(trainer, cand_json)
                canon = eval_set(cand_json, "3,4")
                row["canonical"] = canon
                accepted = bool(canon["finished"] == 8 and canon["walls"] == 0
                                and canon["meanMs"] < best_mean
                                and canon["times"][0] <= best_benchmark)
                if accepted:
                    set_b = eval_set(cand_json, "5,6")
                    base16 = (best_mean + base_set_b["meanMs"]) / 2.0
                    cand16 = (canon["meanMs"] + set_b["meanMs"]) / 2.0
                    row["setB"] = set_b
                    row["mean16Ms"] = cand16
                    accepted = bool(set_b["finished"] == 8
                                    and set_b["walls"] <= base_set_b["walls"] and cand16 < base16)
                    print(f"[es] n={count} 8-variant mean {canon['meanMs']:.1f}, set B mean "
                          f"{set_b['meanMs']:.1f} ms, walls {set_b['walls']}, 16-variant mean "
                          f"{cand16:.1f} vs {base16:.1f} -> accepted={accepted}", flush=True)
                else:
                    print(f"[es] n={count} passed the screen but not the 8 variants: mean "
                          f"{canon['meanMs']:.1f}, walls {canon['walls']}, benchmark "
                          f"{canon['times'][0]}", flush=True)
                row["accepted"] = accepted
                if not accepted:
                    cand_json.unlink(missing_ok=True)
            final_mean = row.get("canonical", {}).get("meanMs", result["meanMs"])
            final_benchmark = row.get("canonical", {}).get(
                "times", [result["benchmark"]["finishMs"]])[0]
            if accepted:
                accepts += 1
                best_mean = final_mean
                torch.save({"model": trainer.policy.state_dict(),
                            "optimizer": trainer.optimizer.state_dict(),
                            "rms": trainer.rms.state_dict(),
                            "meta": {"stage": 3, "source": "es-search", "seed": row["seed"],
                                     "klTarget": target, "scale": scale,
                                     "meanMs": best_mean,
                                     "benchmarkMs": final_benchmark,
                                     "savedAt": row["t"]}},
                           run_dir / "best.pt")
                if best_benchmark is None or final_benchmark < best_benchmark:
                    best_benchmark = final_benchmark
                    b = result["benchmark"]
                    (run_dir / "benchmark.actions.json").write_text(json.dumps({
                        "version": 1, "stage": 3, "track": "village_R01", "decisionMs": 16,
                        "spawn": b["spawn"], "actions": b["actions"],
                        "finishTimeMs": int(b["finishMs"]), "wallTicks": b["wallTicks"],
                        "startSlot": int(b["slot"]), "slot": b["slot"], "steer": b["steer"],
                        "evalMeanMs": best_mean, "exportedAt": row["t"]}))
            # A candidate that beats the best on one of the two numbers is kept even
            # when it is not accepted, so the choice can be revisited later.
            if (not accepted and result["finished"] and result["walls"] == 0
                    and (result["meanMs"] < best_mean
                         or (result["benchmark"]["finishMs"] is not None
                             and result["benchmark"]["finishMs"] < best_benchmark))):
                torch.save({"model": trainer.policy.state_dict(),
                            "optimizer": trainer.optimizer.state_dict(),
                            "rms": trainer.rms.state_dict(),
                            "meta": {"stage": 3, "source": "es-search", "n": count,
                                     "seed": row["seed"], "scope": args.scope,
                                     "klTarget": target, "scale": scale,
                                     "meanMs": result["meanMs"],
                                     "benchmarkMs": result["benchmark"]["finishMs"],
                                     "savedAt": row["t"]}},
                           run_dir / f"cand{count}.pt")
                row["saved"] = f"cand{count}.pt"
            with torch.no_grad():
                for p, b in zip(params, backup):
                    p.copy_(b)
            logged = dict(row)
            if not accepted:
                logged["benchmark"] = {k: v for k, v in result["benchmark"].items()
                                       if k != "actions"}
            log.write(json.dumps(logged) + "\n")
            log.flush()
            if accepted or count % 25 == 0:
                print(f"[es] n={count} kl={target:.4f} mean={result['meanMs']:.1f} "
                      f"walls={result['walls']} accepted={accepted} best={best_mean:.1f} "
                      f"({eval_sec:.1f}s/eval, {accepts} accepts)", flush=True)
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except Exception:  # noqa: BLE001
                pass
        for proc in procs:
            proc.join(timeout=20)
        log.close()
        print(f"[es] finished: {count} candidates, {accepts} accepted, best mean {best_mean:.1f} ms",
              flush=True)


if __name__ == "__main__":
    main()
