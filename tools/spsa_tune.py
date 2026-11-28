#!/usr/bin/env python3
"""SPSA tuning loop for the runtime search parameters.

The engine exposes six tuning-only UCI spin options (see `SearchTuning` in
`src/engine.hpp`).  This driver runs the standard two-sided SPSA schedule:

* each parameter is normalized to [0, 1] over its suggested range;
* each iteration plays one 100-game match (50 mirrored pairs) at 10k nodes per
  move between theta+ and theta-, both with the NNUE model loaded;
* the score from theta+'s point of view estimates the local gradient;
* theta is updated with a step that decays over the run.

State is written after every iteration so the loop can be resumed.  All games
are local; no network or online bot is used.

Example::

    .venv\\Scripts\\python.exe tools/spsa_tune.py --iterations 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ENGINE = os.path.join(ROOT, "build-spsa", "chessbot.exe")
DEFAULT_MODEL = os.path.join(ROOT, "models", "model-192-stride5.nnue")
DEFAULT_STATE = os.path.join(ROOT, "temp", "spsa", "state.json")
DEFAULT_LOG = os.path.join(ROOT, "temp", "spsa", "iter.log")
HARNESS = os.path.join(ROOT, "tools", "nnue_sprt.py")


class Spec:
    def __init__(self, name: str, lo: int, hi: int, default: int) -> None:
        self.name = name
        self.lo = lo
        self.hi = hi
        self.default = default

    @property
    def span(self) -> int:
        return self.hi - self.lo

    def to_int(self, t: float) -> int:
        return int(round(self.lo + max(0.0, min(1.0, t)) * self.span))

    def to_norm(self, value: int) -> float:
        return (value - self.lo) / self.span

    def as_dict(self) -> dict[str, int]:
        return {"lo": self.lo, "hi": self.hi, "default": self.default}


# Ranges from docs/tasks/TASK_SPSA_TUNING.md.
SPECS: list[Spec] = [
    Spec("TuneRFP", 50, 140, 85),
    Spec("TuneFutility", 50, 140, 90),
    Spec("TuneLMP", 2, 10, 5),
    Spec("TuneLMRBase", 40, 120, 75),
    Spec("TuneLMRDiv", 150, 350, 225),
    Spec("TuneNullBase", 1, 4, 2),
]
DEFAULT_THETA = [spec.to_norm(spec.default) for spec in SPECS]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def schedules(iteration: int, total: int, a_start: float, a_end: float,
              c_start: float, c_end: float) -> tuple[float, float]:
    """Geometric decay from start to end over `total` iterations."""
    if total <= 1:
        return a_start, c_start
    p = min(1.0, max(0.0, iteration / (total - 1)))
    a = a_start * (a_end / a_start) ** p
    c = c_start * (c_end / c_start) ** p
    return a, c


def theta_to_params(theta: list[float]) -> dict[str, int]:
    return {spec.name: spec.to_int(t) for spec, t in zip(SPECS, theta)}


def perturb(theta: list[float], delta: list[int], c: float
            ) -> tuple[list[float], list[float]]:
    plus = [clip01(t + c * d) for t, d in zip(theta, delta)]
    minus = [clip01(t - c * d) for t, d in zip(theta, delta)]
    return plus, minus


def distinct_params(plus: list[float], minus: list[float], delta: list[int]
                    ) -> tuple[dict[str, int], dict[str, int]]:
    """Round to integers, guaranteeing theta+ and theta- differ.

    Late in the run the perturbation can be smaller than one integer step for
    narrow parameters (LMP, NullBase).  Widen in the perturbation direction so
    the match still measures a real difference.
    """
    p = theta_to_params(plus)
    m = theta_to_params(minus)
    for spec, d in zip(SPECS, delta):
        name = spec.name
        if p[name] != m[name]:
            continue
        if d > 0:
            if p[name] < spec.hi:
                p[name] += 1
            elif m[name] > spec.lo:
                m[name] -= 1
            else:
                raise RuntimeError(f"{name}: cannot perturb at boundary")
        else:
            if m[name] > spec.lo:
                m[name] -= 1
            elif p[name] < spec.hi:
                p[name] += 1
            else:
                raise RuntimeError(f"{name}: cannot perturb at boundary")
        # A single integer step must stay within the advertised range.
        if not (spec.lo <= p[name] <= spec.hi and
                spec.lo <= m[name] <= spec.hi):
            raise RuntimeError(f"{name}: perturbation escaped range")
    return p, m


def option_args(prefix: str, params: dict[str, int], model: str) -> list[str]:
    args = [
        f"--option-{prefix}", f"EvalFile={model}",
        f"--option-{prefix}", "UseNNUE=true",
    ]
    for spec in SPECS:
        args += [f"--option-{prefix}", f"{spec.name}={params[spec.name]}"]
    return args


def run_match(engine: str, model: str, pairs: int, nodes: int,
              plus: dict[str, int], minus: dict[str, int], json_path: str,
              stdout_path: str) -> dict[str, Any]:
    cmd = [
        sys.executable, HARNESS,
        "--model", model,
        "--nnue", engine,
        "--baseline", engine,
        "--pairs", str(pairs),
        "--nodes", str(nodes),
    ]
    cmd += option_args("a", plus, model)
    cmd += option_args("b", minus, model)
    cmd += ["--json", json_path]
    with open(stdout_path, "w", encoding="utf-8") as out:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                              text=True)
    if not os.path.isfile(json_path):
        raise RuntimeError(
            f"harness produced no JSON (exit {proc.returncode}); "
            f"see {stdout_path}")
    with open(json_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_state(path: str) -> Optional[dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def append_log(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=10000)
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--state", default=DEFAULT_STATE)
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--a-start", type=float, default=0.06)
    ap.add_argument("--a-end", type=float, default=0.006)
    ap.add_argument("--c-start", type=float, default=0.10)
    ap.add_argument("--c-end", type=float, default=0.02)
    ap.add_argument("--fresh", action="store_true",
                    help="discard existing state and start over")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the first iteration without playing")
    ap.add_argument("--max-hours", type=float, default=7.0,
                    help="stop before starting an iteration past this runtime")
    ap.add_argument("--early-stop-window", type=int, default=10)
    ap.add_argument("--early-stop-threshold", type=float, default=0.48)
    ap.add_argument("--drift-threshold", type=float, default=0.15,
                    help="max normalized distance from defaults for early stop")
    ap.add_argument("--min-iterations-before-early-stop", type=int, default=20)
    args = ap.parse_args(argv)

    if args.iterations < 1 or args.pairs < 1 or args.nodes < 1:
        ap.error("--iterations, --pairs and --nodes must be >= 1")
    engine = os.path.abspath(args.engine)
    model = os.path.abspath(args.model)
    if not os.path.isfile(engine):
        print(f"error: engine not found: {engine}", file=sys.stderr)
        return 2
    if not os.path.isfile(model):
        print(f"error: model not found: {model}", file=sys.stderr)
        return 2
    engine_sha = sha256_file(engine)
    model_sha = sha256_file(model)
    if model_sha != "01813A43ACA34FFCFF3B8994147BF6CB73F5204643023B9C6B3E073F879491D4":
        print(f"error: unexpected model SHA256 {model_sha}", file=sys.stderr)
        return 2

    state: Optional[dict[str, Any]] = None if args.fresh else load_state(args.state)
    if state is not None:
        if state.get("version") != 1:
            print("error: incompatible state version; use --fresh", file=sys.stderr)
            return 2
        if state.get("engine_sha256") != engine_sha:
            print("error: engine binary changed since the saved state; "
                  "use --fresh", file=sys.stderr)
            return 2
        theta = list(state["theta"])
        start_iter = int(state["iteration"])
        history = list(state.get("history", []))
        best_theta = state.get("best_theta")
        best_ma = float(state.get("best_ma", -1.0))
        best_iteration = state.get("best_iteration")
        started = state.get("started_at", utcnow())
        print(f"resuming at iteration {start_iter} from {args.state}")
    else:
        theta = list(DEFAULT_THETA)
        start_iter = 0
        history = []
        best_theta = None
        best_ma = -1.0
        best_iteration = None
        started = utcnow()

    run_start = time.monotonic()
    aborted_early = False
    stop_reason = ""

    if args.dry_run:
        a, c = schedules(start_iter, args.iterations, args.a_start, args.a_end,
                          args.c_start, args.c_end)
        rng = random.Random(args.seed * 100003 + start_iter)
        delta = [1 if rng.random() < 0.5 else -1 for _ in SPECS]
        plus, minus = perturb(theta, delta, c)
        p, m = distinct_params(plus, minus, delta)
        print(f"iteration {start_iter}: a={a:.6f} c={c:.6f} delta={delta}")
        print("theta+:", p)
        print("theta-:", m)
        print(" ".join(option_args("a", p, model)))
        return 0

    os.makedirs(os.path.dirname(args.state) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)

    for k in range(start_iter, args.iterations):
        if (time.monotonic() - run_start) / 3600.0 > args.max_hours:
            stop_reason = f"time budget ({args.max_hours:g} h) reached"
            break

        a, c = schedules(k, args.iterations, args.a_start, args.a_end,
                         args.c_start, args.c_end)
        # Per-iteration RNG: makes resume deterministic without serializing
        # Python's RNG state.
        rng = random.Random(args.seed * 100003 + k)
        delta = [1 if rng.random() < 0.5 else -1 for _ in SPECS]
        plus, minus = perturb(theta, delta, c)
        p, m = distinct_params(plus, minus, delta)

        json_path = os.path.join(os.path.dirname(args.state), f"iter_{k}.json")
        stdout_path = os.path.join(os.path.dirname(args.state),
                                   f"iter_{k}.stdout.log")
        print(f"\n=== SPSA iteration {k}/{args.iterations - 1} "
              f"a={a:.6f} c={c:.6f}")
        print(f"  theta+ {p}")
        print(f"  theta- {m}")
        t0 = time.monotonic()
        try:
            summary = run_match(engine, model, args.pairs, args.nodes,
                                p, m, json_path, stdout_path)
        except Exception as exc:  # noqa: BLE001 - abort loudly on harness error
            print(f"error: match failed: {exc}", file=sys.stderr)
            return 2
        elapsed = time.monotonic() - t0

        errors = int(summary.get("engine_errors", 0))
        if summary.get("fatal") is not None or errors:
            print(f"error: {errors} engine error(s), fatal={summary.get('fatal')}",
                  file=sys.stderr)
            append_log(args.log, f"{utcnow()} iter {k} ABORT errors={errors} "
                                 f"fatal={summary.get('fatal')}")
            return 2
        games = int(summary.get("games", 0))
        if games != 2 * args.pairs:
            print(f"error: expected {2 * args.pairs} games, got {games}",
                  file=sys.stderr)
            return 2

        score = float(summary["score"])
        wins, draws, losses = int(summary["wins"]), int(summary["draws"]), \
            int(summary["losses"])
        elo = summary.get("elo")

        # Maximization form of SPSA: g_i = (score - 0.5) / (2c) * delta_i.
        theta_before = list(theta)
        gradient = [(score - 0.5) / (2.0 * max(c, 1e-9)) * d
                    for d in delta]
        theta = [clip01(t + a * g) for t, g in zip(theta, gradient)]
        params = theta_to_params(theta)

        history.append({
            "iteration": k,
            "a": a,
            "c": c,
            "delta": delta,
            "theta_before": theta_before,
            "theta_plus": p,
            "theta_minus": m,
            "score": score,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "elo": elo,
            "engine_errors": errors,
            "games": games,
            "elapsed_s": round(elapsed, 2),
            "theta_after": list(theta),
            "params_after": params,
        })

        window = min(5, len(history))
        ma5 = mean([h["score"] for h in history[-window:]])
        # Require a few iterations before trusting a "best" candidate; a
        # single 100-game match has a standard error around 0.05.
        if len(history) >= 5 and ma5 > best_ma:
            best_ma = ma5
            best_theta = list(theta)
            best_iteration = k

        ma_early = mean([h["score"] for h in history[-args.early_stop_window:]])
        drift = max(abs(t - d) for t, d in zip(theta, DEFAULT_THETA))
        strong = score < 0.35 or score > 0.65

        line = (
            f"{utcnow()} iter {k:02d} a={a:.6f} c={c:.6f} "
            f"score={score:.3f} (+{wins} ={draws} -{losses}) "
            f"elo={elo if elo is not None else 'NA'} "
            f"elapsed={elapsed:.1f}s ma5={ma5:.3f} best_ma={best_ma:.3f} "
            f"params={json.dumps(params, sort_keys=True)}"
            + (f" STRONG_SIGNAL" if strong else "")
        )
        append_log(args.log, line)
        print("  " + line)

        state = {
            "version": 1,
            "engine": engine,
            "engine_sha256": engine_sha,
            "model": model,
            "model_sha256": model_sha,
            "seed": args.seed,
            "planned_iterations": args.iterations,
            "pairs": args.pairs,
            "nodes": args.nodes,
            "specs": {spec.name: spec.as_dict() for spec in SPECS},
            "default_theta": DEFAULT_THETA,
            "theta": theta,
            "params": params,
            "iteration": k + 1,
            "best_theta": best_theta,
            "best_params": (theta_to_params(best_theta)
                            if best_theta is not None else None),
            "best_ma": best_ma,
            "best_iteration": best_iteration,
            "history": history,
            "started_at": started,
            "updated_at": utcnow(),
            "total_games": sum(h["games"] for h in history),
        }
        save_json(args.state, state)

        if (k + 1 >= args.min_iterations_before_early_stop and
                ma_early < args.early_stop_threshold and
                drift > args.drift_threshold):
            stop_reason = (
                f"early stop: MA{args.early_stop_window}={ma_early:.3f} "
                f"< {args.early_stop_threshold} and drift={drift:.3f} "
                f"> {args.drift_threshold}")
            break

    if state is None:
        state = {
            "version": 1, "theta": theta, "iteration": start_iter,
            "history": history, "best_theta": best_theta,
            "best_ma": best_ma, "best_iteration": best_iteration,
            "default_theta": DEFAULT_THETA,
            "specs": {spec.name: spec.as_dict() for spec in SPECS},
            "started_at": started,
        }
    if best_theta is None and state.get("theta") is not None:
        # Short runs (or an aborted resume) still need a candidate.
        best_theta = list(state["theta"])
        best_iteration = int(state.get("iteration", 0)) - 1
        state["best_ma"] = best_ma
    state["stop_reason"] = stop_reason or "completed planned iterations"
    state["updated_at"] = utcnow()
    state["total_games"] = sum(h["games"] for h in state.get("history", []))
    save_json(args.state, state)
    if best_theta is not None:
        save_json(os.path.join(os.path.dirname(args.state), "best.json"), {
            "theta": best_theta,
            "params": theta_to_params(best_theta),
            "best_ma5": best_ma,
            "best_iteration": best_iteration,
            "source_state": args.state,
            "engine_sha256": engine_sha,
            "model_sha256": model_sha,
        })
    print(f"\nfinished: {state.get('stop_reason')}")
    if best_theta is not None:
        print(f"best (MA5 {best_ma:.3f}, iter {best_iteration}): "
              f"{theta_to_params(best_theta)}")
    print(f"state: {args.state}")
    print(f"log:   {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
