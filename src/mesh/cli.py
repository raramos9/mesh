from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

from mesh import config
from mesh.trial import TrialKey, TrialRecord


def trial(args: argparse.Namespace) -> None:
    from mesh.sim import Sim

    run = config.load(args.config)
    if args.variant not in run.variants:
        raise SystemExit(f"unknown variant {args.variant!r}, expected one of {sorted(run.variants)}")
    sim = Sim(run, args.variant)
    for seed in args.seed:
        key = TrialKey(run_id=args.run_id, variant=args.variant, seed=seed)
        stem = args.out / args.run_id / args.variant / str(seed)
        video = None if args.no_video else stem.with_suffix(".mp4")
        started = time.perf_counter()
        try:
            episode = sim.run(seed, video)
        except Exception:
            record = TrialRecord.from_error(
                key, sim.provenance, time.perf_counter() - started, traceback.format_exc(limit=5)
            )
        else:
            record = TrialRecord.from_episode(
                key, episode, sim.provenance, time.perf_counter() - started, str(video) if video else None
            )
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".json").write_text(record.to_json())
        print(
            f"{key.id} {record.outcome} stage={record.max_stage} steps={record.steps} "
            f"sha={(record.action_sha256 or '')[:12]} {record.duration_s:.1f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="mesh")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("trial", help="run seeded trials locally and write one record per trial")
    p.add_argument("config", type=Path)
    p.add_argument("--variant", required=True)
    p.add_argument("--seed", type=int, nargs="+", required=True)
    p.add_argument("--run-id", default="local")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--no-video", action="store_true")
    p.set_defaults(func=trial)

    args = parser.parse_args()
    args.func(args)
