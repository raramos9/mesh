from __future__ import annotations

import argparse
import dataclasses
import logging
import multiprocessing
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


def compare(args: argparse.Namespace) -> None:
    from mesh import aws, queue

    run = config.load(args.config)
    if args.trials:
        run = dataclasses.replace(run, seed_count=args.trials)
    conn = queue.connect(aws.resolve_database_url())
    queue.init(conn, aws.worker_password())
    total = queue.expand(conn, args.run_id, run)
    print(f"{args.run_id}: {total} trials queued")
    if args.machines:
        launch(args)


def launch(args: argparse.Namespace) -> None:
    from mesh import aws

    ids = aws.launch(args.run_id, args.machines, args.procs)
    print(f"launched {len(ids)} {aws.INSTANCE_TYPE} Spot machines: {' '.join(ids)}")


def run_worker(db_url: str, args: argparse.Namespace) -> None:
    from mesh.worker import work

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(message)s")
    work(
        db_url, args.run_id, lease_s=args.lease_s, out=args.out, bucket=args.bucket, video=not args.no_video
    )


def worker(args: argparse.Namespace) -> None:
    from mesh import aws

    db_url = aws.resolve_database_url()
    if args.procs == 1:
        run_worker(db_url, args)
        return
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=run_worker, args=(db_url, args)) for _ in range(args.procs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


def verify(args: argparse.Namespace) -> None:
    from mesh import aws, queue

    report = queue.verify(queue.connect(aws.resolve_database_url()), args.run_id)
    for line in report.lines():
        print(line)
    if not report.ok:
        raise SystemExit(1)


def report(args: argparse.Namespace) -> None:
    from mesh import aws, queue
    from mesh import report as reporting

    try:
        result = reporting.build(queue.connect(aws.resolve_database_url()), args.run_id)
    except reporting.Refused as refusal:
        raise SystemExit(f"report refused: {refusal}")
    for line in result.lines():
        print(line)
    path = args.out / args.run_id / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.to_json())
    print(f"wrote {path}")


def status(args: argparse.Namespace) -> None:
    from mesh import aws, queue

    conn = queue.connect(aws.resolve_database_url())
    for state, outcome, count in queue.status(conn, args.run_id):
        print(f"{state:<9} {outcome or '':<13} {count}")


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

    p = sub.add_parser("compare", help="queue a run's trials and launch workers")
    p.add_argument("config", type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--trials", type=int, help="seeds per variant, overriding the config")
    p.add_argument("--machines", type=int, default=0)
    p.add_argument("--procs", type=int, default=1, help="worker processes per machine")
    p.set_defaults(func=compare)

    p = sub.add_parser("launch", help="start more Spot machines for a queued run")
    p.add_argument("--run-id", required=True)
    p.add_argument("--machines", type=int, required=True)
    p.add_argument("--procs", type=int, default=1)
    p.set_defaults(func=launch)

    p = sub.add_parser("worker", help="claim and run trials until the run is finished")
    p.add_argument("--run-id", required=True)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--bucket")
    p.add_argument("--lease-s", type=int, default=60, help="seconds a claim lasts without a heartbeat")
    p.add_argument("--no-video", action="store_true")
    p.set_defaults(func=worker)

    p = sub.add_parser("verify", help="check that every trial of a run ended with exactly one kept result")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=verify)

    p = sub.add_parser("report", help="compare the two variants of a verified run")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.set_defaults(func=report)

    p = sub.add_parser("status", help="count a run's trials by state and outcome")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=status)

    args = parser.parse_args()
    args.func(args)
