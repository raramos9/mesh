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
    limit = args.max_cost if args.max_cost is not None else config.max_cost_usd(args.config)
    if limit is not None:
        queue.set_budget(conn, args.run_id, limit)
    if args.machines:
        start_workers(conn, args.run_id, run, args.machines, args.procs)


def start_workers(conn, run_id: str, run: config.RunConfig, machines: int, procs: int) -> None:
    from mesh import aws, queue

    limit = queue.load_budget(conn, run_id)
    if limit is None:
        raise SystemExit(f"{run_id} has no budget: set max_cost_usd in its config or pass --max-cost")
    platform = aws.platform(run)
    aws.check_procs(platform, procs)
    ids, minutes = start_within_budget(conn, run_id, limit, platform, machines, aws.worker_command(run_id, procs))
    print(f"launched {len(ids)} {platform.instance_type} Spot machines for at most {minutes} min: {' '.join(ids)}")


def start_within_budget(conn, tag: str, budget_usd: float, platform, machines: int, command: str) -> tuple[list[str], int]:
    from mesh import aws, budget

    try:
        reservation = budget.reserve(conn, tag, budget_usd, platform.hourly_usd, machines, aws.MAX_MINUTES)
    except budget.OverBudget as refusal:
        raise SystemExit(f"launch refused: {refusal}")
    try:
        ids = aws.start(tag, platform, machines, command, reservation.minutes)
    except BaseException:
        budget.release(conn, reservation)
        raise
    budget.attach(conn, reservation, ids)
    print(budget.ledger(conn, tag, budget_usd).line())
    return ids, reservation.minutes


def launch(args: argparse.Namespace) -> None:
    from mesh import aws, queue

    conn = queue.connect(aws.resolve_database_url())
    queue.init(conn)
    run = queue.load_run(conn, args.run_id)
    if args.max_cost is not None:
        queue.set_budget(conn, args.run_id, args.max_cost)
    start_workers(conn, args.run_id, run, args.machines, args.procs)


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
    failed = [p.exitcode for p in procs if p.exitcode != 0]
    if failed:
        raise SystemExit(f"{len(failed)} of {len(procs)} worker processes failed (exit codes {failed})")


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


def replay_jobs(jobs: list, out: Path, video: bool, bucket: str | None) -> list:
    from mesh import replay as replaying
    from mesh.sim import Sim

    s3 = None
    if bucket:
        import boto3

        s3 = boto3.client("s3")
    sims: dict[tuple[str, str, str], Sim] = {}
    results = []
    for run, record in jobs:
        key, revision = record.key, record.provenance.checkpoint_revision
        sim_key = (record.provenance.config_hash, key.variant, revision)
        if sim_key not in sims:
            sims[sim_key] = Sim(run, key.variant, revision=revision)
        sim = sims[sim_key]
        name = replaying.stem(key)
        path = (out / name).with_suffix(".mp4") if video else None
        episode = sim.run(key.seed, path)
        kept = str(path) if path else None
        if s3 and path:
            s3.upload_file(str(path), bucket, f"{name}.mp4")
            kept = f"s3://{bucket}/{name}.mp4"
        result = replaying.build(record, episode, sim.provenance, kept)
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).with_suffix(".json").write_text(result.to_json())
        if s3:
            s3.put_object(Bucket=bucket, Key=f"{name}.json", Body=result.to_json().encode())
        print(result.line(), flush=True)
        results.append(result)
    return results


def replay_on_fleet(jobs: list, out: Path, procs: int, max_cost: float | None) -> list:
    import json
    from datetime import datetime, timezone

    import boto3
    from botocore.exceptions import ClientError

    from mesh import aws, budget, queue
    from mesh import replay as replaying

    targets = {(run.env, run.device) for run, _ in jobs}
    if len(targets) > 1:
        raise SystemExit(f"replay --fleet runs one env and device per machine; these trials span {sorted(targets)}")
    platform = aws.platform(jobs[0][0])
    aws.check_procs(platform, procs)
    bucket = aws.stack().video_bucket
    s3 = boto3.client("s3", region_name=aws.REGION)
    started = datetime.now(timezone.utc)
    tag = f"replay-{started:%Y%m%d-%H%M%S}"
    conn = queue.connect(aws.resolve_database_url())
    queue.init(conn)
    limit = max_cost if max_cost is not None else budget.cost(1, platform.hourly_usd, aws.MAX_MINUTES)
    command = aws.replay_command([record.key.id for _, record in jobs], procs)
    ids, minutes = start_within_budget(conn, tag, limit, platform, 1, command)
    print(f"launched {platform.instance_type} Spot machine {' '.join(ids)} as {tag}; waiting for {len(jobs)} replays")
    pending = sorted((record.key for _, record in jobs), key=lambda k: (k.seed, k.variant))
    results = []
    deadline = time.monotonic() + (minutes + budget.BOOT_AND_SHUTDOWN_MINUTES) * 60
    while pending:
        stopped = all(i["State"]["Name"] in ("shutting-down", "terminated") for i in aws.instances(tag))
        for key in list(pending):
            name = f"{replaying.stem(key)}.json"
            try:
                obj = s3.get_object(Bucket=bucket, Key=name, IfModifiedSince=started)
            except ClientError as e:
                if e.response["Error"]["Code"] in ("NoSuchKey", "304", "NotModified"):
                    continue
                raise
            result = replaying.Replay.from_dict(json.loads(obj["Body"].read()))
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(result.to_json())
            print(result.line(), flush=True)
            results.append(result)
            pending.remove(key)
        if pending and (stopped or time.monotonic() > deadline):
            raise SystemExit(f"{tag} stopped with {len(pending)} replays missing: {[k.id for k in pending]}")
        if pending:
            time.sleep(20)
    return results


def replay(args: argparse.Namespace) -> None:
    from mesh import aws, queue
    from mesh import replay as replaying

    conn = queue.connect(aws.resolve_database_url())
    keys = [replaying.parse_key(text) for text in args.trial]
    for run_id in args.run_id:
        keys += replaying.sample(queue.failures(conn, run_id), args.failures, args.sampling_seed)
    if not keys:
        raise SystemExit("name trials as run/variant/seed, or pass --run-id to replay sampled failures")
    from huggingface_hub import HfApi

    histories: dict[tuple[str, str], frozenset[str]] = {}
    jobs = []
    for key in keys:
        record = queue.load_record(conn, key)
        if record is None:
            raise SystemExit(f"{key.id} has no recorded result")
        run = queue.load_run(conn, key.run_id)
        variant = run.variants[key.variant]
        branch = (variant.checkpoint, variant.revision)
        if branch not in histories:
            commits = HfApi().list_repo_commits(variant.checkpoint, revision=variant.revision)
            histories[branch] = frozenset(c.commit_id for c in commits)
        try:
            replaying.check(run, record, histories[branch])
        except replaying.Refused as refusal:
            raise SystemExit(f"replay refused: {refusal}")
        jobs.append((run, record))
    conn.close()

    procs = min(args.procs, len(jobs))
    if args.fleet:
        results = replay_on_fleet(jobs, args.out, procs, args.max_cost)
    elif procs == 1:
        results = replay_jobs(jobs, args.out, not args.no_video, args.bucket)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(procs) as pool:
            shards = pool.starmap(
                replay_jobs, [(jobs[i::procs], args.out, not args.no_video, args.bucket) for i in range(procs)]
            )
        results = [r for shard in shards for r in shard]
    counts = {v: sum(r.verdict == v for r in results) for v in replaying.Verdict}
    print(", ".join(f"{verdict} {n}" for verdict, n in counts.items()))
    if counts[replaying.Verdict.DIFFERENT_OUTCOME]:
        raise SystemExit(1)


def browse(args: argparse.Namespace) -> None:
    import os

    from mesh import aws, queue
    from mesh import browse as browsing

    conn = queue.connect(aws.resolve_database_url())
    bucket = None if os.environ.get("MESH_DB") else aws.stack().video_bucket
    server = browsing.serve(conn, bucket, args.out, args.port)
    print(f"browse trials at http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def status(args: argparse.Namespace) -> None:
    from mesh import aws, budget, queue

    conn = queue.connect(aws.resolve_database_url())
    for state, outcome, count in queue.status(conn, args.run_id):
        print(f"{state:<9} {outcome or '':<13} {count}")
    queue.init(conn)
    print(budget.ledger(conn, args.run_id, queue.load_budget(conn, args.run_id)).line())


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
    p.add_argument("--max-cost", type=float, help="run budget in USD, overriding the config")
    p.set_defaults(func=compare)

    p = sub.add_parser("launch", help="start more Spot machines for a queued run")
    p.add_argument("--run-id", required=True)
    p.add_argument("--machines", type=int, required=True)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--max-cost", type=float, help="set or change the run budget in USD")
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

    p = sub.add_parser("replay", help="rerun recorded trials and check they reproduce")
    p.add_argument("trial", nargs="*", default=[], help="trial id as run/variant/seed")
    p.add_argument("--run-id", nargs="+", default=[], help="replay sampled failures from these runs")
    p.add_argument("--failures", type=int, default=20, help="failures to sample per run")
    p.add_argument("--sampling-seed", type=int, default=0)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--bucket", help="also upload each replay's video and verdict here")
    p.add_argument("--fleet", action="store_true", help="replay on one Spot machine of the recording CPU type")
    p.add_argument("--max-cost", type=float, help="USD cap for the --fleet machine (default: its longest life)")
    p.set_defaults(func=replay)

    p = sub.add_parser("browse", help="open a local page to filter trials and watch their videos")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.set_defaults(func=browse)

    p = sub.add_parser("status", help="count a run's trials by state and outcome")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=status)

    args = parser.parse_args()
    args.func(args)
