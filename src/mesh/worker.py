from __future__ import annotations

import dataclasses
import logging
import os
import socket
import threading
import time
import traceback
from pathlib import Path

import psycopg

from mesh import queue
from mesh.trial import TrialKey, TrialRecord

log = logging.getLogger("mesh.worker")


class Heartbeat:
    def __init__(self, conn: psycopg.Connection, key: TrialKey, worker: str, lease_s: int):
        self.conn, self.key, self.worker, self.lease_s = conn, key, worker, lease_s
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.beat, daemon=True)

    def beat(self) -> None:
        while not self.stop.wait(self.lease_s / 3):
            try:
                held = queue.renew(self.conn, self.key, self.worker, self.lease_s)
            except psycopg.Error:
                log.exception("heartbeat failed on %s; the lease will expire", self.key.id)
                return
            if not held:
                log.warning("lost lease on %s", self.key.id)
                return

    def __enter__(self) -> Heartbeat:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join()


class VideoStore:
    def __init__(self, out: Path, bucket: str | None):
        self.out, self.bucket = out, bucket
        self.s3 = None
        if bucket:
            import boto3

            self.s3 = boto3.client("s3")

    def local_path(self, lease: queue.Lease) -> Path:
        return self.out / self.object_key(lease)

    @staticmethod
    def object_key(lease: queue.Lease) -> str:
        key = lease.key
        return f"{key.run_id}/{key.variant}/{key.seed}/attempt-{lease.attempt}.mp4"

    def keep(self, lease: queue.Lease, path: Path) -> str:
        if self.s3 is None:
            return str(path)
        object_key = self.object_key(lease)
        self.s3.upload_file(str(path), self.bucket, object_key)
        path.unlink()
        return f"s3://{self.bucket}/{object_key}"


def work(
    db_url: str,
    run_id: str,
    *,
    lease_s: int = 60,
    out: Path = Path("out"),
    bucket: str | None = None,
    video: bool = True,
    idle_s: float = 5,
) -> int:
    from mesh.sim import Sim

    worker = f"{socket.gethostname()}-{os.getpid()}"
    conn, beat_conn = queue.connect(db_url), queue.connect(db_url)
    run = queue.load_run(conn, run_id)
    store = VideoStore(out, bucket)
    sims = {name: Sim(run, name) for name in run.variants}
    done = 0
    while True:
        lease = queue.claim(conn, run_id, worker, lease_s)
        if lease is None:
            if queue.remaining(conn, run_id) == 0:
                log.info("%s finished %d trials", worker, done)
                return done
            time.sleep(idle_s)
            continue
        key = lease.key
        with Heartbeat(beat_conn, key, worker, lease_s):
            started = time.perf_counter()
            try:
                sim = sims[key.variant]
                path = store.local_path(lease) if video else None
                episode = sim.run(key.seed, path)
                kept = store.keep(lease, path) if path else None
                record = TrialRecord.from_episode(
                    key, episode, sim.provenance, time.perf_counter() - started, kept
                )
                record = dataclasses.replace(record, attempts=lease.attempt)
            except Exception:
                queue.fail(conn, key, worker, traceback.format_exc(limit=5))
                log.exception("system error on %s", key.id)
                continue
        if queue.finish(conn, record, worker):
            done += 1
            log.info("%s %s stage=%s %.1fs", key.id, record.outcome, record.max_stage, record.duration_s)
        else:
            log.warning("discarded result for %s: lease no longer held", key.id)
