import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from mesh import config, queue

DB = os.environ.get("MESH_TEST_DB")
ROOT = Path(__file__).parent.parent
MESH = Path(sys.executable).with_name("mesh")
LEASE_S = 10

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(not DB, reason="set MESH_TEST_DB to a disposable Postgres"),
]


def wait_for(predicate, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}")


def held_by(conn, run_id: str, proc: subprocess.Popen):
    return conn.execute(
        "SELECT variant, seed FROM trials WHERE run_id = %s AND state = 'leased' AND lease_owner = %s",
        (run_id, f"{socket.gethostname()}-{proc.pid}"),
    ).fetchone()


def row(conn, run_id: str, variant: str, seed: int):
    return conn.execute(
        "SELECT state, attempts, finished_by, record::text FROM trials WHERE run_id = %s AND variant = %s AND seed = %s",
        (run_id, variant, seed),
    ).fetchone()


def test_killed_and_frozen_workers_leave_exactly_one_result(tmp_path):
    conn = queue.connect(DB)
    queue.init(conn)
    run_id = f"kill-{uuid.uuid4().hex[:8]}"
    queue.expand(conn, run_id, config.load(ROOT / "configs" / "short.yaml"))

    logs = [tmp_path / f"worker{i}.log" for i in range(3)]
    workers = [
        subprocess.Popen(
            [MESH, "worker", "--run-id", run_id, "--lease-s", str(LEASE_S), "--out", str(tmp_path / "videos")],
            env={**os.environ, "MESH_DB": DB},
            stdout=log.open("w"),
            stderr=subprocess.STDOUT,
        )
        for log in logs
    ]
    victim, zombie, survivor = workers
    try:
        wait_for(lambda: conn.execute(
            "SELECT count(*) FROM trials WHERE run_id = %s AND state = 'recorded'", (run_id,)
        ).fetchone()[0] >= 3, 180, "workers to start recording")

        killed = wait_for(lambda: held_by(conn, run_id, victim), 30, "the victim to hold a lease")
        victim.send_signal(signal.SIGKILL)
        victim.wait()

        frozen = wait_for(lambda: held_by(conn, run_id, zombie), 30, "the zombie to hold a lease")
        zombie.send_signal(signal.SIGSTOP)
        wait_for(lambda: row(conn, run_id, *frozen)[0] == "recorded", 3 * LEASE_S + 30, "the frozen trial to be taken over")
        kept_while_frozen = row(conn, run_id, *frozen)
        zombie.send_signal(signal.SIGCONT)

        frozen_id = f"{run_id}/{frozen[0]}/{frozen[1]}"
        wait_for(lambda: f"discarded result for {frozen_id}" in logs[1].read_text(), 60, "the zombie's write to be refused")
        for proc in (zombie, survivor):
            assert proc.wait(timeout=180) == 0
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.kill()

    report = queue.verify(conn, run_id)
    assert report.ok, report.lines()
    assert report.recorded == 40

    state, attempts, finished_by, _ = row(conn, run_id, *killed)
    assert state == "recorded" and attempts >= 2
    assert finished_by != f"{socket.gethostname()}-{victim.pid}"

    assert row(conn, run_id, *frozen) == kept_while_frozen
    assert kept_while_frozen[2] != f"{socket.gethostname()}-{zombie.pid}"

    videos = sorted(p.name for p in (tmp_path / "videos" / run_id / frozen[0] / str(frozen[1])).iterdir())
    assert len(videos) >= 2, videos
