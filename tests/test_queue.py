import dataclasses
import os
import threading
import uuid
from pathlib import Path

import pytest

from mesh import config, queue

DB = os.environ.get("MESH_TEST_DB")
CONFIG = Path(__file__).parent.parent / "configs" / "transfer_cube.yaml"
pytestmark = pytest.mark.skipif(not DB, reason="set MESH_TEST_DB to a disposable Postgres")


@pytest.fixture
def run_id():
    conn = queue.connect(DB)
    queue.init(conn)
    run = config.load(CONFIG)
    run = type(run)(**{**run.__dict__, "seed_count": 25})
    rid = f"test-{uuid.uuid4().hex[:8]}"
    assert queue.expand(conn, rid, run) == 50
    assert queue.expand(conn, rid, run) == 50
    return rid


def test_concurrent_workers_claim_each_trial_once(run_id):
    claims: list[tuple[str, int]] = []
    lock = threading.Lock()

    def worker(n: int) -> None:
        conn = queue.connect(DB)
        while lease := queue.claim(conn, run_id, f"w{n}", 60):
            with lock:
                claims.append((lease.key.variant, lease.key.seed))
            conn.execute(
                "UPDATE trials SET state = 'recorded', lease_owner = NULL WHERE run_id = %s AND variant = %s AND seed = %s",
                (run_id, lease.key.variant, lease.key.seed),
            )

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(claims) == 50
    assert len(set(claims)) == 50
    conn = queue.connect(DB)
    assert conn.execute("SELECT max(attempts) FROM trials WHERE run_id = %s", (run_id,)).fetchone()[0] == 1


def record_for(key):
    import numpy as np

    from mesh.trial import Episode, Provenance, TrialRecord

    episode = Episode(rewards=np.array([0, 4], dtype=np.float32), actions=np.zeros((2, 14)), success_stage=4)
    provenance = Provenance("ckpt", "rev", "cfg", "local", "cpu")
    return TrialRecord.from_episode(key, episode, provenance, 1.0, None)


def expire(conn, run_id):
    conn.execute("UPDATE trials SET lease_expires_at = now() - interval '1 second' WHERE run_id = %s", (run_id,))


def test_stale_worker_cannot_write_after_lease_moves(run_id):
    conn = queue.connect(DB)
    first = queue.claim(conn, run_id, "slow", 60)
    expire(conn, run_id)
    second = queue.claim(conn, run_id, "fast", 60)
    assert second.key == first.key and second.attempt == 2
    assert not queue.renew(conn, first.key, "slow", 60)
    assert queue.finish(conn, record_for(second.key), "fast")
    assert not queue.finish(conn, record_for(first.key), "slow")
    state, outcome = conn.execute(
        "SELECT state, outcome FROM trials WHERE run_id = %s AND variant = %s AND seed = %s",
        (run_id, first.key.variant, first.key.seed),
    ).fetchone()
    assert (state, outcome) == ("recorded", "success")


def test_system_errors_retry_then_stop_at_three(run_id):
    conn = queue.connect(DB)
    seen = []
    for _ in range(queue.MAX_ATTEMPTS):
        lease = queue.claim(conn, run_id, "w", 60)
        seen.append(lease.key)
        assert queue.fail(conn, lease.key, "w", "boom")
    assert len(set(seen)) == 1
    state, outcome, attempts = conn.execute(
        "SELECT state, outcome, attempts FROM trials WHERE run_id = %s AND variant = %s AND seed = %s",
        (run_id, seen[0].variant, seen[0].seed),
    ).fetchone()
    assert (state, outcome, attempts) == ("error", "system_error", 3)
    assert queue.claim(conn, run_id, "w", 60).key != seen[0]


def test_a_run_can_grow_but_not_change_or_shrink(run_id):
    conn = queue.connect(DB)
    run = queue.load_run(conn, run_id)
    grown = type(run)(**{**run.__dict__, "seed_count": 30})
    assert queue.expand(conn, run_id, grown) == 60
    assert queue.load_run(conn, run_id).seed_count == 30
    assert queue.verify(conn, run_id).expected == 60
    with pytest.raises(ValueError, match="grow, not shrink"):
        queue.expand(conn, run_id, run)
    with pytest.raises(ValueError, match="different task"):
        queue.expand(conn, run_id, type(run)(**{**grown.__dict__, "episode_steps": 10}))


def test_runs_stored_before_env_existed_load_as_aloha():
    run = config.load(CONFIG)
    raw = dataclasses.asdict(run)
    del raw["env"]
    assert queue._parse_run(raw) == run


def test_stored_config_omits_device_for_cpu_and_keeps_it_for_cuda():
    conn = queue.connect(DB)
    cpu = config.load(CONFIG)
    gpu = dataclasses.replace(cpu, env="libero", device="cuda")
    ids = {"cpu": f"cpu-{uuid.uuid4().hex[:8]}", "gpu": f"gpu-{uuid.uuid4().hex[:8]}"}
    queue.expand(conn, ids["cpu"], cpu)
    queue.expand(conn, ids["gpu"], gpu)
    stored = {k: conn.execute("SELECT config FROM runs WHERE run_id = %s", (v,)).fetchone()[0] for k, v in ids.items()}
    assert "device" not in stored["cpu"] and stored["gpu"]["device"] == "cuda"
    assert queue.load_run(conn, ids["cpu"]) == cpu and queue.load_run(conn, ids["gpu"]) == gpu
    queue.expand(conn, ids["cpu"], dataclasses.replace(cpu, seed_count=cpu.seed_count + 1))
    assert "device" not in conn.execute("SELECT config FROM runs WHERE run_id = %s", (ids["cpu"],)).fetchone()[0]
