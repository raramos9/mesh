import dataclasses
import os
import threading
import uuid
from pathlib import Path

import pytest

from mesh import aws, budget, cli, config, queue

DB = os.environ.get("MESH_TEST_DB")
CONFIG = Path(__file__).parent.parent / "configs" / "transfer_cube.yaml"
HOURLY = aws.PLATFORMS[("libero", "cpu")].hourly_usd
needs_db = pytest.mark.skipif(not DB, reason="set MESH_TEST_DB to a disposable Postgres")


@pytest.fixture
def conn():
    c = queue.connect(DB)
    queue.init(c)
    return c


def tag() -> str:
    return f"test-{uuid.uuid4().hex[:8]}"


@needs_db
def test_launch_with_room_gets_the_full_machine_life(conn):
    r = budget.reserve(conn, tag(), 100.0, HOURLY, 4, aws.MAX_MINUTES)
    assert r.minutes == aws.MAX_MINUTES
    assert r.cost_usd == pytest.approx(4 * HOURLY * (aws.MAX_MINUTES + budget.BOOT_AND_SHUTDOWN_MINUTES) / 60)


@needs_db
def test_tight_budget_shortens_machine_life_then_refuses(conn):
    t = tag()
    first = budget.reserve(conn, t, 0.50, HOURLY, 2, aws.MAX_MINUTES)
    assert budget.MIN_MINUTES <= first.minutes < aws.MAX_MINUTES
    assert first.cost_usd <= 0.50
    with pytest.raises(budget.OverBudget):
        budget.reserve(conn, t, 0.50, HOURLY, 1, aws.MAX_MINUTES)
    assert budget.ledger(conn, t, 0.50).reserved_usd == pytest.approx(first.cost_usd)


@needs_db
def test_raising_the_budget_allows_another_launch(conn):
    t = tag()
    budget.reserve(conn, t, 0.50, HOURLY, 2, aws.MAX_MINUTES)
    budget.reserve(conn, t, 2.00, HOURLY, 1, aws.MAX_MINUTES)
    assert budget.ledger(conn, t, 2.00).reserved_usd <= 2.00


@needs_db
def test_concurrent_launches_never_overspend_together():
    t, limit = tag(), 3.0
    won: list[budget.Reservation] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def launcher() -> None:
        c = queue.connect(DB)
        start.wait()
        try:
            r = budget.reserve(c, t, limit, HOURLY, 1, aws.MAX_MINUTES)
        except budget.OverBudget:
            return
        with lock:
            won.append(r)

    queue.init(queue.connect(DB))
    threads = [threading.Thread(target=launcher) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    total = budget.ledger(queue.connect(DB), t, limit).reserved_usd
    assert total == pytest.approx(sum(r.cost_usd for r in won))
    assert total <= limit
    assert limit - total < budget.cost(1, HOURLY, budget.MIN_MINUTES)


@needs_db
def test_failed_machine_start_gives_the_money_back(conn, monkeypatch):
    t = tag()

    def refuse(*_args):
        raise RuntimeError("InsufficientInstanceCapacity")

    monkeypatch.setattr(aws, "start", refuse)
    with pytest.raises(RuntimeError):
        cli.start_within_budget(conn, t, 5.0, aws.PLATFORMS[("libero", "cpu")], 2, "worker")
    assert budget.ledger(conn, t, 5.0).reserved_usd == 0


@needs_db
def test_started_machines_stay_charged(conn, monkeypatch):
    t = tag()
    monkeypatch.setattr(aws, "start", lambda *_args: ["i-1", "i-2"])
    ids, minutes = cli.start_within_budget(conn, t, 5.0, aws.PLATFORMS[("libero", "cpu")], 2, "worker")
    assert ids == ["i-1", "i-2"] and minutes == aws.MAX_MINUTES
    row = conn.execute("SELECT instance_ids FROM launches WHERE tag = %s", (t,)).fetchone()
    assert row[0] == ["i-1", "i-2"]
    assert budget.ledger(conn, t, 5.0).reserved_usd == pytest.approx(budget.cost(2, HOURLY, minutes))


@needs_db
def test_budget_lives_outside_the_config_workers_read(conn):
    run = dataclasses.replace(config.load(CONFIG), seed_count=2)
    rid = tag()
    queue.expand(conn, rid, run)
    assert queue.load_budget(conn, rid) is None
    queue.set_budget(conn, rid, 1.0)
    queue.set_budget(conn, rid, 4.0)
    assert queue.load_budget(conn, rid) == 4.0
    stored = conn.execute("SELECT config FROM runs WHERE run_id = %s", (rid,)).fetchone()[0]
    assert set(stored) == {f.name for f in dataclasses.fields(config.RunConfig)} - {"device"}
    assert queue.load_run(conn, rid) == run


def test_config_reads_budget_without_changing_the_run(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(CONFIG.read_text() + "max_cost_usd: 7.5\n")
    assert config.max_cost_usd(path) == 7.5
    assert config.max_cost_usd(CONFIG) is None
    assert config.load(path) == config.load(CONFIG)


def test_machine_shuts_itself_down_at_its_reserved_deadline():
    s = aws.Stack("db", "arn:db", "arn:w", "bucket", "1.dkr.ecr.us-east-1.amazonaws.com/repo", "arn:p", "sg")
    script = aws.user_data(s, "run", "image", "worker", 37)
    assert "shutdown -h +39\n" in script
    assert "(sleep 2220; docker stop --time 30 mesh-worker) &\n" in script
    assert "docker run --rm --name mesh-worker " in script
