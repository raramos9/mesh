import os
import uuid
from pathlib import Path

import numpy as np
import pytest

from mesh import config, queue
from mesh import report as reporting
from mesh.trial import Episode, Provenance, TrialKey, TrialRecord

DB = os.environ.get("MESH_TEST_DB")
CONFIG = Path(__file__).parent.parent / "configs" / "short.yaml"
pytestmark = pytest.mark.skipif(not DB, reason="set MESH_TEST_DB to a disposable Postgres")


def finish_all(conn, run_id, outcome_for, image=lambda key: "img@sha256:1"):
    while lease := queue.claim(conn, run_id, "w", 60):
        key = lease.key
        stage = 4 if outcome_for(key) else 1
        episode = Episode(rewards=np.array([0, stage], dtype=np.float32), actions=np.zeros((2, 14)), success_stage=4)
        provenance = Provenance("ckpt", "rev", f"cfg-{key.variant}", image(key), "cpu")
        assert queue.finish(conn, TrialRecord.from_episode(key, episode, provenance, 1.0, None), "w")


@pytest.fixture
def run_id():
    conn = queue.connect(DB)
    queue.init(conn)
    rid = f"report-{uuid.uuid4().hex[:8]}"
    queue.expand(conn, rid, config.load(CONFIG))
    return rid


def test_report_pairs_seeds_and_names_a_clear_winner(run_id):
    conn = queue.connect(DB)
    finish_all(conn, run_id, lambda key: key.variant == "B" or key.seed % 2 == 0)
    result = reporting.build(conn, run_id)
    c = result.comparison
    assert (result.pairs, result.excluded_pairs) == (20, 0)
    assert (c.a.successes, c.b.successes, c.only_b_succeeds, c.only_a_succeeds) == (10, 20, 10, 0)
    assert c.verdict == "better"


def test_report_refuses_an_unfinished_run(run_id):
    with pytest.raises(reporting.Refused, match="mesh verify"):
        reporting.build(queue.connect(DB), run_id)


def test_report_refuses_to_mix_laptop_and_fleet(run_id):
    conn = queue.connect(DB)
    finish_all(conn, run_id, lambda key: True, image=lambda key: "local" if key.seed == 0 else "img@sha256:1")
    with pytest.raises(reporting.Refused, match="laptop and fleet"):
        reporting.build(conn, run_id)


def test_system_errors_drop_the_whole_pair(run_id):
    conn = queue.connect(DB)
    for _ in range(queue.MAX_ATTEMPTS):
        lease = queue.claim(conn, run_id, "w", 60)
        queue.fail(conn, lease.key, "w", "boom")
    finish_all(conn, run_id, lambda key: True)
    result = reporting.build(conn, run_id)
    assert (result.pairs, result.excluded_pairs) == (19, 1)
