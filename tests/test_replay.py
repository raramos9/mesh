import json
import os
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mesh import config, queue
from mesh import replay as replaying
from mesh.trial import Episode, Provenance, TrialKey, TrialRecord

DB = os.environ.get("MESH_TEST_DB")
CONFIG = Path(__file__).parent.parent / "configs" / "short.yaml"
RUN = config.load(CONFIG)
PUBLISHED = frozenset({"a" * 40})


def episode(stage: int, action: float = 0.0) -> Episode:
    return Episode(rewards=np.array([0, stage], dtype=np.float32), actions=np.full((2, 14), action), success_stage=4)


def record(ep: Episode, variant: str = "A", config_hash: str | None = None) -> TrialRecord:
    provenance = Provenance("ckpt", "a" * 40, config_hash or RUN.variant_hash(variant), "img", "cpu")
    return TrialRecord.from_episode(TrialKey("r", variant, 3), ep, provenance, 1.0, None)


def test_verdicts():
    failed = record(episode(1))
    assert replaying.judge(failed, episode(1)) == replaying.Verdict.EXACT
    assert replaying.judge(failed, episode(2, action=0.5)) == replaying.Verdict.SAME_OUTCOME
    assert replaying.judge(failed, episode(4, action=0.5)) == replaying.Verdict.DIFFERENT_OUTCOME


def test_refuses_a_changed_config():
    with pytest.raises(replaying.Refused, match="config"):
        replaying.check(RUN, record(episode(1), config_hash="stale"), PUBLISHED)
    replaying.check(RUN, record(episode(1)), PUBLISHED)


def test_refuses_a_revision_outside_the_branch_history():
    recorded = record(episode(1))
    for revision in ("main", "b" * 40):
        moved = replace(recorded, provenance=replace(recorded.provenance, checkpoint_revision=revision))
        with pytest.raises(replaying.Refused, match="not a commit in the history"):
            replaying.check(RUN, moved, PUBLISHED)


def test_refuses_a_system_error():
    broken = TrialRecord.from_error(TrialKey("r", "A", 3), record(episode(1)).provenance, 1.0, "boom")
    with pytest.raises(replaying.Refused, match="system error"):
        replaying.check(RUN, broken, PUBLISHED)


def test_sampling_is_fixed_by_its_seed():
    keys = [TrialKey("r", v, s) for s in range(50) for v in "AB"]
    picked = replaying.sample(keys, 10, sampling_seed=0)
    assert len(picked) == 10 and picked == sorted(picked, key=lambda k: (k.seed, k.variant))
    assert picked == replaying.sample(keys, 10, sampling_seed=0)
    assert picked != replaying.sample(keys, 10, sampling_seed=1)
    assert len(replaying.sample(keys[:4], 10, sampling_seed=0)) == 4


def test_trial_ids_parse_with_slashes_in_the_run_id():
    assert replaying.parse_key("team/r3-500/A/17") == TrialKey("team/r3-500", "A", 17)


def test_record_round_trips_through_json():
    original = replace(record(episode(4)), attempts=2, video="s3://b/k.mp4")
    assert TrialRecord.from_dict(json.loads(original.to_json())) == original


@pytest.mark.skipif(not DB, reason="set MESH_TEST_DB to a disposable Postgres")
def test_loads_records_and_lists_failures():
    conn = queue.connect(DB)
    queue.init(conn)
    run_id = f"replay-{uuid.uuid4().hex[:8]}"
    queue.expand(conn, run_id, RUN)
    while lease := queue.claim(conn, run_id, "w", 60):
        ep = episode(4 if lease.key.seed % 3 else 1)
        provenance = Provenance("ckpt", "rev", RUN.variant_hash(lease.key.variant), "img", "cpu")
        assert queue.finish(conn, TrialRecord.from_episode(lease.key, ep, provenance, 1.0, None), "w")

    failed = queue.failures(conn, run_id)
    assert failed and all(k.seed % 3 == 0 for k in failed)
    loaded = queue.load_record(conn, failed[0])
    assert loaded.key == failed[0] and loaded.outcome == "failure"
    assert queue.load_record(conn, TrialKey(run_id, "A", 10_000)) is None

    tampered = replace(loaded, key=TrialKey("../../etc", "A", 0))
    conn.execute(
        "UPDATE trials SET record = %s WHERE run_id = %s AND variant = %s AND seed = %s",
        (tampered.to_json(), run_id, failed[0].variant, failed[0].seed),
    )
    assert queue.load_record(conn, failed[0]).key == failed[0]


def test_replay_round_trips_through_json():
    recorded = record(episode(1))
    result = replaying.build(recorded, episode(4, action=0.5), recorded.provenance, "s3://b/r.mp4")
    assert replaying.Replay.from_dict(json.loads(result.to_json())) == result
    assert "recorded on" not in result.line()
