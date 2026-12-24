import json
import os
import threading
import uuid
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from mesh import browse, config, queue
from mesh.trial import Episode, Provenance, TrialRecord

DB = os.environ.get("MESH_TEST_DB")
CONFIG = Path(__file__).parent.parent / "configs" / "short.yaml"


def test_video_location_only_trusts_its_bucket_and_out(tmp_path):
    out = tmp_path / "out"
    assert browse.video_location("s3://vids/r/A/1/attempt-1.mp4", "vids", out) == ("s3", "r/A/1/attempt-1.mp4")
    assert browse.video_location("s3://other/r/A/1/attempt-1.mp4", "vids", out) is None
    assert browse.video_location("s3://vids/secrets.json", "vids", out) is None
    assert browse.video_location("s3://vids/r.mp4", None, out) is None
    inside = out / "r" / "A" / "1" / "attempt-1.mp4"
    assert browse.video_location(str(inside), None, out) == ("file", str(inside.resolve()))
    assert browse.video_location(str(out / ".." / "elsewhere.mp4"), None, out) is None
    assert browse.video_location("/etc/passwd", None, out) is None


@pytest.mark.skipif(not DB, reason="set MESH_TEST_DB to a disposable Postgres")
def test_server_lists_runs_trials_and_serves_only_recorded_videos(tmp_path):
    conn = queue.connect(DB)
    queue.init(conn)
    run_id = f"browse-{uuid.uuid4().hex[:8]}"
    queue.expand(conn, run_id, config.load(CONFIG))
    video = tmp_path / run_id / "A" / "0" / "attempt-1.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"not really an mp4")
    while lease := queue.claim(conn, run_id, "w", 60):
        key = lease.key
        if key.seed == 1:
            queue.fail(conn, key, "w", "boom")
            continue
        episode = Episode(rewards=np.array([0, 4 if key.variant == "A" else 1], dtype=np.float32), actions=np.zeros((2, 14)), success_stage=4)
        kept = str(video) if (key.variant, key.seed) == ("A", 0) else "/etc/passwd"
        record = TrialRecord.from_episode(key, episode, Provenance("c", "r", "h", "img", "cpu"), 1.0, kept)
        assert queue.finish(conn, record, "w")

    server = browse.serve(conn, None, tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    get = lambda path: urllib.request.urlopen(base + path).read()
    try:
        assert b"mesh trials" in get("/")
        listed = {r["run_id"]: r for r in json.loads(get("/api/runs"))}[run_id]
        assert (listed["trials"], listed["success"], listed["failure"], listed["system_error"]) == (40, 19, 19, 2)
        rows = json.loads(get(f"/api/trials?run={run_id}"))
        a0 = next(t for t in rows if (t["variant"], t["seed"]) == ("A", 0))
        assert (a0["outcome"], a0["max_stage"], a0["video"]) == ("success", 4, True)
        assert isinstance(a0["recorded_at"], float)
        assert next(t for t in rows if t["seed"] == 1)["recorded_at"] is None
        assert get(f"/video?run={run_id}&variant=A&seed=0") == b"not really an mp4"
        for path in (f"/video?run={run_id}&variant=B&seed=0", f"/video?run={run_id}&variant=A&seed=1"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                get(path)
        with pytest.raises(urllib.error.HTTPError, match="400"):
            get("/video?run=x&variant=A&seed=nope")
        rebound = urllib.request.Request(base + "/api/runs", headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError, match="403"):
            urllib.request.urlopen(rebound)
    finally:
        server.shutdown()
