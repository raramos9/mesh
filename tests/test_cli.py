import argparse
from pathlib import Path

import pytest

from mesh import aws, cli


def test_worker_machine_exits_nonzero_when_its_processes_crash(monkeypatch):
    monkeypatch.setattr(aws, "resolve_database_url", lambda: "postgresql://nobody@127.0.0.1:1/none")
    args = argparse.Namespace(run_id="r", procs=2, lease_s=60, out=Path("out"), bucket=None, no_video=True)
    with pytest.raises(SystemExit, match="2 of 2 worker processes failed"):
        cli.worker(args)
