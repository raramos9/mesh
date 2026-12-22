from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import psycopg

from mesh import queue
from mesh.stats import Comparison, compare

ROBOT_OUTCOMES = ("success", "failure")


class Refused(Exception):
    pass


@dataclass(frozen=True)
class Report:
    run_id: str
    baseline: str
    candidate: str
    pairs: int
    excluded_pairs: int
    images: list[str]
    setups: dict[str, dict[str, str]]
    comparison: Comparison

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def lines(self) -> list[str]:
        c, a, b = self.comparison, self.baseline, self.candidate
        pct = lambda x: f"{100 * x:.1f}%"
        span = lambda i: f"{pct(i.low)} to {pct(i.high)}"
        return [
            f"run {self.run_id}: {self.pairs} paired seeds, {self.excluded_pairs} excluded for system errors",
            f"{a}: {c.a.successes}/{c.a.trials} = {pct(c.a.value)}  (95% {span(c.a.interval)})",
            f"{b}: {c.b.successes}/{c.b.trials} = {pct(c.b.value)}  (95% {span(c.b.interval)})",
            f"{b} - {a}: {100 * c.difference:+.1f} points  (95% paired bootstrap {100 * c.difference_interval.low:+.1f} to {100 * c.difference_interval.high:+.1f})",
            f"seeds where only {b} succeeds: {c.only_b_succeeds}; only {a}: {c.only_a_succeeds}; both: {c.both_succeed}; neither: {c.both_fail}",
            f"verdict: {b} is {c.verdict}" if c.verdict != "not enough evidence" else "verdict: not enough evidence",
        ]


def build(conn: psycopg.Connection, run_id: str) -> Report:
    check = queue.verify(conn, run_id)
    if not check.ok:
        raise Refused("run does not pass mesh verify:\n" + "\n".join(check.lines()))

    run = queue.load_run(conn, run_id)
    baseline, candidate = sorted(run.variants)
    rows = conn.execute(
        """SELECT seed, variant, outcome, record->'provenance' FROM trials
           WHERE run_id = %s AND state = 'recorded'""",
        (run_id,),
    ).fetchall()

    images = sorted({p["image"] for *_, p in rows})
    if "local" in images and len(images) > 1:
        raise Refused(f"run mixes laptop and fleet trials, whose renderers differ: {images}")
    setups: dict[str, dict[str, str]] = {}
    for variant in (baseline, candidate):
        found = {(p["checkpoint_revision"], p["config_hash"]) for _, v, _, p in rows if v == variant}
        if len(found) != 1:
            raise Refused(f"variant {variant} ran with more than one checkpoint or config: {sorted(found)}")
        revision, config_hash = found.pop()
        setups[variant] = {"checkpoint_revision": revision, "config_hash": config_hash}

    by_seed: dict[int, dict[str, str]] = {}
    for seed, variant, outcome, _ in rows:
        by_seed.setdefault(seed, {})[variant] = outcome
    paired = sorted(
        seed
        for seed in run.seeds
        if by_seed.get(seed, {}).get(baseline) in ROBOT_OUTCOMES
        and by_seed.get(seed, {}).get(candidate) in ROBOT_OUTCOMES
    )
    if not paired:
        raise Refused("no seed has a robot outcome for both variants")
    a = np.array([by_seed[s][baseline] == "success" for s in paired])
    b = np.array([by_seed[s][candidate] == "success" for s in paired])
    return Report(
        run_id=run_id,
        baseline=baseline,
        candidate=candidate,
        pairs=len(paired),
        excluded_pairs=len(run.seeds) - len(paired),
        images=images,
        setups=setups,
        comparison=compare(a, b),
    )
