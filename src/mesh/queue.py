from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass

import psycopg
from psycopg import sql

from mesh.config import RunConfig, Variant
from mesh.trial import TrialKey, TrialRecord

MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id text PRIMARY KEY,
    config jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS trials (
    run_id text NOT NULL REFERENCES runs,
    variant text NOT NULL,
    seed int NOT NULL,
    state text NOT NULL DEFAULT 'queued' CHECK (state IN ('queued', 'leased', 'recorded', 'error')),
    lease_owner text,
    lease_expires_at timestamptz,
    attempts int NOT NULL DEFAULT 0,
    outcome text CHECK (outcome IN ('success', 'failure', 'system_error')),
    record jsonb,
    last_error text,
    recorded_at timestamptz,
    finished_by text,
    PRIMARY KEY (run_id, variant, seed)
);
CREATE TABLE IF NOT EXISTS launches (
    id bigserial PRIMARY KEY,
    tag text NOT NULL,
    machines int NOT NULL,
    hourly_usd numeric NOT NULL,
    minutes int NOT NULL,
    cost_usd numeric NOT NULL,
    instance_ids text[],
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS launches_tag ON launches (tag);
ALTER TABLE runs ADD COLUMN IF NOT EXISTS max_cost_usd numeric;
"""


@dataclass(frozen=True)
class Lease:
    key: TrialKey
    attempt: int


def connect(url: str) -> psycopg.Connection:
    return psycopg.connect(url, autocommit=True)


def init(conn: psycopg.Connection, worker_password: str | None = None) -> None:
    conn.execute(SCHEMA)
    if worker_password is None:
        return
    with conn.transaction():
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'mesh_worker'").fetchone()
        verb = "ALTER" if exists else "CREATE"
        conn.execute(
            sql.SQL("{} ROLE mesh_worker LOGIN PASSWORD {}").format(sql.SQL(verb), sql.Literal(worker_password))
        )
        conn.execute("GRANT SELECT ON runs TO mesh_worker")
        conn.execute("GRANT SELECT, UPDATE ON trials TO mesh_worker")


def expand(conn: psycopg.Connection, run_id: str, run: RunConfig) -> int:
    with conn.transaction():
        stored = conn.execute("SELECT config FROM runs WHERE run_id = %s FOR UPDATE", (run_id,)).fetchone()
        if stored is None:
            conn.execute("INSERT INTO runs (run_id, config) VALUES (%s, %s)", (run_id, json.dumps(asdict(run))))
        else:
            existing = _parse_run(stored[0])
            if dataclasses.replace(existing, seed_count=run.seed_count) != run:
                raise ValueError(f"run {run_id} exists with a different task, variants or first seed")
            if run.seed_count < existing.seed_count:
                raise ValueError(f"run {run_id} already has {existing.seed_count} seeds; a run can grow, not shrink")
            conn.execute("UPDATE runs SET config = %s WHERE run_id = %s", (json.dumps(asdict(run)), run_id))
        cur = conn.cursor()
        cur.executemany(
            "INSERT INTO trials (run_id, variant, seed) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            [(run_id, variant, seed) for seed in run.seeds for variant in sorted(run.variants)],
        )
    return conn.execute("SELECT count(*) FROM trials WHERE run_id = %s", (run_id,)).fetchone()[0]


def _parse_run(raw: dict) -> RunConfig:
    return RunConfig(**{**raw, "variants": {name: Variant(**v) for name, v in raw["variants"].items()}})


def load_run(conn: psycopg.Connection, run_id: str) -> RunConfig:
    return _parse_run(conn.execute("SELECT config FROM runs WHERE run_id = %s", (run_id,)).fetchone()[0])


def set_budget(conn: psycopg.Connection, run_id: str, usd: float) -> None:
    conn.execute("UPDATE runs SET max_cost_usd = %s WHERE run_id = %s", (usd, run_id))


def load_budget(conn: psycopg.Connection, run_id: str) -> float | None:
    row = conn.execute("SELECT max_cost_usd::float8 FROM runs WHERE run_id = %s", (run_id,)).fetchone()
    return row[0] if row else None


def load_record(conn: psycopg.Connection, key: TrialKey) -> TrialRecord | None:
    row = conn.execute(
        "SELECT record FROM trials WHERE run_id = %s AND variant = %s AND seed = %s AND state = 'recorded'",
        (key.run_id, key.variant, key.seed),
    ).fetchone()
    return dataclasses.replace(TrialRecord.from_dict(row[0]), key=key) if row else None


def failures(conn: psycopg.Connection, run_id: str) -> list[TrialKey]:
    rows = conn.execute(
        """SELECT variant, seed FROM trials WHERE run_id = %s AND state = 'recorded' AND outcome = 'failure'
           ORDER BY seed, variant""",
        (run_id,),
    ).fetchall()
    return [TrialKey(run_id, variant, seed) for variant, seed in rows]


def claim(conn: psycopg.Connection, run_id: str, worker: str, lease_s: int) -> Lease | None:
    with conn.transaction():
        conn.execute(
            """UPDATE trials SET state = 'error', lease_owner = NULL, outcome = 'system_error',
                   last_error = coalesce(last_error, 'lease expired')
               WHERE run_id = %s AND state = 'leased' AND lease_expires_at < now() AND attempts >= %s""",
            (run_id, MAX_ATTEMPTS),
        )
        row = conn.execute(
            """WITH pick AS (
                   SELECT variant, seed FROM trials
                   WHERE run_id = %(r)s AND attempts < %(m)s
                     AND (state = 'queued' OR (state = 'leased' AND lease_expires_at < now()))
                   ORDER BY seed, variant LIMIT 1 FOR UPDATE SKIP LOCKED)
               UPDATE trials t SET state = 'leased', lease_owner = %(w)s, attempts = t.attempts + 1,
                   lease_expires_at = now() + make_interval(secs => %(s)s)
               FROM pick
               WHERE t.run_id = %(r)s AND t.variant = pick.variant AND t.seed = pick.seed
               RETURNING t.variant, t.seed, t.attempts""",
            {"w": worker, "s": lease_s, "r": run_id, "m": MAX_ATTEMPTS},
        ).fetchone()
    if row is None:
        return None
    return Lease(TrialKey(run_id, row[0], row[1]), row[2])


def renew(conn: psycopg.Connection, key: TrialKey, worker: str, lease_s: int) -> bool:
    cur = conn.execute(
        """UPDATE trials SET lease_expires_at = now() + make_interval(secs => %s)
           WHERE run_id = %s AND variant = %s AND seed = %s AND state = 'leased' AND lease_owner = %s""",
        (lease_s, key.run_id, key.variant, key.seed, worker),
    )
    return cur.rowcount == 1


def finish(conn: psycopg.Connection, record: TrialRecord, worker: str) -> bool:
    key = record.key
    cur = conn.execute(
        """UPDATE trials SET state = 'recorded', outcome = %s, record = %s, lease_owner = NULL,
               lease_expires_at = NULL, recorded_at = now(), finished_by = lease_owner
           WHERE run_id = %s AND variant = %s AND seed = %s AND state = 'leased' AND lease_owner = %s""",
        (record.outcome.value, record.to_json(), key.run_id, key.variant, key.seed, worker),
    )
    return cur.rowcount == 1


def fail(conn: psycopg.Connection, key: TrialKey, worker: str, error: str) -> bool:
    cur = conn.execute(
        """UPDATE trials SET last_error = %s, lease_owner = NULL, lease_expires_at = NULL,
               state = CASE WHEN attempts >= %s THEN 'error' ELSE 'queued' END,
               outcome = CASE WHEN attempts >= %s THEN 'system_error' END
           WHERE run_id = %s AND variant = %s AND seed = %s AND state = 'leased' AND lease_owner = %s""",
        (error, MAX_ATTEMPTS, MAX_ATTEMPTS, key.run_id, key.variant, key.seed, worker),
    )
    return cur.rowcount == 1


def remaining(conn: psycopg.Connection, run_id: str) -> int:
    return conn.execute(
        "SELECT count(*) FROM trials WHERE run_id = %s AND state IN ('queued', 'leased')", (run_id,)
    ).fetchone()[0]


@dataclass(frozen=True)
class Verification:
    expected: int
    rows: int
    recorded: int
    errors: int
    stuck: int
    inconsistent: list[str]
    retried: int

    @property
    def ok(self) -> bool:
        return (
            self.rows == self.expected
            and self.recorded + self.errors == self.rows
            and self.stuck == 0
            and not self.inconsistent
        )

    def lines(self) -> list[str]:
        return [
            f"trials expected {self.expected}, present {self.rows}",
            f"recorded {self.recorded}, error {self.errors}, still queued or leased {self.stuck}",
            f"needed more than one attempt {self.retried}",
            *(f"inconsistent: {k}" for k in self.inconsistent),
            "ok" if self.ok else "FAILED",
        ]


def verify(conn: psycopg.Connection, run_id: str) -> Verification:
    run = load_run(conn, run_id)
    rows, recorded, errors, stuck, retried = conn.execute(
        """SELECT count(*), count(*) FILTER (WHERE state = 'recorded'), count(*) FILTER (WHERE state = 'error'),
                  count(*) FILTER (WHERE state IN ('queued', 'leased')), count(*) FILTER (WHERE attempts > 1)
           FROM trials WHERE run_id = %s""",
        (run_id,),
    ).fetchone()
    inconsistent = [
        f"{run_id}/{v}/{s}"
        for v, s in conn.execute(
            """SELECT variant, seed FROM trials WHERE run_id = %s AND (
                   (state = 'recorded' AND (record IS NULL OR outcome IS NULL OR finished_by IS NULL
                        OR outcome = 'system_error'
                        OR record->>'outcome' <> outcome
                        OR record->'key'->>'variant' <> variant OR (record->'key'->>'seed')::int <> seed
                        OR (record->>'attempts')::int <> attempts))
                   OR (state = 'error' AND outcome IS DISTINCT FROM 'system_error'))
               ORDER BY seed, variant""",
            (run_id,),
        ).fetchall()
    ]
    return Verification(
        expected=len(run.variants) * run.seed_count,
        rows=rows,
        recorded=recorded,
        errors=errors,
        stuck=stuck,
        inconsistent=inconsistent,
        retried=retried,
    )


def status(conn: psycopg.Connection, run_id: str) -> list[tuple[str, str | None, int]]:
    return conn.execute(
        """SELECT state, outcome, count(*) FROM trials WHERE run_id = %s
           GROUP BY state, outcome ORDER BY state, outcome""",
        (run_id,),
    ).fetchall()
