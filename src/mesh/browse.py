from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import psycopg

PAGE = Path(__file__).with_name("browse.html")


def runs(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        """SELECT r.run_id, r.created_at, r.config, count(t.*),
                  count(*) FILTER (WHERE t.outcome = 'success'),
                  count(*) FILTER (WHERE t.outcome = 'failure'),
                  count(*) FILTER (WHERE t.outcome = 'system_error'),
                  count(*) FILTER (WHERE t.state IN ('queued', 'leased'))
           FROM runs r LEFT JOIN trials t USING (run_id)
           GROUP BY r.run_id ORDER BY r.created_at DESC"""
    ).fetchall()
    return [
        {
            "run_id": run_id,
            "created_at": created.isoformat(),
            "task": config["task"],
            "variants": sorted(config["variants"]),
            "trials": total,
            "success": success,
            "failure": failure,
            "system_error": errors,
            "unfinished": unfinished,
        }
        for run_id, created, config, total, success, failure, errors, unfinished in rows
    ]


def trials(conn: psycopg.Connection, run_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT variant, seed, state, outcome, attempts,
                  (record->>'max_stage')::int, (record->>'steps')::int, (record->>'duration_s')::float,
                  record->>'video' IS NOT NULL, extract(epoch FROM recorded_at)::float
           FROM trials WHERE run_id = %s ORDER BY seed, variant""",
        (run_id,),
    ).fetchall()
    return [
        {
            "variant": variant,
            "seed": seed,
            "state": state,
            "outcome": outcome,
            "attempts": attempts,
            "max_stage": max_stage,
            "steps": steps,
            "duration_s": duration,
            "video": has_video,
            "recorded_at": recorded_at,
        }
        for variant, seed, state, outcome, attempts, max_stage, steps, duration, has_video, recorded_at in rows
    ]


def video_location(stored: str, bucket: str | None, out: Path) -> tuple[str, str] | None:
    if stored.startswith("s3://"):
        name, _, key = stored.removeprefix("s3://").partition("/")
        return ("s3", key) if bucket and name == bucket and key.endswith(".mp4") else None
    path = Path(stored).resolve()
    return ("file", str(path)) if path.is_relative_to(out.resolve()) and path.suffix == ".mp4" else None


class Handler(BaseHTTPRequestHandler):
    conn: psycopg.Connection
    bucket: str | None
    out: Path
    s3 = None

    def do_GET(self) -> None:
        port = self.server.server_address[1]
        if self.headers.get("Host", "").lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
            return
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                self.json(runs(self.conn))
            elif url.path == "/api/trials":
                self.json(trials(self.conn, query["run"]))
            elif url.path == "/video":
                self.video(query["run"], query["variant"], int(query["seed"]))
            else:
                self.send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        except (KeyError, ValueError):
            self.send(HTTPStatus.BAD_REQUEST, b"bad request", "text/plain")

    def video(self, run_id: str, variant: str, seed: int) -> None:
        row = self.conn.execute(
            "SELECT record->>'video' FROM trials WHERE run_id = %s AND variant = %s AND seed = %s",
            (run_id, variant, seed),
        ).fetchone()
        where = video_location(row[0], self.bucket, self.out) if row and row[0] else None
        if where is None:
            self.send(HTTPStatus.NOT_FOUND, b"no video", "text/plain")
            return
        kind, target = where
        if kind == "file":
            self.send(HTTPStatus.OK, Path(target).read_bytes(), mimetypes.guess_type(target)[0] or "video/mp4")
            return
        signed = self.s3.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": target}, ExpiresIn=3600
        )
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", signed)
        self.end_headers()

    def json(self, body: object) -> None:
        self.send(HTTPStatus.OK, json.dumps(body).encode(), "application/json")

    def send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def serve(conn: psycopg.Connection, bucket: str | None, out: Path, port: int) -> ThreadingHTTPServer:
    s3 = None
    if bucket:
        import boto3

        from mesh.aws import REGION

        s3 = boto3.client("s3", region_name=REGION)
    handler = type("BoundHandler", (Handler,), {"conn": conn, "bucket": bucket, "out": out, "s3": s3})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)
