from __future__ import annotations

from dataclasses import dataclass

import psycopg

BOOT_AND_SHUTDOWN_MINUTES = 5
MIN_MINUTES = 10


class OverBudget(Exception):
    pass


@dataclass(frozen=True)
class Reservation:
    id: int
    minutes: int
    cost_usd: float


@dataclass(frozen=True)
class Ledger:
    budget_usd: float | None
    reserved_usd: float
    elapsed_usd: float

    def line(self) -> str:
        if self.budget_usd is None:
            return f"no budget, ${self.reserved_usd:.2f} reserved (up to ${self.elapsed_usd:.2f} used so far)"
        left = self.budget_usd - self.reserved_usd
        return (
            f"budget ${self.budget_usd:.2f}, ${self.reserved_usd:.2f} reserved "
            f"(up to ${self.elapsed_usd:.2f} used so far), ${left:.2f} left"
        )


def cost(machines: int, hourly_usd: float, minutes: int) -> float:
    return machines * hourly_usd * (minutes + BOOT_AND_SHUTDOWN_MINUTES) / 60


def reserve(
    conn: psycopg.Connection, tag: str, budget_usd: float, hourly_usd: float, machines: int, max_minutes: int
) -> Reservation:
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('mesh-launch:' || %s))", (tag,))
        reserved = ledger(conn, tag, budget_usd).reserved_usd
        per_minute = machines * hourly_usd / 60
        affordable = int((budget_usd - reserved) / per_minute) - BOOT_AND_SHUTDOWN_MINUTES
        minutes = min(max_minutes, affordable)
        if minutes < MIN_MINUTES:
            raise OverBudget(
                f"{tag}: ${budget_usd - reserved:.2f} of ${budget_usd:.2f} left, not enough for "
                f"{machines} machine(s) at ${hourly_usd:.4f}/h for {MIN_MINUTES} minutes"
            )
        price = cost(machines, hourly_usd, minutes)
        row = conn.execute(
            """INSERT INTO launches (tag, machines, hourly_usd, minutes, cost_usd)
               VALUES (%s, %s, %s, %s, %s) RETURNING id""",
            (tag, machines, hourly_usd, minutes, price),
        ).fetchone()
    return Reservation(row[0], minutes, price)


def attach(conn: psycopg.Connection, reservation: Reservation, instance_ids: list[str]) -> None:
    conn.execute("UPDATE launches SET instance_ids = %s WHERE id = %s", (instance_ids, reservation.id))


def release(conn: psycopg.Connection, reservation: Reservation) -> None:
    conn.execute("DELETE FROM launches WHERE id = %s AND instance_ids IS NULL", (reservation.id,))


def ledger(conn: psycopg.Connection, tag: str, budget_usd: float | None) -> Ledger:
    reserved, elapsed = conn.execute(
        """SELECT coalesce(sum(cost_usd), 0)::float8,
                  coalesce(sum(machines * hourly_usd / 60 * least(
                      extract(epoch FROM now() - created_at) / 60, minutes + %s)), 0)::float8
           FROM launches WHERE tag = %s""",
        (BOOT_AND_SHUTDOWN_MINUTES, tag),
    ).fetchone()
    return Ledger(budget_usd, reserved, elapsed)
