"""SQLite outbox. Only unclaimed jobs can be picked up after a restart."""
import asyncio
import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from threading import Event, Thread

from services.notifications import notify

log = logging.getLogger("support.queue")


def initialize(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS alert_jobs (
        id INTEGER PRIMARY KEY, service TEXT, issuer TEXT, channel TEXT,
        metric TEXT, day TEXT, amount INTEGER, state TEXT DEFAULT 'pending',
        UNIQUE(service, issuer, channel, metric, day))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS alert_recovery (
        job_id INTEGER PRIMARY KEY, actor TEXT NOT NULL, recorded TEXT DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("""CREATE INDEX IF NOT EXISTS pending_jobs
        ON alert_jobs(service, issuer, state, id)""")


def enabled():
    return tuple(c for c in ("EMAIL", "SLACK") if os.getenv(f"SUPPORT_ALERT_{c}_ENABLED") == "1")


def enqueue(conn, scope, metric, day, amount):
    for channel in enabled():
        conn.execute("""INSERT OR IGNORE INTO alert_jobs
            (service,issuer,channel,metric,day,amount) VALUES (?,?,?,?,?,?)""",
                     (*scope, channel, metric, day, amount))


def run_one(db, scope, record):
    channels = enabled()
    if not channels:
        return False
    with closing(sqlite3.connect(db)) as conn, conn:
        job = conn.execute("""SELECT id,channel,metric,day,amount FROM alert_jobs
            WHERE service=? AND issuer=? AND state='pending' AND channel IN (?,?)
            ORDER BY id LIMIT 1""", (*scope, channels[0], channels[-1])).fetchone()
        if not job:
            return False
        job_id, channel, metric, day, amount = job
        if not conn.execute("""UPDATE alert_jobs SET state='sending'
                WHERE id=? AND state='pending'""", (job_id,)).rowcount:
            return False

    # No database lock during network I/O. Never replay an ambiguous send.
    outcome = "unknown"

    def capture(*args):
        nonlocal outcome
        outcome = "rejected" if args[-1] == "failed" else args[-1]
        record(*args)

    try:
        notify(scope[0], metric, day, amount, record=capture, only=channel)
    except (sqlite3.Error, OSError, ValueError, KeyError, RuntimeError):
        log.error("Alert worker failed job=%d", job_id)
        outcome = "unknown"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE alert_jobs SET state=? WHERE id=?", (outcome, job_id))
    return True


def attach(app, db, scope, record):
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        with_worker = bool(enabled())
        stop = Event()

        def consume():
            while not stop.is_set():
                try:
                    if run_one(db, scope, record):
                        continue
                except sqlite3.Error:
                    log.exception("Alert queue database unavailable")
                stop.wait(1)

        async with original(application) as state:
            if with_worker:
                worker = Thread(target=consume, name="support-alerts", daemon=True)
                worker.start()
            try:
                yield state
            finally:
                stop.set()
                if with_worker:
                    await asyncio.to_thread(worker.join, 10)

    app.router.lifespan_context = lifespan

def recover(db, scope, job_id, actor):
    """Allow one manual requeue per explicitly rejected job."""
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("""SELECT channel FROM alert_jobs WHERE id=? AND service=?
            AND issuer=? AND state='rejected'""", (job_id, *scope)).fetchone()
        if not row or row[0] not in enabled():
            return False
        if not conn.execute("INSERT OR IGNORE INTO alert_recovery(job_id,actor) VALUES (?,?)",
                            (job_id, actor)).rowcount:
            return False
        conn.execute("UPDATE alert_jobs SET state='pending' WHERE id=?", (job_id,))
        return True
