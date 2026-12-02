"""SQLite persistence layer.

Two kinds of tables:

* *source-of-truth* tables (``shows``, ``slot_rules``, ``episode_overrides``)
  hold exactly what editors submit;
* the *materialised* ``episodes`` table is rebuilt transactionally for the
  affected show after every edit.  It stores each episode's resolved status and
  actual UTC instant, so schedule range queries are a single indexed range
  scan -- no per-week expansion from the first week, and no timezone math at
  read time.

Concurrency: WAL mode lets readers keep serving the old table while a writer
validates and installs a new schedule.  A partial unique index on
``air_utc`` makes same-instant collisions impossible to commit; the offending
transaction is rolled back and the old rows remain untouched.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator

from .scheduling import (
    EpisodeOverride,
    ShowSpec,
    SlotRule,
    build_episodes,
    build_episodes_range,
    next_rule_start,
    to_iso_z,
)

# (status, air_utc ISO string or None, local_date ISO string or None)
StoredEpisode = tuple[str, str | None, str | None]

DEFAULT_DB_PATH = os.environ.get("RADIO_DB_PATH", "/data/radio.db")

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS shows (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL UNIQUE,
    timezone      TEXT NOT NULL,
    first_monday  TEXT NOT NULL,          -- ISO date of the first week's Monday
    num_weeks     INTEGER NOT NULL CHECK (num_weeks > 0)
);

CREATE TABLE IF NOT EXISTS slot_rules (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    show_id           INTEGER NOT NULL REFERENCES shows(id) ON DELETE CASCADE,
    valid_from_week   INTEGER NOT NULL CHECK (valid_from_week >= 1),
    weekday           INTEGER NOT NULL CHECK (weekday BETWEEN 1 AND 7),
    hour              INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
    minute            INTEGER NOT NULL CHECK (minute BETWEEN 0 AND 59),
    UNIQUE (show_id, valid_from_week)
);

CREATE TABLE IF NOT EXISTS episode_overrides (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    show_id      INTEGER NOT NULL REFERENCES shows(id) ON DELETE CASCADE,
    episode_no   INTEGER NOT NULL CHECK (episode_no >= 1),
    action       TEXT NOT NULL CHECK (action IN ('reschedule', 'cancel')),
    air_utc      TEXT,                    -- UTC ISO-8601 ('Z' suffix) when rescheduled
    note         TEXT,
    UNIQUE (show_id, episode_no)
);

CREATE TABLE IF NOT EXISTS episodes (
    show_id      INTEGER NOT NULL REFERENCES shows(id) ON DELETE CASCADE,
    episode_no   INTEGER NOT NULL CHECK (episode_no >= 1),
    status       TEXT NOT NULL CHECK (status IN
                     ('scheduled', 'rescheduled', 'cancelled', 'skipped')),
    air_utc      TEXT,                    -- actual broadcast instant; NULL unless on air
    local_date   TEXT,                    -- regular-slot local calendar date
    PRIMARY KEY (show_id, episode_no)
);

-- Only episodes that actually go on air participate in collision detection.
CREATE UNIQUE INDEX IF NOT EXISTS ux_episodes_air_utc
    ON episodes(air_utc) WHERE air_utc IS NOT NULL;

CREATE INDEX IF NOT EXISTS ix_episodes_air_utc_range
    ON episodes(air_utc);
"""


def connect(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def init_db(db_path: str | None = None, *, seed: bool = False) -> None:
    from . import seed as seed_module

    path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
        if seed and conn.execute("SELECT COUNT(*) FROM shows").fetchone()[0] == 0:
            seed_module.seed_demo(conn)
    finally:
        conn.close()


@contextmanager
def write_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Serialize writers; readers are never blocked (WAL)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    else:
        conn.commit()


class CollisionError(Exception):
    """Raised when two episodes would occupy the same UTC instant."""

    def __init__(self, conflicts: list[dict]):
        self.conflicts = conflicts
        instants = sorted({row["air_utc"] for row in conflicts})
        super().__init__(
            "schedule conflict at UTC instant(s): " + ", ".join(instants)
        )


def _load_show(conn: sqlite3.Connection, show_id: int) -> ShowSpec:
    row = conn.execute(
        "SELECT id, timezone, first_monday, num_weeks FROM shows WHERE id = ?",
        (show_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"show {show_id} not found")
    from datetime import date

    return ShowSpec(
        id=row["id"],
        timezone=row["timezone"],
        first_monday=date.fromisoformat(row["first_monday"]),
        num_weeks=row["num_weeks"],
    )


def _load_rules(conn: sqlite3.Connection, show_id: int) -> list[SlotRule]:
    rows = conn.execute(
        "SELECT valid_from_week, weekday, hour, minute "
        "FROM slot_rules WHERE show_id = ? ORDER BY valid_from_week",
        (show_id,),
    ).fetchall()
    return [SlotRule(r["valid_from_week"], r["weekday"], r["hour"], r["minute"])
            for r in rows]


def _load_overrides(conn: sqlite3.Connection, show_id: int) -> dict[int, EpisodeOverride]:
    from .scheduling import parse_iso_utc

    rows = conn.execute(
        "SELECT episode_no, action, air_utc FROM episode_overrides "
        "WHERE show_id = ?",
        (show_id,),
    ).fetchall()
    return {
        r["episode_no"]: EpisodeOverride(
            action=r["action"],
            air_utc=parse_iso_utc(r["air_utc"]) if r["air_utc"] else None,
        )
        for r in rows
    }


def _stored(episode) -> StoredEpisode:  # ResolvedEpisode -> DB tuple
    return (
        episode.status,
        to_iso_z(episode.air_utc) if episode.air_utc else None,
        episode.local_date.isoformat() if episode.local_date else None,
    )


def _load_episode_rows(
    conn: sqlite3.Connection, show_id: int, first: int, last: int,
) -> dict[int, StoredEpisode]:
    rows = conn.execute(
        "SELECT episode_no, status, air_utc, local_date FROM episodes "
        "WHERE show_id = ? AND episode_no BETWEEN ? AND ?",
        (show_id, first, last),
    ).fetchall()
    return {
        r["episode_no"]: (r["status"], r["air_utc"], r["local_date"])
        for r in rows
    }


def _detect_collisions(
    conn: sqlite3.Connection,
    show_id: int,
    new_rows: dict[int, StoredEpisode],
    first: int,
    last: int | None,
) -> list[dict]:
    """Find every on-air instant that is not unique after this edit.

    ``new_rows`` are the *prospective* values for episodes ``first..last``
    (``last=None`` means no upper bound).  Comparison is against the whole
    visible schedule: the show's own unchanged or individually rescheduled
    rows outside that range, and every other show.
    Returns every participant of each clashing instant.
    """
    show_name = _show_name(conn, show_id)
    participants: dict[str, list[dict]] = {}

    def add(instant: str, ref_show: int, ref_name: str,
            episode_no: int, status: str) -> None:
        participants.setdefault(instant, []).append({
            "show_id": ref_show,
            "show_name": ref_name,
            "episode_no": episode_no,
            "status": status,
            "air_utc": instant,
        })

    for episode_no, (status, instant, _) in new_rows.items():
        if instant is not None:
            add(instant, show_id, show_name, episode_no, status)

    instants = sorted(participants)
    if not instants:
        return []
    # Stored on-air rows are unique per instant (partial unique index) and the
    # range being replaced is excluded; anything found here is a real clash.
    # Chunk the IN list to stay well below SQLite's bound-variable limit for
    # long-running shows.
    for offset in range(0, len(instants), 500):
        chunk = instants[offset:offset + 500]
        placeholders = ",".join("?" for _ in chunk)
        for row in conn.execute(
            f"SELECT e.show_id, s.name AS show_name, e.episode_no, e.status, e.air_utc "
            f"FROM episodes e JOIN shows s ON s.id = e.show_id "
            f"WHERE e.air_utc IN ({placeholders}) "
            f"AND NOT (e.show_id = ? AND e.episode_no >= ? "
            f"         AND (? IS NULL OR e.episode_no <= ?))",
            (*chunk, show_id, first, last, last),
        ).fetchall():
            add(row["air_utc"], row["show_id"], row["show_name"],
                row["episode_no"], row["status"])

    return [row for instant in instants
            if len(participants[instant]) > 1
            for row in participants[instant]]


def _show_name(conn: sqlite3.Connection, show_id: int) -> str:
    row = conn.execute("SELECT name FROM shows WHERE id = ?", (show_id,)).fetchone()
    return row["name"] if row is not None else str(show_id)


def rebuild_episodes(conn: sqlite3.Connection, show_id: int) -> None:
    """Re-materialise a show's episodes and detect same-instant collisions.

    Runs inside the caller's open transaction.  Any IntegrityError or
    pre-detected conflict rolls the whole transaction back, leaving the old
    materialised table in place.
    """
    show = _load_show(conn, show_id)
    rules = _load_rules(conn, show_id)
    overrides = _load_overrides(conn, show_id)
    target = {e.episode_no: _stored(e)
              for e in build_episodes(show, rules, overrides)}
    _validate(conn, show_id, target, 1, show.num_weeks)
    conn.execute("DELETE FROM episodes WHERE show_id = ?", (show_id,))
    _insert(conn, show_id, target)


def recompute_from_rule(
    conn: sqlite3.Connection, show_id: int, valid_from_week: int,
) -> int:
    """Recompute just the weeks governed by the rule starting ``valid_from_week``.

    The affected range starts at that week and ends right before the next rule
    boundary (a later rule re-establishes its own slot), capped at the show's
    last week.  Earlier weeks are never expanded.  Returns changed row count.
    """
    last = episode_end_week(conn, show_id, valid_from_week)
    return rebuild_episodes_from(conn, show_id, valid_from_week, last)


def _insert(conn: sqlite3.Connection, show_id: int,
            rows: dict[int, StoredEpisode]) -> None:
    conn.executemany(
        "INSERT INTO episodes (show_id, episode_no, status, air_utc, local_date) "
        "VALUES (?, ?, ?, ?, ?)",
        [(show_id, episode_no, *stored)
         for episode_no, stored in sorted(rows.items())],
    )


def _validate(conn: sqlite3.Connection, show_id: int,
              new_rows: dict[int, StoredEpisode], first: int,
              last: int | None) -> None:
    """Raise :class:`CollisionError` if the prospective rows clash with anything.

    Covers duplicates inside ``new_rows`` and collisions with any stored
    on-air row outside ``[first, last]`` -- the same show's untouched or
    individually rescheduled episodes, and every other show.
    """
    conflicts = _detect_collisions(conn, show_id, new_rows, first, last)
    if conflicts:
        raise CollisionError(conflicts)


def rebuild_episodes_from(
    conn: sqlite3.Connection,
    show_id: int,
    first_episode: int,
    last_episode: int | None = None,
) -> int:
    """Recompute only ``first_episode..last_episode`` and write changed rows.

    Semantics do not depend on which weeks are recomputed: the result is the
    same as a full rebuild, only cheaper.  ``last_episode`` defaults to the
    show's final week.  Returns the number of episode rows actually changed
    (0 is common when a rule boundary keeps the same slot).
    """
    show = _load_show(conn, show_id)
    first = max(1, first_episode)
    last = show.num_weeks if last_episode is None else min(show.num_weeks, last_episode)
    if first > show.num_weeks or first > last:
        return 0

    rules = _load_rules(conn, show_id)
    overrides = _load_overrides(conn, show_id)
    episodes = build_episodes_range(show, rules, overrides, first, last)
    target = {e.episode_no: _stored(e) for e in episodes}

    _validate(conn, show_id, target, first, last)
    current = _load_episode_rows(conn, show_id, first, last)

    changed = {
        episode_no: stored
        for episode_no, stored in target.items()
        if current.get(episode_no) != stored
    }
    if changed:
        conn.executemany(
            "DELETE FROM episodes WHERE show_id = ? AND episode_no = ?",
            [(show_id, episode_no) for episode_no in changed],
        )
        _insert(conn, show_id, changed)
    return len(changed)


def episode_end_week(
    conn: sqlite3.Connection, show_id: int, valid_from_week: int,
) -> int | None:
    """Inclusive last week affected by the rule at ``valid_from_week``.

    ``None`` when the rule runs past the show's final week, so callers can
    clamp to the end after loading the show.  Exposed for tests and callers
    that need the recompute window without expanding it.
    """
    boundary = next_rule_start(_load_rules(conn, show_id), valid_from_week)
    if boundary is None:
        return None
    return boundary - 1
