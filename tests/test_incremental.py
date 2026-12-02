"""Incremental slot editing: bounded recomputation, rule boundaries, collisions.

These tests pin down the optimisation contract of ``PUT /shows/{id}/slot``:

* only weeks from ``valid_from_week`` up to (but excluding) the next rule
  boundary are recomputed -- earlier weeks and later rules are untouched;
* only episode rows whose resolved result actually changes are rewritten;
* a rule is persisted even when its values equal the previous rule, so that
  week remains a boundary for later edits;
* collision detection still sees the whole schedule, including this show's
  individually rescheduled episodes and other shows outside the range;
* clearing an override falls back to the rule in force during that episode's
  week.
"""

from __future__ import annotations

import os
import re

import pytest

RADIO_DB_PATH = "/tmp/radio_incremental_test.db"
os.environ.setdefault("RADIO_DB_PATH", RADIO_DB_PATH)
os.environ["RADIO_SEED"] = "0"

from fastapi.testclient import TestClient

from radio import db
from radio.main import app

WEEK_RE = re.compile(r"^INSERT INTO episodes .*VALUES \((\d+), (\d+),")


@pytest.fixture()
def ctx(tmp_path, monkeypatch):
    path = str(tmp_path / "inc.db")
    monkeypatch.setenv("RADIO_DB_PATH", path)
    db.DEFAULT_DB_PATH = path
    db.init_db(path)
    with TestClient(app) as client:
        yield client, path


def _create(client, name="Show", tz="UTC", first="2026-01-07", weeks=52,
            weekday="monday", hour=10, minute=0) -> dict:
    resp = client.post("/shows", json={
        "name": name, "timezone": tz, "first_week_start": first,
        "num_weeks": weeks, "weekday": weekday, "hour": hour, "minute": minute,
    })
    assert resp.status_code == 201, resp.text
    return resp.json()


def _slot(client, show_id, week, weekday="monday", hour=10, minute=0):
    return client.put(f"/shows/{show_id}/slot", json={
        "valid_from_week": week, "weekday": weekday,
        "hour": hour, "minute": minute,
    })


def _episode(client, show_id, no: int) -> dict:
    return client.get(f"/shows/{show_id}/episodes").json()[no - 1]


def _episodes(client, show_id) -> list[dict]:
    return client.get(f"/shows/{show_id}/episodes").json()


# --------------------------------------------------------------------------- #
# Recompute scope
# --------------------------------------------------------------------------- #

def test_slot_change_recomputes_only_from_week_until_next_rule(ctx, monkeypatch):
    client, _ = ctx
    show = _create(client, weeks=52)
    # A later rule at week 40 (created by a first edit).
    assert _slot(client, show["id"], 40, "saturday", 21, 0).status_code == 200

    calls: list[tuple[int, int | None]] = []
    real = db.build_episodes_range

    def spy(spec, rules, overrides, first, last):
        calls.append((first, last))
        return real(spec, rules, overrides, first, last)

    monkeypatch.setattr(db, "build_episodes_range", spy)
    resp = _slot(client, show["id"], 10, "friday", 8, 0)
    assert resp.status_code == 200, resp.text

    # Weeks 1..9 (earlier) and 40..52 (governed by the later rule) are not
    # even expanded; the recompute stops just before the week-40 boundary.
    assert calls == [(10, 39)]


def test_slot_change_without_following_rule_runs_to_show_end(ctx, monkeypatch):
    client, _ = ctx
    show = _create(client, weeks=52)

    calls: list[tuple[int, int | None]] = []
    real = db.build_episodes_range
    monkeypatch.setattr(db, "build_episodes_range",
                        lambda s, r, o, first, last: (
                            calls.append((first, last)) or real(s, r, o, first, last)))

    assert _slot(client, show["id"], 30, "friday", 8, 0).status_code == 200
    assert calls == [(30, 52)]


def test_slot_change_beyond_show_end_is_stored_without_episode_writes(ctx, monkeypatch):
    client, _ = ctx
    show = _create(client, weeks=10)

    calls = []
    real = db.build_episodes_range
    monkeypatch.setattr(db, "build_episodes_range",
                        lambda s, r, o, first, last: (
                            calls.append((first, last)) or real(s, r, o, first, last)))

    assert _slot(client, show["id"], 20, "friday", 8, 0).status_code == 200
    assert calls == []          # nothing in 20..10 to compute
    rules = client.get(f"/shows/{show['id']}/slot-rules").json()
    assert rules[-1] == {"valid_from_week": 20, "weekday": 5, "hour": 8, "minute": 0}


def test_slot_change_writes_only_changed_episode_rows(ctx):
    """A full recompute would rewrite all 52 rows; we only touch weeks 10..39."""
    client, path = ctx
    show = _create(client, weeks=52)
    assert _slot(client, show["id"], 40, "saturday", 21, 0).status_code == 200

    written: list[int] = []
    conn = db.connect(path)
    conn.set_trace_callback(lambda sql: written.extend(
        int(m.group(2)) for m in [WEEK_RE.match(sql)] if m))
    try:
        with db.write_tx(conn):
            conn.execute(
                "INSERT INTO slot_rules (show_id, valid_from_week, weekday, hour, minute) "
                "VALUES (?, 10, 5, 8, 0)", (show["id"],))
            changed = db.recompute_from_rule(conn, show["id"], 10)
    finally:
        conn.close()

    assert changed == 30
    assert sorted(written) == list(range(10, 40))   # only the affected weeks


# --------------------------------------------------------------------------- #
# Same-value rules still create a boundary
# --------------------------------------------------------------------------- #

def test_identical_slot_values_still_save_the_boundary(ctx):
    client, _ = ctx
    show = _create(client, weeks=52)

    resp = _slot(client, show["id"], 10, "monday", 10, 0)   # identical
    assert resp.status_code == 200, resp.text
    rules = client.get(f"/shows/{show['id']}/slot-rules").json()
    assert rules == [
        {"valid_from_week": 1, "weekday": 1, "hour": 10, "minute": 0},
        {"valid_from_week": 10, "weekday": 1, "hour": 10, "minute": 0},
    ]

    # Editing before the boundary must not leak past it: week 10 keeps the
    # identical rule that was explicitly saved.
    before_week10 = _episode(client, show["id"], 10)
    assert _slot(client, show["id"], 5, "friday", 8, 0).status_code == 200
    rule_rows = client.get(f"/shows/{show['id']}/slot-rules").json()
    assert rule_rows == [
        {"valid_from_week": 1, "weekday": 1, "hour": 10, "minute": 0},
        {"valid_from_week": 5, "weekday": 5, "hour": 8, "minute": 0},
        {"valid_from_week": 10, "weekday": 1, "hour": 10, "minute": 0},
    ]

    assert _episode(client, show["id"], 9)["local_date"] == "2026-03-06"  # Fri of week 9
    assert _episode(client, show["id"], 10) == before_week10               # boundary holds
    assert _episode(client, show["id"], 4)["local_date"] == "2026-01-26"   # Mon, before week 5


def test_editing_at_an_identical_boundary_changes_from_there_on(ctx):
    client, _ = ctx
    show = _create(client, weeks=52)
    assert _slot(client, show["id"], 10, "monday", 10, 0).status_code == 200
    week9_before = _episode(client, show["id"], 9)

    assert _slot(client, show["id"], 10, "saturday", 21, 0).status_code == 200

    assert _episode(client, show["id"], 9) == week9_before
    assert _episode(client, show["id"], 10)["local_date"] == "2026-03-14"  # Sat
    assert _episode(client, show["id"], 52)["local_date"] == "2027-01-02"


def test_override_clear_restores_rule_in_force_for_that_week(ctx):
    client, _ = ctx
    show = _create(client, weeks=52)
    assert _slot(client, show["id"], 10, "saturday", 21, 0).status_code == 200

    resp = client.put(f"/shows/{show['id']}/episodes/12", json={
        "action": "reschedule", "air_utc": "2026-04-01T12:00:00Z",
    })
    assert resp.status_code == 200
    assert _episode(client, show["id"], 12)["status"] == "rescheduled"

    cleared = client.put(f"/shows/{show['id']}/episodes/12", json={"action": "clear"})
    assert cleared.status_code == 200
    assert cleared.json()["status"] == "scheduled"
    # Week 12 now follows the week-10 rule (Saturday 21:00 local), not the
    # original Monday slot.
    assert cleared.json()["local_date"] == "2026-03-28"
    assert cleared.json()["air_utc"].startswith("2026-03-28T21:00:00")


# --------------------------------------------------------------------------- #
# Collisions outside the recomputed range
# --------------------------------------------------------------------------- #

def test_collision_with_own_rescheduled_episode_outside_range(ctx):
    client, _ = ctx
    show = _create(client, weeks=52)        # Mondays 10:00 UTC
    # Episode 10 is pinned far outside weeks 20..52 to Monday 2026-07-06 11:00Z.
    resp = client.put(f"/shows/{show['id']}/episodes/10", json={
        "action": "reschedule", "air_utc": "2026-07-06T11:00:00Z",
    })
    assert resp.status_code == 200, resp.text
    before = _episodes(client, show["id"])

    # Week 27 airs Monday 2026-07-06.  Moving the slot from week 20 to 11:00
    # makes episode 27 land on episode 10's pinned instant -> whole edit rejected.
    clash = _slot(client, show["id"], 20, "monday", 11, 0)
    assert clash.status_code == 409, clash.text
    detail = clash.json()["detail"]
    assert detail["error"] == "collision"

    pair = next(p for p in detail["pairs"] if p["air_utc"] == "2026-07-06T11:00:00Z")
    assert {pair["a"]["episode_no"], pair["b"]["episode_no"]} == {10, 27}
    for side in ("a", "b"):
        assert pair[side]["show_id"] == show["id"]
        assert pair[side]["show_name"] == "Show"
        # The clashing pair is fully described: show, episode number, instant.
        assert {"show_id", "show_name", "episode_no", "status", "air_utc"} <= pair[side].keys()

    # Nothing was committed: rules and every episode row are unchanged.
    rules = client.get(f"/shows/{show['id']}/slot-rules").json()
    assert rules == [{"valid_from_week": 1, "weekday": 1, "hour": 10, "minute": 0}]
    assert _episodes(client, show["id"]) == before


def test_collision_with_other_show_reports_both_shows_week_and_instant(ctx):
    client, _ = ctx
    _create(client, name="A", hour=10)
    b = _create(client, name="B", hour=12)

    before_b = _episodes(client, b["id"])
    clash = _slot(client, b["id"], 1, "monday", 10, 0)
    assert clash.status_code == 409
    pair = clash.json()["detail"]["pairs"][0]
    assert pair["air_utc"] == "2026-01-05T10:00:00Z"
    assert {pair["a"]["show_name"], pair["b"]["show_name"]} == {"A", "B"}
    assert sorted([pair["a"]["episode_no"], pair["b"]["episode_no"]]) == [1, 1]
    assert _episodes(client, b["id"]) == before_b


def test_no_false_collision_when_slot_values_do_not_change(ctx):
    """Re-saving an identical rule must not trip over the schedule itself."""
    client, _ = ctx
    show = _create(client, weeks=52)
    assert _slot(client, show["id"], 10, "monday", 10, 0).status_code == 200
    assert _slot(client, show["id"], 10, "monday", 10, 0).status_code == 200
