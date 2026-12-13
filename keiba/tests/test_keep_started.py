"""発走後の作り直しで買い目を差し替えない（2026-12-13）。"""
import json
from datetime import datetime, timedelta, timezone

from keiba.predict import keep_started

JST = timezone(timedelta(hours=9))


def _race(rid, post, bets):
    return {"race_id": rid, "post_time": post, "confidence": "○",
            "bets": bets, "spend": 100 * len(bets)}


def _payload(races, provisional=False):
    return {"date": "2026-12-13", "provisional": provisional, "races": races,
            "summary": {"races": len(races)}}


def test_started_race_keeps_previous_bets(tmp_path):
    old = _payload([_race("A", "09:40", ["x"]), _race("B", "15:20", ["y"])])
    (tmp_path / "2026-12-13.json").write_text(json.dumps(old), encoding="utf-8")
    new = _payload([_race("A", "09:40", ["p", "q"]), _race("B", "15:20", ["z"])])
    kept = keep_started(new, tmp_path, now=datetime(2026, 12, 13, 9, 45, tzinfo=JST))
    assert kept == 1
    assert new["races"][0]["bets"] == ["x"]
    assert new["races"][1]["bets"] == ["z"]
    assert new["summary"]["spend"] == 200


def test_provisional_previous_is_replaced(tmp_path):
    old = _payload([_race("A", "09:40", [])], provisional=True)
    (tmp_path / "2026-12-13.json").write_text(json.dumps(old), encoding="utf-8")
    new = _payload([_race("A", "09:40", ["p"])])
    assert keep_started(new, tmp_path, now=datetime(2026, 12, 13, 12, 0, tzinfo=JST)) == 0
    assert new["races"][0]["bets"] == ["p"]
