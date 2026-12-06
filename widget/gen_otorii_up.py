#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大鳥居駅（京急空港線・上り）の「次の電車」JSON生成スクリプト。

前提:
  - ODPT 公共交通オープンデータ「チャレンジ」API のキーが必要。
    環境変数 ODPT_CHALLENGE_KEY に設定すること（GitHub Actions では
    リポジトリ Secret `ODPT_CHALLENGE_KEY` から渡す）。
  - このスクリプトは keiba-board リポジトリの widget/ フォルダに配置される
    想定。GitHub Actions が5分ごとに実行し、同じフォルダの otorii-up.json
    を更新してコミットする。Even アプリはその raw URL から JSON を読む。
  - キーが無い場合・APIエラー時は exit 1 で終了し、ファイルは書かない
    （前回生成した JSON がそのまま残る設計）。

使い方:
  ODPT_CHALLENGE_KEY=<key> python3 gen_otorii_up.py

Python 標準ライブラリのみ使用（urllib）。
"""

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

API_BASE = "https://api-challenge.odpt.org/api/v4"
JST = timezone(timedelta(hours=9))

# 日本の祝日（2026〜2027年分。振替休日・国民の休日を含む）
HOLIDAYS = {
    "2026-01-01", "2026-01-12", "2026-02-11", "2026-02-23", "2026-03-20",
    "2026-04-29", "2026-05-03", "2026-05-04", "2026-05-05", "2026-05-06",
    "2026-07-20", "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23",
    "2026-10-12", "2026-11-03", "2026-11-23",
    "2027-01-01", "2027-01-11", "2027-02-11", "2027-02-23", "2027-03-21",
    "2027-03-22", "2027-04-29", "2027-05-03", "2027-05-04", "2027-05-05",
    "2027-07-19", "2027-08-11", "2027-09-20", "2027-09-23", "2027-10-11",
    "2027-11-03", "2027-11-23",
}

# 運行日クラス → ODPTカレンダー候補（先頭ほど優先）
CALENDAR_CANDIDATES = {
    "weekday": ["Weekday"],
    "saturday": ["Saturday", "SaturdayHoliday", "Holiday"],
    "sunday_holiday": ["Holiday", "SaturdayHoliday", "Sunday"],
}

# 運行日クラス → フッター表示
CLASS_LABEL = {
    "weekday": "平日",
    "saturday": "土曜",
    "sunday_holiday": "休日",
}

WEEKDAY_JA = ["月", "火", "水", "木", "金", "土", "日"]

HEADER = "大鳥居 上り 京急空港線"
ENDED_TEXT = "本日の上りは終了"

MAX_TRAINS = 7       # trainsWide に入れる最大件数
CARD_TRAINS = 4      # trains（カード表示）に入れる件数
DEST_MAX_CHARS = 8   # 行き先名の最大文字数


# ---------------------------------------------------------------------------
# 時刻まわり
# ---------------------------------------------------------------------------

def service_now():
    """現在時刻を (運行日 date, サービス分) で返す。

    鉄道運行日: 0:00–2:59 は前日扱い。サービス分は「運行日の 0:00 を 0 と
    した分」で、時<3 なら +24 時間して計算する（例: 25:30 = 1530）。
    """
    now = datetime.now(JST)
    if now.hour < 3:
        service_date = (now - timedelta(days=1)).date()
        hour = now.hour + 24
    else:
        service_date = now.date()
        hour = now.hour
    return now, service_date, hour * 60 + now.minute


def day_class(service_date):
    """運行日のクラスを返す: 'weekday' / 'saturday' / 'sunday_holiday'。"""
    if service_date.isoformat() in HOLIDAYS or service_date.weekday() == 6:
        return "sunday_holiday"
    if service_date.weekday() == 5:
        return "saturday"
    return "weekday"


def parse_hhmm_to_service_minutes(hhmm):
    """'HH:MM' をサービス分に変換する。HH は 24 以上もあり得る。"""
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def format_service_minutes(minutes):
    """サービス分を 'HH:MM' 表記に戻す（24時以降はそのまま 25:xx 等）。"""
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------------------------------------------------------------------------
# ODPT API
# ---------------------------------------------------------------------------

def api_get(key, path, params):
    """ODPT API へ GET し、JSON（リスト）を返す。失敗時は例外。"""
    query = dict(params)
    query["acl:consumerKey"] = key
    url = f"{API_BASE}/{path}?" + urllib.parse.urlencode(query)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.loads(res.read().decode("utf-8"))


def station_name(record):
    """駅レコードから日本語駅名を取り出す。"""
    title = record.get("odpt:stationTitle") or {}
    return title.get("ja") or record.get("dc:title") or ""


def fallback_name_from_id(same_as):
    """名前解決できない ID の代用: 末尾のローマ字部分を返す。"""
    tail = same_as.rsplit(".", 1)[-1].rsplit(":", 1)[-1]
    return tail


def resolve_station_names(key, station_ids):
    """駅IDの集合 → {駅ID: 駅名} を一括取得する。"""
    names = {}
    ids = sorted(station_ids)
    if not ids:
        return names
    records = api_get(key, "odpt:Station", {"owl:sameAs": ",".join(ids)})
    for rec in records:
        sid = rec.get("owl:sameAs")
        if sid:
            names[sid] = station_name(rec) or fallback_name_from_id(sid)
    for sid in ids:
        names.setdefault(sid, fallback_name_from_id(sid))
    return names


def resolve_train_types(key):
    """京急の種別ID → {種別ID: 日本語種別名} を取得する。"""
    types = {}
    records = api_get(key, "odpt:TrainType", {"odpt:operator": "odpt.Operator:Keikyu"})
    for rec in records:
        tid = rec.get("owl:sameAs")
        title = rec.get("odpt:trainTypeTitle") or {}
        name = title.get("ja") or rec.get("dc:title")
        if tid and name:
            types[tid] = name
    return types


# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------

def find_otorii_station(key):
    """大鳥居駅（京急空港線）の駅IDを返す。"""
    records = api_get(key, "odpt:Station", {"dc:title": "大鳥居"})
    if not records:
        raise RuntimeError("大鳥居駅が見つかりません")
    for rec in records:
        if "Keikyu.Airport" in (rec.get("odpt:railway") or ""):
            return rec["owl:sameAs"]
    # 京急空港線が無ければ dc:title 一致の先頭
    return records[0]["owl:sameAs"]


def select_timetable(timetables, candidates):
    """カレンダー候補の優先順で時刻表レコードを選ぶ。"""
    def cal_tail(rec):
        return (rec.get("odpt:calendar") or "").rsplit(":", 1)[-1]

    for cand in candidates:
        for rec in timetables:
            if cal_tail(rec) == cand:
                return rec
    # 候補に一致するものが無ければ先頭を返す
    return timetables[0] if timetables else None


def pick_up_direction(timetables, key):
    """方面グループのうち「上り」（羽田空港方面でない側）を返す。

    'odpt:railDirection' でグループ化し、グループ内の行き先駅名に
    「羽田」を含まないエントリが多いグループを上りとする
    （下りは全便が羽田空港行きになるため）。
    """
    groups = {}
    for rec in timetables:
        direction = rec.get("odpt:railDirection") or ""
        groups.setdefault(direction, []).append(rec)
    if len(groups) <= 1:
        return timetables

    # 全グループの行き先IDを集めて駅名を解決する
    dest_ids = set()
    for recs in groups.values():
        for rec in recs:
            for entry in rec.get("odpt:stationTimetableObject") or []:
                for did in entry.get("odpt:destinationStation") or []:
                    dest_ids.add(did)
    names = resolve_station_names(key, dest_ids)

    def non_haneda_count(recs):
        count = 0
        for rec in recs:
            for entry in rec.get("odpt:stationTimetableObject") or []:
                dests = entry.get("odpt:destinationStation") or []
                if dests and "羽田" not in names.get(dests[0], ""):
                    count += 1
        return count

    best_direction = max(groups, key=lambda d: non_haneda_count(groups[d]))
    return groups[best_direction]


def build_lines(key, timetable, now_service_minutes):
    """時刻表レコードから「次の電車」の表示行リストを作る。"""
    entries = []
    dest_ids = set()
    for entry in timetable.get("odpt:stationTimetableObject") or []:
        dep = entry.get("odpt:departureTime")
        if not dep:
            continue
        try:
            minutes = parse_hhmm_to_service_minutes(dep)
        except (ValueError, AttributeError):
            continue
        if minutes < now_service_minutes:
            continue
        entries.append((minutes, entry))
        for did in entry.get("odpt:destinationStation") or []:
            dest_ids.add(did)
    entries.sort(key=lambda x: x[0])
    entries = entries[:MAX_TRAINS]
    if not entries:
        return []

    names = resolve_station_names(key, dest_ids)
    try:
        train_types = resolve_train_types(key)
    except Exception:
        train_types = {}

    lines = []
    for minutes, entry in entries:
        dests = entry.get("odpt:destinationStation") or []
        dest_name = ""
        if dests:
            dest_name = names.get(dests[0], fallback_name_from_id(dests[0]))
            dest_name = dest_name[:DEST_MAX_CHARS]
        type_name = ""
        type_id = entry.get("odpt:trainType")
        if type_id:
            type_name = train_types.get(type_id, "")
        parts = [format_service_minutes(minutes)]
        if type_name:
            parts.append(type_name)
        if dest_name:
            parts.append(dest_name)
        lines.append(" ".join(parts))
    return lines


def main():
    key = os.environ.get("ODPT_CHALLENGE_KEY", "").strip()
    if not key:
        print("ODPT_CHALLENGE_KEY が未設定です", file=sys.stderr)
        return 1

    try:
        now, service_date, now_service_minutes = service_now()
        cls = day_class(service_date)

        station_id = find_otorii_station(key)
        all_timetables = api_get(
            key, "odpt:StationTimetable", {"odpt:station": station_id}
        )
        airport_tts = [
            rec for rec in all_timetables
            if "Keikyu.Airport" in (rec.get("odpt:railway") or "")
        ]
        if not airport_tts:
            raise RuntimeError("京急空港線の時刻表が見つかりません")

        up_tts = pick_up_direction(airport_tts, key)
        timetable = select_timetable(up_tts, CALENDAR_CANDIDATES[cls])
        if timetable is None:
            raise RuntimeError("対象の時刻表が見つかりません")

        lines = build_lines(key, timetable, now_service_minutes)
    except Exception as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    if lines:
        trains = "\n".join(lines[:CARD_TRAINS])
        trains_wide = "\n".join(lines)
    else:
        trains = ENDED_TEXT
        trains_wide = ENDED_TEXT

    footer = (
        f"{service_date.month}/{service_date.day}"
        f"({WEEKDAY_JA[service_date.weekday()]}) "
        f"{now.hour:02d}:{now.minute:02d}更新 {CLASS_LABEL[cls]}ダイヤ"
    )

    data = {
        "header": HEADER,
        "trains": trains,
        "trainsWide": trains_wide,
        "footer": footer,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "otorii-up.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"書き出しました: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
