"""netkeiba の無料の出馬表（race.netkeiba.com/race/shutuba.html）から出馬表を作る。

## なぜ要るか

2026-12-11 から JRA公式（www.jra.go.jp/JRADB）が GitHub Actions からの
アクセスを 403 で拒むようになり、出馬表が1レースも取れなくなった。下見・
収集・予想がまとめて止まり、12/12 の予想が出なかった。

netkeiba の出馬表ページは枠・馬番・馬名・性齢・斤量・騎手・厩舎・馬体重が
サーバー側で入っている（オッズと人気は JavaScript で後から入るので、別の
API から取る）。有料会員でログインしてから取る（2026-12-12 ユーザー指示）。
ログインできないときは未ログインのまま取る（出馬表は無料でも見られる）。
ログイン後のページはコミットしない。取り出すのは出馬表の公開項目だけ。

JRA公式が取れるときはそちらを使い、取れないときだけこちらを使う。
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import unicodedata
from datetime import date, timedelta
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from keiba.models import VENUES, Entry, Race, RaceCard
from keiba.sources.http import Fetcher, FetchError

log = logging.getLogger(__name__)

LIST_URL = "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={stamp}"
CARD_URL = "https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
ODDS_URL = (
    "https://race.netkeiba.com/api/api_get_jra_odds.html"
    "?race_id={race_id}&type=1&action=init"
)
# action=update は画面を開いたあとの「更新」で、1セッション5回までの制限がある
# （"user update limit"、2026-12-13 実測）。画面を開いたときと同じ init を使う。

RACE_ID_RE = re.compile(r"race_id=(\d{12})")
HORSE_ID_RE = re.compile(r"/horse/(\d{10})")
JOCKEY_ID_RE = re.compile(r"/jockey/(?:result/recent/)?(\w+?)/?$")
TRAINER_ID_RE = re.compile(r"/trainer/(?:result/recent/)?(\w+?)/?$")
DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
GRADE_RE = re.compile(r"\((G1|G2|G3|L|J\.?G1|J\.?G2|J\.?G3)\)")
GRADES = {"G1": "GI", "G2": "GII", "G3": "GIII", "L": "L",
          "JG1": "J.GI", "JG2": "J.GII", "JG3": "J.GIII"}
CLASSES = ("新馬", "未勝利", "1勝クラス", "2勝クラス", "3勝クラス", "オープン")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip()


def _text(node: Tag | None) -> str:
    return _norm(node.get_text(" ", strip=True)) if node else ""


def _int(text: str) -> int | None:
    m = re.search(r"\d+", text or "")
    return int(m.group()) if m else None


def race_ids_on(html: str) -> list[str]:
    """レース一覧（race_list_sub）から中央の race_id を拾う。"""
    ids = sorted(set(RACE_ID_RE.findall(html)))
    return [i for i in ids if i[4:6] in VENUES]


def _race_name(raw: str) -> str:
    name = re.sub(r"\s*\((?:G\d|J\.?G\d|L|OP)\)$", "", _norm(raw))
    # JRA公式の表記（○○ステークス）に寄せる。過去走の名前と見比べるため
    return re.sub(r"S$", "ステークス", name)


def parse_shutuba(html: str, race_id: str) -> RaceCard | None:
    soup = BeautifulSoup(html, "lxml")
    rows = soup.select("tr.HorseList")
    if not rows:
        return None
    title = _norm(soup.title.get_text() if soup.title else "")
    data1 = _text(soup.select_one(".RaceData01"))
    data2 = _text(soup.select_one(".RaceData02"))

    m = DATE_RE.search(title)
    if not m:
        return None
    race_date = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    course = re.search(r"(芝|ダ|障)\S*?(\d{3,4})m", data1)
    if not course:
        return None
    surface = course.group(1)
    if "障" in data1.split("m")[0]:
        surface = "障"
    direction = re.search(r"\d+m\s*\(?\s*(右|左|直線)", data1)
    post = re.search(r"(\d{1,2}:\d{2})\s*発走", data1)
    weather = re.search(r"天候\s*:\s*(\S+)", data1)
    # 当日の発表は「馬場:良」、前日までは「予報 良」と出る（2026-12-12 実測）
    going = re.search(r"(?:馬場\s*:|予報)\s*(良|稍重|重|不良)", data1)

    meeting = re.search(r"(\d+)回\s*\S+\s*(\d+)日目", data2)
    field = re.search(r"(\d+)頭", data2)
    prize = re.search(r"本賞金\s*:\s*(\d+)", data2)
    race_class = next((c for c in CLASSES if c in data2), None)

    grade = None
    g = GRADE_RE.search(title)
    if g:
        grade = GRADES.get(g.group(1).replace(".", ""))
    if grade and race_class is None:
        race_class = "オープン"

    race = Race(
        race_id=race_id,
        race_date=race_date,
        venue=VENUES[race_id[4:6]],
        venue_code=race_id[4:6],
        kai=int(meeting.group(1)) if meeting else int(race_id[6:8]),
        nichi=int(meeting.group(2)) if meeting else int(race_id[8:10]),
        race_no=int(race_id[10:12]),
        name=_race_name(_text(soup.select_one(".RaceName"))),
        surface=surface,
        distance=int(course.group(2)),
        grade=grade,
        race_class=race_class,
        direction=direction.group(1) if direction else None,
        going=going.group(1) if going else None,
        weather=weather.group(1) if weather else None,
        field_size=int(field.group(1)) if field else None,
        post_time=post.group(1) if post else None,
        prize=int(prize.group(1)) if prize else None,
    )

    entries: list[Entry] = []
    for tr in rows:
        entry = _parse_row(tr, race_id)
        if entry is not None:
            entries.append(entry)
    if not entries:
        return None
    return RaceCard(race=race, entries=entries)


def _parse_row(tr: Tag, race_id: str) -> Entry | None:
    horse_td = tr.select_one("td.HorseInfo")
    link = horse_td.find("a", href=HORSE_ID_RE) if horse_td else None
    if link is None:
        return None
    horse_id = HORSE_ID_RE.search(link["href"]).group(1)

    waku_td = tr.find("td", class_=re.compile(r"^Waku"))
    uma_td = tr.find("td", class_=re.compile(r"^Umaban"))
    sex_age = _text(tr.select_one("td.Barei"))
    sa = re.match(r"(牡|牝|セ)(\d+)", sex_age)

    carried = None
    barei = tr.select_one("td.Barei")
    if barei is not None:
        nxt = barei.find_next_sibling("td")
        try:
            carried = float(_text(nxt))
        except ValueError:
            carried = None

    jockey_td = tr.select_one("td.Jockey")
    jockey_a = jockey_td.find("a") if jockey_td else None
    jockey_id = None
    if jockey_a is not None:
        jm = JOCKEY_ID_RE.search(jockey_a.get("href", ""))
        jockey_id = jm.group(1) if jm else None
    jockey = re.sub(r"^[▲△☆◇★]+", "", _text(jockey_td)) or None

    trainer_td = tr.select_one("td.Trainer")
    trainer_a = trainer_td.find("a") if trainer_td else None
    trainer_id = None
    if trainer_a is not None:
        tm = TRAINER_ID_RE.search(trainer_a.get("href", ""))
        trainer_id = tm.group(1) if tm else None
    trainer_text = _text(trainer_td)
    affiliation = None
    am = re.match(r"(美浦|栗東|地方|海外|外国)\s*(.*)", trainer_text)
    if am:
        affiliation, trainer_text = am.group(1), am.group(2)
        if affiliation == "海外":
            affiliation = "外国"

    body = re.search(r"(\d+)\s*\(([-+]?\d+)\)", _text(tr.select_one("td.Weight")))
    scratched = "Cancel" in " ".join(tr.get("class", [])) or "取消" in _text(tr)

    return Entry(
        race_id=race_id,
        umaban=_int(_text(uma_td)),
        horse_name=_norm(link.get_text()),
        horse_id=horse_id,
        waku=_int(_text(waku_td)),
        sex=sa.group(1) if sa else None,
        age=int(sa.group(2)) if sa else None,
        weight_carried=carried,
        jockey=jockey,
        jockey_id=jockey_id,
        trainer=trainer_text or None,
        trainer_id=trainer_id,
        affiliation=affiliation,
        body_weight=int(body.group(1)) if body else None,
        body_weight_diff=int(body.group(2)) if body else None,
        scratched=scratched,
    )


def parse_odds(payload: str) -> dict[int, tuple[float | None, int | None]]:
    """単勝オッズの API（JSON）から 馬番 → (オッズ, 人気)。形が違えば空。"""
    try:
        data = json.loads(payload)
        odds = data["data"]["odds"]["1"]
    except (ValueError, KeyError, TypeError):
        return {}
    out: dict[int, tuple[float | None, int | None]] = {}
    for umaban, row in odds.items():
        try:
            value = float(row[0])
        except (ValueError, TypeError, IndexError):
            value = None
        pop = _int(str(row[2])) if len(row) > 2 else None
        out[int(umaban)] = (value, pop)
    return out


def _full_names(db_path: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """騎手・調教師の ID → JRA公式の表記（過去の出馬表で使っていた名前）。

    netkeiba は「内田博」のように略す。乗り替わりの判定は名前で比べるので、
    略称のままだと全馬が乗り替わり扱いになる。
    """
    if db_path is None or not Path(db_path).exists():
        return {}, {}
    try:
        with sqlite3.connect(db_path) as con:
            # JRA公式の表記は姓と名の間に空白がある（「石川 裕紀人」）。netkeiba の
            # 略称（「石川裕紀」）が DB に入った後でも、空白入りのほうを選ぶ。
            jockeys = dict(con.execute(
                "SELECT jockey_id, jockey FROM entries WHERE jockey_id IS NOT NULL"
                " AND jockey IS NOT NULL ORDER BY (instr(jockey, ' ') > 0), race_id"
            ).fetchall())
            trainers = dict(con.execute(
                "SELECT trainer_id, trainer FROM entries WHERE trainer_id IS NOT NULL"
                " AND trainer IS NOT NULL ORDER BY (instr(trainer, ' ') > 0), race_id"
            ).fetchall())
    except sqlite3.Error as exc:
        log.warning("騎手名の対応を DB から引けない: %s", exc)
        return {}, {}
    return jockeys, trainers


def collect_racecards(
    fetcher: Fetcher, today: date, days: int = 7, db_path: Path | None = None
) -> list[RaceCard]:
    """今日から days 日先までの中央の出馬表を netkeiba から取る。"""
    from keiba.sources import netkeiba_auth

    try:
        if netkeiba_auth.login(fetcher):
            log.info("netkeiba に会員でログインして出馬表を取る")
    except netkeiba_auth.LoginError as exc:
        log.warning("netkeiba にログインできない（未ログインで続ける）: %s", exc)
    jockeys, trainers = _full_names(db_path)
    cards: list[RaceCard] = []
    for offset in range(days + 1):
        day = today + timedelta(days=offset)
        try:
            listing = fetcher.fetch(LIST_URL.format(stamp=day.strftime("%Y%m%d")), force=True)
        except FetchError as exc:
            log.warning("netkeiba のレース一覧を取れない %s: %s", day, exc)
            continue
        ids = race_ids_on(listing)
        if not ids:
            continue
        got = 0
        for race_id in ids:
            try:
                html = fetcher.fetch(CARD_URL.format(race_id=race_id), force=True)
            except FetchError as exc:
                log.warning("出馬表を取れない %s: %s", race_id, exc)
                continue
            card = parse_shutuba(html, race_id)
            if card is None or card.race.race_date != day:
                continue
            for e in card.entries:
                e.jockey = jockeys.get(e.jockey_id, e.jockey)
                e.trainer = trainers.get(e.trainer_id, e.trainer)
            try:
                raw_odds = fetcher.fetch(ODDS_URL.format(race_id=race_id), force=True)
                odds = parse_odds(raw_odds)
                if not odds:
                    # 公開のオッズ API の返りだけを出す（会員情報は含まない）
                    log.info("オッズなし %s: %s", race_id, raw_odds[:160])
            except FetchError as exc:
                log.warning("オッズを取れない %s: %s", race_id, exc)
                odds = {}
            for e in card.entries:
                if e.umaban in odds:
                    e.market_odds, e.market_popularity = odds[e.umaban]
            cards.append(card)
            got += 1
        log.info("netkeiba 出馬表 %s: %d/%d レース", day, got, len(ids))
    return cards
