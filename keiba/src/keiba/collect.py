"""開催日まわりの日常収集。

バックフィルとの違いは「まだ結果が出ていないレース」を扱うこと。予想には
発走前の出馬表が要るが、そこが取れるかどうかは経路ごとに事情が違う。

  db.netkeiba.com/race/{race_id}/
      過去のレースはサーバーレンダリングで確実に取れる（検証済み）。
      発走前にどこまで見えるかは未検証。結果テーブルの列構成が違えば
      パースに失敗するので、そのときは警告を出して次へ進む。

  www.jra.go.jp（JRA公式）
      robots.txt が全面許可で、規約上いちばん安全な経路。ただし出馬表は
      木曜公開のため、週明けには開催選択ページに開催リンクが存在しない。
      実経路の確定は木曜以降のプローブ待ち（sources/jra.py 参照）。

したがって現状は db.netkeiba を主経路とし、取れなかったレースは記録に残して
飛ばす。黙って空の予想を出すより、取れていないことが分かるほうがよい。
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from collections import defaultdict

from keiba import features
from keiba.models import RaceCard, TrainerComment
from keiba.sources import jra, netkeiba, nk_card
from keiba.sources.http import Fetcher, FetchError
from keiba.store import read_jsonl, write_jsonl

JST = timezone(timedelta(hours=9))

log = logging.getLogger(__name__)

LIST_URL = "https://db.netkeiba.com/race/list/{stamp}/"
RACE_URL = "https://db.netkeiba.com/race/{race_id}/"


def collect_day(
    fetcher: Fetcher,
    day: date,
    out_dir: Path,
    *,
    results_only: bool = False,
    refresh: bool = True,
) -> tuple[int, int]:
    """1日ぶんのレースを取り、raw/YYYY/YYYY-MM-DD.jsonl.gz に書く。

    results_only=True なら結果の入っているレースだけを残す（回顧用）。
    refresh=True なら既存ファイルがあっても取り直す。当日は馬場状態・取消・
    馬体重が更新されるので、予想前には取り直す必要がある。
    """
    stamp = day.strftime("%Y%m%d")
    out_path = out_dir / str(day.year) / f"{day.isoformat()}.jsonl.gz"

    existing: dict[str, RaceCard] = {}
    if out_path.exists():
        if not refresh:
            return 0, 0
        existing = {c.race.race_id: c for c in read_jsonl(out_path)}

    try:
        html = fetcher.fetch(LIST_URL.format(stamp=stamp), force=refresh)
    except FetchError as exc:
        log.warning("%s の一覧を取得できない: %s", stamp, exc)
        return 0, 0

    race_ids = netkeiba.parse_race_list(html, jra_only=True)
    if not race_ids:
        log.info("%s: 中央の開催なし", day)
        return 0, 0

    kept, failed = 0, 0
    for race_id in race_ids:
        try:
            page = fetcher.fetch(RACE_URL.format(race_id=race_id), force=refresh)
            card = netkeiba.parse_race_page(page, race_id)
        except (FetchError, ValueError) as exc:
            # 発走前は結果テーブルの列構成が違う可能性がある。落とさず記録する
            log.warning("取得・解析できない %s: %s", race_id, exc)
            failed += 1
            continue

        if card.race.race_date != day:
            continue
        if results_only and not card.results:
            continue

        existing[race_id] = card
        kept += 1

    if existing:
        write_jsonl(existing.values(), out_path)
        log.info(
            "%s: %d レース（新規・更新 %d / 失敗 %d）→ %s",
            day, len(existing), kept, failed, out_path.name,
        )
    return kept, failed


# JRA公式の出馬表には無いが、別経路で集めて raw に載せているもの。
# ここに挙げたものは、出馬表を取り直しても捨てない。
def _score_comments(rows: list[TrainerComment]) -> list[TrainerComment]:
    """本文をその場で数に落として、本文は捨てる。

    ## なぜ収集の時点で落とすか

    本文は netkeiba の有料会員向けの文章で、raw は公開リポジトリにコミット
    される。数千件・数年ぶんを載せるのは規模として別の話になる。

    学習に要るのは数（前向き・後ろ向きの語数）で、本文そのものではない。
    ボードの根拠テキストに要るのは当たった語だけなので hits で足りる。
    **後で消すのではなく、最初から持たない。** 一度コミットすると履歴に
    残るので、落とす場所は収集の出口でなければ意味がない。
    """
    from keiba import comment_features

    cfg = comment_features.load_keywords()
    positive = list(cfg.get("positive_keywords", []))
    negative = list(cfg.get("negative_keywords", []))

    out: list[TrainerComment] = []
    for row in rows:
        body = row.body or ""
        good, bad = features._keyword_sides(body, positive, negative)
        out.append(
            replace(
                row,
                positive=len(good),
                negative=len(bad),
                hits=(good if len(good) > len(bad) else bad)[:2],
                length=len(body),
                body="",
            )
        )
    return out


EXTRA_FIELDS = ("comments", "workouts", "past_runs", "results", "payouts")


def _keep_extras(old: RaceCard | None, new: RaceCard) -> RaceCard:
    """出馬表を取り直すとき、別経路で足した情報を引き継ぐ。

    ## 集めたものを次の手順が捨てていた

    collect_upcoming は race_id をキーにカードを**まるごと**差し替えていた。
    JRA公式の出馬表にはコメントも調教も無いので、当日朝に馬体重とオッズを
    取り直すたびに、金曜に付けた厩舎コメントが消えていた。

    2026-09-05/06 が実際にそうなった。収集そのものは4分7秒かけて正常に
    走り、72レースぶん取れていたのに、raw に残っていたのは0件。**取れて
    いないのではなく、取ったあとに消していた。**

    新しいカードに中身があればそちらを使い、空なら古いほうを残す。出馬表の
    取り直しで馬体重やオッズが更新されるのは正しいので、そこは差し替える。
    """
    if old is None:
        return new
    for name in EXTRA_FIELDS:
        if not getattr(new, name) and getattr(old, name):
            setattr(new, name, getattr(old, name))
    # 馬場状態と枠も同じ。結果ページや db.netkeiba で埋めた値を、発走前の
    # 出馬表（どちらも空）で消さない。
    for attr in ("going", "weather", "grade"):
        if getattr(new.race, attr) is None and getattr(old.race, attr) is not None:
            setattr(new.race, attr, getattr(old.race, attr))
    old_waku = {e.horse_id: e.waku for e in old.entries if e.waku is not None}
    for e in new.entries:
        if e.waku is None and e.umaban is not None and e.horse_id in old_waku:
            e.waku = old_waku[e.horse_id]
    return new


def collect_upcoming(
    fetcher: Fetcher, out_dir: Path, db_path: Path | None = None
) -> dict[date, int]:
    """JRA公式から、公開中の全開催ぶんの出馬表を取って日付ごとに書く。

    db.netkeiba は結果データベースなので、発走前のレースは race_id ごと
    存在しない（2026-08-06 実測）。よって発走前はこちらが唯一の経路。

    既存ファイルとは race_id 単位でマージする。当日に取り直すと馬体重や
    オッズが埋まるので、上書きされるのは正しい。

    戻り値は日付ごとのレース数。空なら「まだ公開されていない」。
    """
    cards = jra.collect_racecards(fetcher)
    from_netkeiba = False
    if not cards:
        # 2026-12-11 から JRA公式が Actions からのアクセスを 403 で拒む。
        # 取れなければ netkeiba の無料の出馬表で代える（sources/nk_card.py）。
        today = datetime.now(JST).date()
        cards = nk_card.collect_racecards(fetcher, today, db_path=db_path)
        from_netkeiba = bool(cards)
        if from_netkeiba:
            log.warning("JRA公式の出馬表が取れないので netkeiba の出馬表を使った（%dレース）", len(cards))
    if not cards:
        return {}

    # 発走前の出馬表には馬場状態が無い。「開催お知らせ」の現在の馬場状態を
    # その日のカードに入れる。無いと、モデルは学習では馬場を見ているのに
    # 本番だけ馬場が常に空になる（2026-08-08〜09-24 はそうだった）。
    try:
        going_day, going = (None, {}) if from_netkeiba else jra.current_going(fetcher)
    except (FetchError, ValueError) as exc:
        log.warning("現在の馬場状態を取れない: %s", exc)
        going_day, going = None, {}
    if going and going_day is not None:
        n = 0
        for card in cards:
            cond = going.get(card.race.venue)
            # 当日朝の発表前は前日（金曜なら金曜発表）の状態が出ている。
            # 同じ開催の3日以内なら、空よりそのほうが実態に近いので使う。
            # 当日の発表が出たあとに取り直せば、そちらで上書きされる。
            lag = (card.race.race_date - going_day).days
            if cond and 0 <= lag <= 3 and (card.race.going is None or lag == 0):
                apply_conditions(card, {"weather": cond["weather"] if lag == 0 else None,
                                        "going": cond["going"]})
                n += 1
        log.info("%s の馬場状態: %s（%d レースに反映）", going_day, going, n)

    by_day: dict[date, list[RaceCard]] = defaultdict(list)
    for card in cards:
        by_day[card.race.race_date].append(card)

    counts: dict[date, int] = {}
    for day, day_cards in sorted(by_day.items()):
        out_path = out_dir / str(day.year) / f"{day.isoformat()}.jsonl.gz"
        merged: dict[str, RaceCard] = {}
        if out_path.exists():
            merged = {c.race.race_id: c for c in read_jsonl(out_path)}
        for card in day_cards:
            merged[card.race.race_id] = _keep_extras(merged.get(card.race.race_id), card)
        write_jsonl(merged.values(), out_path)

        confirmed = sum(1 for c in day_cards if jra.post_positions_confirmed(c))
        counts[day] = len(day_cards)
        log.info(
            "%s: %d レース（枠順確定 %d）→ %s",
            day, len(day_cards), confirmed, out_path.name,
        )
        if confirmed == 0:
            log.info("  枠順は金曜確定。馬番が入るまで買い目は組めない")
    return counts


def apply_conditions(card: RaceCard, cond: dict) -> None:
    """結果ページの天候・馬場状態・枠番を出馬表へ入れる。

    発走前の出馬表には馬場状態が無く、JRA公式経由では枠も空だった。
    ここで埋めないと、過去走の「どの馬場で走ったか」「何枠だったか」が
    JRA公式に切り替えた 2026-08-08 以降すべて欠ける。
    """
    if not cond:
        return
    surface = "ダ" if card.race.surface == "ダ" else "芝"
    going = (cond.get("going") or {}).get(surface)
    if going:
        card.race.going = going
    if cond.get("weather"):
        card.race.weather = cond["weather"]
    waku = cond.get("waku") or {}
    for e in card.entries:
        if e.waku is None and e.umaban in waku:
            e.waku = waku[e.umaban]


def collect_results_from_jra(fetcher: Fetcher, day: date, out_dir: Path) -> int:
    """JRA公式から着順と払戻を取り、既存の出馬表に合流させる。

    db.netkeiba は結果データベースだが反映が遅く、開催当日の夜になっても
    着順を1件も出していなかった（2026-08-08 実測）。当日中に回顧を回すには
    こちらが要る。翌日以降は netkeiba 側でも取れるので、両方を残しておく。

    戻り値は結果を埋められたレース数。0 なら「まだ出ていない」。
    """
    out_path = out_dir / str(day.year) / f"{day.isoformat()}.jsonl.gz"
    if not out_path.exists():
        log.warning("%s の出馬表が無い。先に collect --upcoming が要る", day)
        return 0

    found = jra.collect_results(fetcher, day)
    if not found:
        return 0

    cards = {c.race.race_id: c for c in read_jsonl(out_path)}
    filled = 0
    for race_id, (results, payouts, cond) in found.items():
        card = cards.get(race_id)
        if card is None:
            log.warning("%s の出馬表が手元に無い（結果だけ取れた）", race_id)
            continue
        card.results = results
        card.payouts = payouts
        apply_conditions(card, cond)
        filled += 1

    if filled:
        write_jsonl(cards.values(), out_path)
        log.info("%s: %d レースに着順と払戻を入れた → %s", day, filled, out_path.name)
    return filled


def apply_grades(out_dir: Path, grades: dict[str, str]) -> int:
    """重賞の格を、空のままの raw に入れる。入れたレース数を返す。

    入口ページの重賞一覧は数週ぶん載っているので、過ぎた開催の欠けも
    ここで埋まる。既にある格は書き換えない。
    """
    by_day: dict[str, dict[str, str]] = defaultdict(dict)
    for race_id, grade in grades.items():
        by_day[race_id[:4]][race_id] = grade
    n = 0
    for year, wanted in by_day.items():
        for path in sorted((out_dir / year).glob("*.jsonl.gz")):
            cards = list(read_jsonl(path))
            hit = 0
            for card in cards:
                grade = wanted.get(card.race.race_id)
                if grade and card.race.grade is None:
                    card.race.grade = grade
                    hit += 1
            if hit:
                write_jsonl(cards, path)
                log.info("%s: 重賞の格を %d レースに入れた", path.name, hit)
                n += hit
    return n


def collect_range(
    fetcher: Fetcher,
    start: date,
    days_ahead: int,
    out_dir: Path,
    *,
    results_only: bool = False,
) -> tuple[int, int]:
    """start から days_ahead 日先までを収集する。

    予想では未来の開催日を、回顧では当日だけを対象にする。中央は土日中心だが
    月曜が祝日の3連休には開催があるので、曜日で決め打ちせず一覧の空振りに任せる。
    """
    total_kept = total_failed = 0
    for offset in range(days_ahead + 1):
        day = start + timedelta(days=offset)
        kept, failed = collect_day(
            fetcher, day, out_dir, results_only=results_only
        )
        total_kept += kept
        total_failed += failed
    return total_kept, total_failed


# 今週の追い切りと厩舎コメント。どちらもレース単位のページにしか無い。
OIKIRI_URL = "https://race.netkeiba.com/race/oikiri.html?race_id={race_id}"
COMMENT_URL = "https://race.netkeiba.com/race/comment.html?race_id={race_id}"


def collect_paid(
    fetcher: Fetcher,
    raw_dir: Path,
    workouts_path: Path,
    days: list[date],
    only_races: set[str] | None = None,
) -> dict[str, int]:
    """今週の追い切りと厩舎コメントを、レース単位のページから取る。

    ## 馬単位では今週ぶんが取れない

    db.netkeiba の馬別調教ページは**既に走ったレースに紐づく調教しか持たない**。
    2026-08-28 に今週の出走馬514頭を引いて 10,981本は取れたのに、直近21日の
    調教を持つ馬は93頭（18.1%）だった。最新が11日前・25日前・39日前で、どれも
    「その馬の前走の直前」。今週の追い切りは、そのレースが終わるまで出てこない。

    これは学習と本番のズレとして効いていた。過去のレースを学習するときは当該
    レースの追い切りが（走り終わっているので）入っているのに、本番はこれから
    走るレースなので同じ列が空になる。モデルの gain 上位10個のうち3つが調教で、
    それを当てにして学習して本番では空、という状態だった。

    レース単位のページには今週ぶんが載っている（実測で最新5日前）。しかも
    36リクエストで全頭ぶん揃う。馬単位の514リクエスト13分から1分弱になる。

    ## 厩舎コメントも同じページ群にある

    馬別の kyusya_comment は本文が課金の壁で伏せられていて諦めていたが、
    **それは課金前に測ったもの**だった。レース単位のこのページなら壁なしで
    全頭ぶん出る（実測で本文70〜80文字）。

    ## 過去の履歴は馬単位のままでよい

    ここで取れるのは当該レース向けの追い切りだけ。それ以前の履歴は馬別ページ
    にあるので、両方を足して初めて「直近21日に何本」が埋まる。
    """
    from keiba.backfill import _merge_workout_file
    from keiba.sources import netkeiba_auth

    # 未ログインでも netkeiba は 200 で案内ページを返す。黙って空を積まない
    netkeiba_auth.login(fetcher, required=True)

    stats = {"races": 0, "workouts": 0, "comments": 0, "failed": 0}
    records: list[dict] = []

    for day in sorted(days):
        path = raw_dir / str(day.year) / f"{day.isoformat()}.jsonl.gz"
        if not path.exists():
            log.warning("%s の出馬表が無い。先に collect --upcoming を走らせること", day)
            continue

        cards = list(read_jsonl(path))
        for card in cards:
            race_id = card.race.race_id
            # 取り直しのときは、欠けているレースだけを引く。全部引き直すと
            # 1日36レースぶんの無駄なリクエストになり、発走までの時間を
            # 食う。欠けた所だけなら数分で終わる。
            if only_races is not None and race_id not in only_races:
                continue
            stats["races"] += 1
            try:
                rows = netkeiba.parse_race_oikiri(
                    fetcher.fetch(OIKIRI_URL.format(race_id=race_id), force=True)
                )
                comments = _score_comments(
                    netkeiba.parse_race_comments(
                        fetcher.fetch(COMMENT_URL.format(race_id=race_id), force=True),
                        race_id,
                    )
                )
            except FetchError as exc:
                log.warning("%s の有料データを取れない: %s", race_id, exc)
                stats["failed"] += 1
                continue

            records.extend(w.to_dict() for w in rows)
            stats["workouts"] += len(rows)
            # コメントは出馬表と同じファイルに持つ。rebuild が comments へ
            # 流し込むので、収集経路をここに足すだけで features 側に届く。
            card.comments = comments
            stats["comments"] += len(comments)

        write_jsonl(cards, path)
        log.info("%s: %d レース", day, len(cards))

    if records:
        _merge_workout_file(records, workouts_path)

    # 「収集は成功・中身は空」を黙って通さない。ログインが切れていれば
    # 全レースで0本になるので、そこで気づけるようにする。
    if stats["races"] and not stats["workouts"]:
        raise RuntimeError(
            f"{stats['races']}レース引いて追い切りが1本も取れていない。"
            " 有料プランの状態と Secrets を確かめること"
        )
    log.info(
        "有料データ: %d レース / 追い切り %d本 / 厩舎コメント %d件（失敗 %d）",
        stats["races"], stats["workouts"], stats["comments"], stats["failed"],
    )
    return stats


def fill_grades(fetcher: Fetcher, out_dir: Path) -> int:
    """JRA公式の入口ページから重賞の格を引き、raw の空欄に入れる。"""
    return apply_grades(out_dir, jra.grade_races(fetcher))
