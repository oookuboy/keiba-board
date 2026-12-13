"""コマンドライン入口。

    keiba backfill-races    --from 2023-08-01 --to 2024-07-31
    keiba backfill-pedigree --limit 6000
    keiba build             # raw/*.jsonl.gz → SQLite → sire_aptitude.json
    keiba stats

GitHub Actions からはすべてこの入口を叩く。
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import date, timedelta
from pathlib import Path

import yaml

from keiba import backfill, backtest, collect, predict, review
from keiba.sources.http import Fetcher
from keiba.store import Store, read_jsonl, rebuild

log = logging.getLogger(__name__)

RAW_DIR = Path("keiba/raw")
CONFIG_DIR = Path("keiba/config")
DB_PATH = Path("keiba/keiba.db")
PEDIGREE_PATH = RAW_DIR / "pedigree.jsonl.gz"
WORKOUT_PATH = RAW_DIR / "workouts.jsonl.gz"
WEIGHTS_PATH = CONFIG_DIR / "weights.yml"
SIRE_PATH = CONFIG_DIR / "sire_aptitude.json"
DATA_DIR = Path("keiba/data")
LESSONS_PATH = Path("keiba/LESSONS.md")


def _date(value: str) -> date:
    return date.fromisoformat(value)


def cmd_backfill_races(args: argparse.Namespace) -> int:
    fetcher = Fetcher(cache_dir=args.cache)
    if getattr(args, "refill", False):
        # 既にあるレースの、欠けた欄（馬場・枠・馬体重・着順）を埋める。
        stats = backfill.refill_races(fetcher, args.start, args.end, args.raw_dir)
        log.info(
            "埋め直し: %d日 / %d レース / %d欄 / 失敗 %d / まだ欠け %d",
            stats["days"], stats["races"], stats["filled"],
            stats["failed"], stats["still_missing"],
        )
        if stats["failed"]:
            print(f"::error::埋め直せなかったレースが {stats['failed']} 件ある")
            return 1
        if stats["still_missing"]:
            print(
                f"::warning::まだ欠けの残るレースが {stats['still_missing']} 件ある"
                "（db.netkeiba の反映待ちの可能性）"
            )
        return 0
    if getattr(args, "repair", False):
        # 既にある日の、欠けているレースだけを取り直す。
        stats = backfill.repair_races(fetcher, args.start, args.end, args.raw_dir)
        log.info(
            "取り直し: %d日 / 足した %d レース / 失敗 %d / 12R揃わない開催 %d",
            stats["days"], stats["added"], stats["failed"], stats["still_short"],
        )
        # 読めなかったレースを黙って捨てていたのが原因だったので、失敗が
        # 残るなら落として見えるようにする。
        if stats["failed"]:
            print(f"::error::取り直せなかったレースが {stats['failed']} 件ある")
            return 1
        return 0
    written, failed = backfill.collect_races(
        fetcher, args.start, args.end, args.raw_dir
    )
    log.info("レース %d件を書き出し（失敗 %d件）cache=%s", written, failed, fetcher.stats)
    return 0


def cmd_backfill_pedigree(args: argparse.Namespace) -> int:
    with Store(args.db) as store:
        rebuild(store, args.raw_dir)
        backfill.load_pedigree_file(store, args.pedigree)
        fetched = backfill.collect_pedigrees(
            Fetcher(cache_dir=args.cache),
            store,
            args.pedigree,
            args.limit,
            args.offset,
            newest_first=args.newest_first,
        )
        remaining = len(store.horse_ids_without_pedigree())
    log.info("血統 %d頭を取得。未取得の残り %d頭", fetched, remaining)
    return 0


def cmd_backfill_workouts(args: argparse.Namespace) -> int:
    """netkeiba 有料プランの調教タイムを収集する。

    認証情報が無ければ collect_workouts が落とす。未ログインでも netkeiba は
    200 で案内ページを返すので、黙って空を積ませないため。
    """
    with Store(args.db) as store:
        rebuild(store, args.raw_dir)
        backfill.load_workout_file(store, args.workouts)

        targets = None
        if args.upcoming:
            # 今週の出走馬だけを引き直す。過去の一括収集と違い、一度引いた馬も
            # 対象に入れる。調教は毎週更新されるうえ、特徴量は21日より古い
            # ものを捨てるので、8月に引いた履歴は10月には1本も残らない。
            today = date.today()
            fresh_since = today - timedelta(days=args.fresh_days)
            targets = store.horse_ids_with_stale_workouts(
                today.isoformat(), fresh_since.isoformat()
            )
            log.info(
                "今週の出走馬のうち %s 以降の調教が無い: %d頭",
                fresh_since, len(targets),
            )

        fetched = backfill.collect_workouts(
            Fetcher(cache_dir=args.cache),
            store,
            args.workouts,
            args.limit,
            args.offset,
            targets=targets,
            refresh=args.upcoming,
        )
        remaining = len(store.horse_ids_without_workouts())
    log.info("調教 %d本を取得。未取得の残り %d頭", fetched, remaining)
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    """raw から SQLite を作り直し、種牡馬適性テーブルを吐く。"""
    args.db.unlink(missing_ok=True)
    with Store(args.db) as store:
        races = rebuild(store, args.raw_dir)
        backfill.load_pedigree_file(store, args.pedigree)
        backfill.load_workout_file(store, args.workouts)
        updated = store.apply_pedigree()
        counts = store.counts()

        table = store.sire_aptitude(min_runs=args.min_sire_runs)
        args.config_dir.mkdir(parents=True, exist_ok=True)
        out = args.config_dir / "sire_aptitude.json"
        out.write_text(
            json.dumps(table, ensure_ascii=False, indent=1, sort_keys=True),
            encoding="utf-8",
        )

    log.info("レース %d件を投入 / 血統反映 %d行", races, updated)
    log.info("件数: %s", counts)
    log.info("種牡馬適性: %d頭ぶん → %s", len(table), out)
    return 0


def _load_config(args: argparse.Namespace) -> tuple[dict, dict]:
    """重みと種牡馬適性表を読む。適性表が無ければ空で動かす（中立値になる）。"""
    weights = yaml.safe_load((args.config_dir / "weights.yml").read_text())
    sire_path = args.config_dir / "sire_aptitude.json"
    if sire_path.exists():
        sire_table = json.loads(sire_path.read_text())
    else:
        log.warning(
            "%s が無い。血統評価は中立値に潰れる（backfill-pedigree → build で生成）",
            sire_path,
        )
        sire_table = {}
    return weights, sire_table


def cmd_collect(args: argparse.Namespace) -> int:
    """開催日まわりのレースを取り込む。

    発走前と発走後で経路が違う。db.netkeiba は結果データベースなので、
    まだ行われていないレースは race_id ごと存在しない（2026-08-06 実測）。
    出馬表は JRA公式、結果は db.netkeiba という分担になる。
    """
    fetcher = Fetcher(cache_dir=args.cache)

    if args.upcoming:
        counts = collect.collect_upcoming(fetcher, args.raw_dir, db_path=getattr(args, "db", None))
        if not counts:
            log.warning(
                "JRA公式に開催が公開されていない（出馬表は木曜公開）cache=%s",
                fetcher.stats,
            )
            return 0
        total = sum(counts.values())
        log.info(
            "出馬表 %d レース（%s）cache=%s",
            total,
            " / ".join(f"{d}:{n}" for d, n in sorted(counts.items())),
            fetcher.stats,
        )
        return 0

    if args.day is None:
        log.error("--date か --upcoming のどちらかを指定すること")
        return 2

    if args.results and args.from_jra:
        filled = collect.collect_results_from_jra(fetcher, args.day, args.raw_dir)
        # 重賞の格は出走表に無いので、入口ページの重賞一覧から入れる。
        # 過ぎた数週ぶんも載っているので、欠けていた開催もここで埋まる。
        collect.fill_grades(fetcher, args.raw_dir)
        if not filled:
            log.warning(
                "%s の結果をJRA公式から取得できなかった（まだ確定前の可能性）cache=%s",
                args.day, fetcher.stats,
            )
            return 0
        log.info("結果 %d レース cache=%s", filled, fetcher.stats)
        return 0

    kept, failed = collect.collect_range(
        fetcher, args.day, args.days_ahead, args.raw_dir, results_only=args.results
    )
    log.info("取り込み %d レース（失敗 %d）cache=%s", kept, failed, fetcher.stats)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """指定日の全レースを予想し、ボード用 JSON を書き出す。"""
    weights, sire_table = _load_config(args)
    with Store(args.db) as store:
        payload = predict.predict_day(
            store, weights, sire_table, args.day,
            provisional=args.provisional, raw_dir=args.raw_dir,
            config_dir=args.config_dir,
        )
        kept = predict.keep_started(payload, args.data_dir)
        if kept:
            log.info("発走時刻を過ぎた %d レースは前回の予想・買い目のまま残した", kept)
        predict.save_predictions(store, payload)

    s = payload["summary"]
    if not s["races"]:
        # 収集が空だと予想も空になる。**空の予想を書き出してはいけない。**
        # 書き出しが先だったせいで、収集に失敗しただけで前回の正しい予想を
        # 空ファイルで潰していた（実際に手元で踏んだ）。当日朝の再生成が
        # 一度でも空振りすれば、前夜に出した買い目がボードから消える。
        existing = args.data_dir / f"{args.day.isoformat()}.json"
        log.error(
            "%s のレースが1件も無い。収集できていない可能性が高い"
            "（発走前の出馬表が取れているか確認すること）。%s",
            args.day,
            "既存の予想は残した" if existing.exists() else "書き出すものが無い",
        )
        return 1

    out = predict.write_day(payload, args.data_dir)
    log.info(
        "%s: %d R（買い %d / 見送り %d）投資 %d円 → %s",
        args.day, s["races"], s["bet"], s["skipped"], s["spend"], out,
    )
    log.info("自信度内訳: %s", s["by_confidence"])
    if args.provisional:
        log.info("暫定予想。買い目は組んでいない。当日の本予想で上書きされる")
    return 0


def cmd_collect_paid(args: argparse.Namespace) -> int:
    """今週の追い切りと厩舎コメントを、レース単位のページから取る。

    馬単位の backfill-workouts では今週ぶんが取れない（馬別ページは既に
    走ったレースの調教しか持たない）。詳しくは collect.collect_paid を見ること。
    """
    if args.days:
        days = [args.day + timedelta(days=i) for i in range(args.days)]
    else:
        days = [args.day]
    stats = collect.collect_paid(
        Fetcher(cache_dir=args.cache), args.raw_dir, args.workouts, days
    )
    return 0 if stats["races"] else 1



def _settle_day(store: Store, payload: dict) -> dict:
    """予想 payload を実結果で決済する。記録は残さない（比較専用）。"""
    from keiba.backtest import _actual_top3, _settle
    from keiba.betting import Ticket

    spent = returned = hits = graded = 0
    for race in payload["races"]:
        card = store.load_card(race["race_id"])
        if card is None or not card.results:
            continue
        top3 = _actual_top3(card)
        if top3 is None:
            continue
        graded += 1
        tickets = [
            Ticket(b["type"], b["combination"], b["amount"], b["why"])
            for b in race["bets"]
        ]
        s, r, hit_types, _ = _settle(tickets, card, top3)
        spent += s
        returned += r
        hits += int(bool(hit_types))
    return {
        "graded": graded, "spend": spent, "returned": returned, "hits": hits,
        "roi": round(returned / spent * 100, 1) if spent else None,
    }


def cmd_replay(args: argparse.Namespace) -> int:
    """過ぎた開催を、いまあるデータで予想し直して実際の予想と比べる。

    ## 何のためにあるか

    有料データ（追い切り・厩舎コメント）が入っていない状態で出した予想が
    9日ぶん積み上がっている。あとから同じ日を、データが揃った状態で予想し
    直せば「有料情報にいくらの価値があったのか」を実際の払戻で測れる。

    ## 先読みにはならない

    使うのは発走前に存在した情報だけ。調教は `workout_date < race_date` で
    切ってあり、厩舎コメントは発走前に出るもの。オッズは raw に残っている
    発走前のものをそのまま使う。**結果を見て印を変えるわけではない。**

    ただし netkeiba は走り終わったレースのコメントを落としていくので、
    後から取ると被覆率が下がる。ここで出る数字は「全部揃っていたら」の
    下限にあたる。

    ## 何も書かない

    reviews にも keiba/data にも書かない。実際に出した予想の記録は事実として
    残す。ここは比較だけ。
    """
    weights, sire_table = _load_config(args)
    day = args.day.isoformat()
    path = args.data_dir / f"{day}.json"
    if not path.exists():
        log.error("実際に出した予想が無い: %s", path)
        return 1
    shipped = json.loads(path.read_text(encoding="utf-8"))

    with Store(args.db) as store:
        fresh = predict.predict_day(
            store, weights, sire_table, args.day, config_dir=args.config_dir
        )
        now = _settle_day(store, fresh)
        then = _settle_day(store, shipped)

        commented, entries = store.conn.execute(
            "SELECT (SELECT COUNT(*) FROM comments c JOIN races r ON r.race_id=c.race_id"
            "        WHERE r.race_date = ?),"
            "       (SELECT COUNT(*) FROM entries e JOIN races r ON r.race_id=e.race_id"
            "        WHERE r.race_date = ?)",
            (day, day),
        ).fetchone()

    log.info("=" * 62)
    log.info("%s の予想を、いまあるデータで作り直した", day)
    log.info("  厩舎コメント %d/%d頭", commented or 0, entries or 0)
    log.info("")
    log.info("%-14s %8s %10s %10s %8s", "", "照合R", "投資", "払戻", "回収率")
    for label, s in (("実際に出した", then), ("作り直し", now)):
        log.info(
            "%-14s %8d %9s円 %9s円 %7s%%",
            label, s["graded"], f"{s['spend']:,}", f"{s['returned']:,}",
            s["roi"] if s["roi"] is not None else "-",
        )

    # どこが変わったか。印と自信度をレース単位で突き合わせる
    old = {r["race_id"]: r for r in shipped["races"]}
    marks = conf = bets = 0
    for race in fresh["races"]:
        before = old.get(race["race_id"])
        if not before:
            continue
        def picked(r: dict) -> list:
            return sorted((h["umaban"], h["mark"]) for h in r["horses"] if h["mark"])
        marks += picked(race) != picked(before)
        conf += race["confidence"] != before["confidence"]
        bets += len(race["bets"]) != len(before["bets"])
    log.info("")
    log.info(
        "印が変わった %dR / 自信度が変わった %dR / 買い目の点数が変わった %dR（全 %dR）",
        marks, conf, bets, len(fresh["races"]),
    )
    return 0



# 有料データが「入っているつもりで入っていない」を検出する閾値。
# 出走馬の半分に届かなければ、予想の前提が崩れているとみなす。
HEALTH_FLOOR = 0.5
# 調教の特徴量は21日より古いものを捨てる。その窓に入るものだけ数える。
WORKOUT_WINDOW = 21


def _refetch_missing(args: argparse.Namespace, day: str, rows: list) -> int:
    """欠けているレースだけを引き直す。

    ## 点検が言うだけで何もしていなかった

    「有料データが足りない」と出すところまでは作ってあったが、**足りないと
    分かったあと何もしていなかった**。人が見て手で回し直す前提になっており、
    実際には誰も回していない。2026-09-20 の重賞（オールカマー）も、出ている
    レースの被覆が68.2%のまま予想が出ている。

    見つけたら取り直す。全部引き直すと1日36レースぶんの無駄なリクエストに
    なるので、**欠けたレースだけ**を対象にする。

    ## 落とさない

    取り直しに失敗しても予想は続ける。有料データの不調で週末の運用ごと
    止めるほうが害が大きい、という既存の方針と揃える。
    """
    from keiba import collect
    from keiba.sources.http import Fetcher

    # そのレースに1頭も入っていないものだけを対象にする。部分欠けは
    # netkeiba 側が出していない可能性が高く、引き直しても増えない。
    missing = {r[0] for r in rows if r[1] and not r[2] and not r[3]}
    if not missing:
        return 0

    log.info("%s: 有料データの無いレース %d件を引き直す", day, len(missing))
    try:
        stats = collect.collect_paid(
            Fetcher(cache_dir=args.cache),
            args.raw_dir,
            args.workouts,
            [date.fromisoformat(day)],
            only_races=missing,
        )
    except Exception as exc:  # 取り直しで週末を止めない
        log.warning("引き直しに失敗: %s", exc)
        return 0
    log.info(
        "引き直し: %dレース / 調教 %d本 / コメント %d件",
        stats.get("races", 0), stats.get("workouts", 0), stats.get("comments", 0),
    )
    return stats.get("workouts", 0) + stats.get("comments", 0)


def _runners_in_raw(args: argparse.Namespace, day: str) -> int:
    """その日の出馬表に何頭載っているか。DB ではなく raw を見る。

    DB は枠順の確定していない馬を入れない。「まだ枠順が出ていない」と
    「集めそこねた」を見分けるには、集めた元のほうを数える必要がある。
    """
    raw_dir = getattr(args, "raw_dir", None)
    if raw_dir is None:
        return 0
    path = raw_dir / day[:4] / f"{day}.jsonl.gz"
    if not path.exists():
        return 0
    try:
        return sum(len(card.entries) for card in read_jsonl(path))
    except OSError:
        return 0


def cmd_health(args: argparse.Namespace) -> int:
    """有料データがその開催日ぶん入っているかを数える。

    ## 3回作り直している

        2026-08-28  18.1% で ::warning:: → ジョブが緑なので数日気づかず
        2026-09-04  対象日が1週間ずれて3秒で0件 → continue-on-error が握りつぶす
        2026-09-05  取れたものを次の手順が上書き → 0件

    どれも「警告は出したが誰も見ない」で通り抜けている。**作る側が見ない前提で
    組む。** --strict なら exit 1 で落とす。

    ## 収集のときは落とし、予想のときは落とさない

    金曜の収集で足りないなら、週末までに直す時間がある。落として気づかせる。

    予想のときに落とすと**買い目が1つも出ない**。欠けたデータで出した予想の
    ほうが、予想が無いよりましなので、ここは記録と警告にとどめる。かわりに
    health.json を書き直すので、ボードの赤帯が当日の実態を映す。
    """
    day = args.day.isoformat()
    with Store(args.db) as store:
        since = (args.day - timedelta(days=WORKOUT_WINDOW)).isoformat()
        query = """
            -- 調教は1頭に何本もぶら下がるので、どの列も DISTINCT で数える。
            -- 素直に COUNT(*) と書くと出走頭数が調教の本数ぶん水増しされる。
            SELECT e.race_id,
                   COUNT(DISTINCT e.umaban) AS runners,
                   COUNT(DISTINCT w.horse_id) AS fresh,
                   COUNT(DISTINCT c.umaban) AS commented
            FROM entries e
            JOIN races r ON r.race_id = e.race_id
            LEFT JOIN horse_workouts w
                   ON w.horse_id = e.horse_id
                  AND w.workout_date >= ? AND w.workout_date < ?
            LEFT JOIN comments c
                   ON c.race_id = e.race_id AND c.umaban = e.umaban
            WHERE r.race_date = ?
            GROUP BY e.race_id
        """
        rows = store.conn.execute(query, (since, day, day)).fetchall()

    # 枠順がまだ出ていない日を裁かない。
    #
    # JRA は土曜ぶんの枠順を先に出す。日曜・月曜は金曜の収集時点でまだ
    # 未確定で、build が馬番の無い馬を DB へ入れないため、出走頭数が
    # 数頭しか立たない。そこへ「有料データが1レースも取れていない」と
    # 出すのは**存在しないものを欠落と数えている**だけで、2026-09-18 は
    # これで収集ジョブが失敗し、ボードにも赤帯が出た。
    #
    # 先週2つ潰した「毎週かならず鳴る警報」の3つ目。出馬表そのものが
    # 揃っていない日は、点検の対象にしない。
    entered = sum(r[1] for r in rows)
    expected = _runners_in_raw(args, day)
    if expected and entered < expected * 0.5:
        log.info(
            "%s: 枠順が未確定（DB %d頭 / 出馬表 %d頭）。点検はまだ行わない",
            day, entered, expected,
        )
        return 0

    # 足りなければ取り直す。見つけて終わりにしない。
    if getattr(args, "refetch", False) and _refetch_missing(args, day, rows):
        rebuild(args.raw_dir, args.db, args.pedigree, args.config_dir)
        with Store(args.db) as store:
            rows = store.conn.execute(query, (since, day, day)).fetchall()

    kinds = {
        "workouts": ("調教", 2),
        "comments": ("厩舎コメント", 3),
    }

    # レースごとの内訳。日の合計だけでは「重賞に入ったか」が分からず、
    # スプリンターズSの調教が入ったかを確かめられなかった（2026-09-27）。
    # 数だけを出す（中身は出さない）。
    from keiba.models import VENUES

    for race_id, runners, fresh, commented in sorted(rows, key=lambda r: r[0]):
        log.info(
            "  %s%sR: 調教 %d/%d頭・厩舎コメント %d/%d頭",
            VENUES.get(race_id[4:6], race_id[4:6]), race_id[-2:].lstrip("0"),
            fresh, runners, commented, runners,
        )

    path = args.data_dir / "health.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    health = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    bad = []
    for key, (label, col) in kinds.items():
        total = sum(r[1] for r in rows)
        got = sum(r[col] for r in rows)
        rate = got / total if total else 0.0

        # netkeiba は全レースに有料データを出すわけではない。2026-09-12 を
        # 数えるとこうなった。
        #
        #     5R 6R（新馬） 9R 10R 11R  → 全頭ぶんある
        #     未勝利・1勝クラス          → 1頭も無い
        #
        # 全出走馬を分母にすると 39.9% になり、取りこぼしゼロでも「半分未満」
        # として落ちる。**毎週かならず鳴る警報**がもう一つできあがっていた。
        #
        # 出る／出ないはこちらでは決められない。決められるのは「出ている
        # レースを取りこぼさないこと」だけなので、そこを分母にして測る。
        # 出ているレースが1つも無くなったら、それは経路が死んだということ。
        served = [r for r in rows if r[col]]
        s_total = sum(r[1] for r in served)
        s_got = sum(r[col] for r in served)
        s_rate = s_got / s_total if s_total else 0.0

        health[key] = {
            "checked": day, "runners": total, "fresh": got, "rate": round(rate, 3),
            "races": len(rows), "served_races": len(served),
            "served_runners": s_total, "served_rate": round(s_rate, 3),
        }
        log.info(
            "%s: %d/%d頭 (%.1f%%) ／ 出ている %d/%dR では %d/%d頭 (%.1f%%)",
            label, got, total, rate * 100,
            len(served), len(rows), s_got, s_total, s_rate * 100,
        )
        if not rows:
            continue
        if not served:
            bad.append(f"{label}が1レースも取れていない（{len(rows)}R中0R）")
        elif s_rate < args.floor:
            bad.append(
                f"{label} 出ている{len(served)}Rで {s_rate:.1%}"
                f"（{s_got}/{s_total}頭）"
            )

    # ここまでは DB に何行あるかの話。**予想に効いたか**は別で、そちらが本題。
    bad += _paid_data_reached_the_prediction(args, day, health)

    path.write_text(json.dumps(health, ensure_ascii=False), encoding="utf-8")
    if not bad:
        return 0
    message = "有料データが入っていない: " + " / ".join(bad)
    if args.strict:
        log.error(message)
        print(f"::error::{message}")
        return 1
    print(f"::warning::{message}")
    return 0


def _paid_data_reached_the_prediction(
    args: argparse.Namespace, day: str, health: dict
) -> list[str]:
    """その日の**予想**に有料データが効いたかを数える。

    DB に何行あるかと、予想に効いたかは別の話。行はあるのに予想が使って
    いない、という形でこのプロジェクトは何度も壊れている（モデルがボードに
    届いていない・調教が特徴量に入っていない・コメントの収集経路が無い）。

    見るのは出力そのもの。

      scored_by     学習モデルで採点したか、手置きの重みか
      厩舎コメント  印を打った馬の根拠に「厩舎コメント」が出た数

    コメントは features.condition_changes が根拠テキストに書くので、そこを
    数えれば「読み込んで、評価に使った」ことが出力側から確かめられる。
    前向きな語が無ければ加点しない作りなので、コメントが全頭ぶん入っていても
    この数は全頭にはならない。0 かどうかを見る。

    ## 暫定予想は裁かない

    木曜のプレビューは出馬表しか無い時点のもので、買い目も組まない。有料
    データを引くのは金曜なので、**収集の直後に置いてある予想は必ず木曜の
    暫定**になる。それを「有料データを使っていない」と数えると、毎週かならず
    赤になる点検ができあがる。実際 2026-09-11 の収集はこれで落ちた。

    鳴りっぱなしの警報は見られなくなる。裁くのは土日朝の本予想だけにする。
    """
    path = args.data_dir / f"{day}.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))

    if payload.get("provisional"):
        health["prediction"] = {"checked": day, "provisional": True}
        log.info("予想はまだ暫定（木曜の下見）。有料データの判定は本予想まで待つ")
        return []

    marked = cited = 0
    for r in payload.get("races", []):
        for h in r.get("horses", []):
            if not h.get("mark"):
                continue
            marked += 1
            cited += any("厩舎コメント" in x for x in h.get("reasons", []))

    scored_by = payload.get("scored_by")
    health["prediction"] = {
        "checked": day, "scored_by": scored_by, "marked": marked,
        "comment_cited": cited,
    }
    log.info(
        "予想: %s で採点 / 印 %d頭 / うち厩舎コメントを根拠にした %d頭",
        scored_by, marked, cited,
    )

    bad = []
    if scored_by != "model":
        bad.append(f"予想が学習モデルで採点されていない（{scored_by}）")
    if marked and not cited:
        bad.append("予想が厩舎コメントを1頭も根拠にしていない")
    return bad


def cmd_eval_star(args: argparse.Namespace) -> int:
    """☆（穴）の選び方を、学習に使っていない期間で比べる（調教込み）。

    今の選び方と、調教評価C以下の人気薄を☆にしない選び方。出すのは率だけ。
    """
    import itertools

    import numpy as np
    import pandas as pd

    from keiba import aptitude_view, dataset, ml, predict as pr

    test_from, valid_from = args.test_from, args.valid_from
    with Store(args.db) as store:
        df = dataset.prepare(store, speed_before=pd.Timestamp(str(test_from)))
        trio = {}
        for rid, comb, pay in store.conn.execute(
            "SELECT race_id, combination, payout FROM payouts WHERE bet_type='三連複'"
        ):
            trio.setdefault(rid, {})[str(comb)] = int(pay)
    df = df[df["finished"]]
    past = df[df["race_date"] < str(test_from)]
    res = ml.train(past, valid_from=valid_from)
    view = aptitude_view.attach(df, bias_before=str(valid_from))
    test = view[view["race_date"] >= str(test_from)].copy()
    test["p"] = ml.predict(res.booster, test)
    stats = {}
    for rid, g in test.groupby("race_id"):
        if rid not in trio:
            continue
        g = g.sort_values("p", ascending=False)
        top3 = set(g.loc[g["finish_pos"] <= 3, "umaban"].astype(int))
        key = "-".join(str(u) for u in sorted(top3))
        rows = [r for _, r in g.iterrows()]
        def cand(row, need_b):
            if not row["market_popularity"] or row["market_popularity"] < pr.LONGSHOT_FROM:
                return False
            s = aptitude_view.summary(row)
            plus = pr.STRENGTHS & set(s["plus"])
            if len(plus) < 2 or pr.WEAKNESSES & set(s["minus"]):
                return False
            return not need_b or (row["w_rank_score"] == row["w_rank_score"] and row["w_rank_score"] >= 2)
        for name, need_b in (("今の選び方", False), ("調教C以下の人気薄は☆にしない", True)):
            top5 = [int(r["umaban"]) for r in rows[:5]]
            cs = [int(r["umaban"]) for r in rows if cand(r, need_b)]
            if cs and cs[0] not in top5:
                top5[4] = cs[0]
            elif need_b:
                star = next(r for r in rows if int(r["umaban"]) == top5[4])
                if (star["market_popularity"] or 0) >= pr.LONGSHOT_FROM and not (star["w_rank_score"] == star["w_rank_score"] and star["w_rank_score"] >= 2):
                    alt = [int(r["umaban"]) for r in rows[5:]
                           if (r["market_popularity"] or 0) >= pr.LONGSHOT_FROM
                           and r["w_rank_score"] == r["w_rank_score"] and r["w_rank_score"] >= 2]
                    if alt:
                        top5[4] = alt[0]
            st = stats.setdefault(name, [0, 0, 0, 0, []])
            st[0] += 1
            st[3] += 1 if top5[4] in top3 else 0
            if set(top3) <= set(top5) and len(top3) == 3:
                pay = trio[rid].get(key, 0)
                st[1] += 1; st[2] += pay; st[4].append(pay)
    for name, (n, h, ret, star, pays) in stats.items():
        pays.sort(reverse=True)
        print(f"{name}: {n}R ☆の3着内 {star/n*100:.1f}% 印5頭で決着 {h/n*100:.1f}% "
              f"5頭箱の回収 {ret/(n*1000)*100:.1f}% 上位3本除く {(ret-sum(pays[:3]))/(n*1000)*100:.1f}%")
    return 0


def cmd_nk_login_check(args: argparse.Namespace) -> int:
    """ログインが有料会員として効いているかを切り分ける。

    出すのはページのタイトル・長さ・特定の語が出たか・クッキーの名前と
    ドメインだけ（値は出さない。ログは公開される）。
    """
    from keiba.sources import netkeiba_auth as auth

    import requests

    creds = auth.credentials()
    words = auth._PROBE_WORDS + ("プレミアムコース", "スーパープレミアム", "会員登録", "無料会員")
    # 別の試し方: ログイン画面を先に開いてから、ブラウザと同じ見出しで投稿する
    if creds:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36",
                             "Accept-Language": "ja,en;q=0.8"})
        g = sess.get(auth.LOGIN_PAGE_URL, timeout=30)
        print("B: ログイン画面", g.status_code, auth._title(g.text), "cookies:", [c.name for c in sess.cookies])
        r = sess.post(auth.LOGIN_URL, data={"pid": "login", "action": "auth", "rtn_url": auth.LOGIN_RETURN_URL,
                                             "login_id": creds[0], "pswd": creds[1]},
                      headers={"Referer": auth.LOGIN_PAGE_URL, "Origin": "https://regist.netkeiba.com"}, timeout=30)
        print("B: 投稿", r.status_code, "redirects", [h.status_code for h in r.history], "final", r.url.split("?")[0],
              "title", auth._title(r.text), "語", [w for w in words if w in r.text])
        print("B: cookies:", [(c.name, c.domain) for c in sess.cookies])
        o = sess.get(f"https://race.netkeiba.com/race/oikiri.html?race_id={args.race_id}", timeout=30)
        print("B: 追い切りページ", len(o.text), "OikiriType2" in o.text, "日付の列" , "調教タイム" in o.text)
    fetcher = Fetcher(cache_dir=args.cache, use_cache=False)
    try:
        ok = auth.login(fetcher, required=True)
    except auth.LoginError as exc:
        print("ログイン失敗:", exc)
        ok = False
    print("login() の判定:", ok)
    for c in fetcher.session.cookies:
        print(f"cookie name={c.name} domain={c.domain} path={c.path} secure={c.secure}")
    for url in (
        auth.VERIFY_URL,
        "https://www.netkeiba.com/",
        "https://regist.netkeiba.com/account/?pid=my_account",
        f"https://race.netkeiba.com/race/oikiri.html?race_id={args.race_id}",
        f"https://race.netkeiba.com/race/comment.html?race_id={args.race_id}",
    ):
        try:
            resp = fetcher.session.get(url, timeout=30)
        except Exception as exc:  # noqa: BLE001
            print(url.split("?")[0], "取得できない", type(exc).__name__)
            continue
        html = resp.text
        hist = " -> ".join(f"{h.status_code}" for h in resp.history) or "-"
        print(f"{url.split('?')[0]} status={resp.status_code} redirects={hist} "
              f"final={resp.url.split('?')[0]} len={len(html)} title={auth._title(html)}")
        print("   出た語:", [w for w in words if w in html])
    print("ログインフォーム:", auth.inspect_login_form(fetcher))
    return 0


def cmd_nk_entries(args: argparse.Namespace) -> int:
    """netkeiba の確定前の出馬表（登録馬）から、馬名と馬IDを出す。

    JRA公式の出馬表は木曜まで出ないが、netkeiba には登録の段階で載る。
    無料ページで、出すのは馬名と馬IDだけ（公開情報）。
    """
    import re as _re

    from bs4 import BeautifulSoup

    fetcher = Fetcher(cache_dir=args.cache, use_cache=False)
    for race_id in args.race_ids:
        url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
        html = fetcher.fetch(url, force=True)
        soup = BeautifulSoup(html, "lxml")
        title = soup.title.get_text(strip=True) if soup.title else ""
        print(f"== {race_id} {title[:60]}")
        seen = set()
        for a in soup.find_all("a", href=_re.compile(r"/horse/(\d{10})")):
            hid = _re.search(r"/horse/(\d{10})", a["href"]).group(1)
            name = a.get_text(strip=True)
            if hid in seen or not name:
                continue
            seen.add(hid)
            print(f"ENTRY\t{hid}\t{name}")
        print(f"   {len(seen)}頭")
    return 0


def cmd_longshot_workouts(args: argparse.Namespace) -> int:
    """人気薄（6番人気以下）の3着内率を、追い切りの評価ごとに数える。

    2026-10-17/18 に3着内へ来た人気薄の多くが、そのレースで調教の評価が
    上位だった。たまたまかどうかを過去の全レースで確かめる。
    出すのは件数と率だけ（調教の中身は出さない。ログは公開される）。
    """
    import pandas as pd

    from keiba import dataset

    with Store(args.db) as store:
        df = dataset.prepare(store)
    df = df[df["finished"]] if "finished" in df else df
    df = df[df["race_date"] >= str(args.since)]
    df = df[df["w_rank_score"].notna() | df["w_last_1f"].notna()].copy()
    df["placed"] = (df["finish_pos"] <= 3).astype(int)
    race = df["race_id"]
    df["w_rank_in_race"] = df.groupby(race)["w_rank_score"].rank(ascending=False, method="min")
    df["w_1f_in_race"] = df.groupby(race)["w_last_1f"].rank(ascending=True, method="min")
    letters = {4.0: "S", 3.0: "A", 2.0: "B", 1.0: "C"}
    df["letter"] = df["w_rank_score"].map(letters).fillna("D/なし")

    def line(label: str, frame: pd.DataFrame) -> None:
        n = len(frame)
        rate = frame["placed"].mean() * 100 if n else float("nan")
        print(f"  {label:32s} {n:7,d}頭  3着内 {rate:5.1f}%")

    for name, frame in (("全馬", df), ("6番人気以下", df[df["market_popularity"] >= 6])):
        print(f"== {name}（{args.since}〜・調教あり）")
        line("合計", frame)
        for letter in ("S", "A", "B", "C", "D/なし"):
            line(f"調教評価 {letter}", frame[frame["letter"] == letter])
        line("レース内の調教評価 1〜3番手", frame[frame["w_rank_in_race"] <= 3])
        line("レース内の調教評価 4番手以下", frame[frame["w_rank_in_race"] > 3])
        line("ラスト1F レース内1〜3番手", frame[frame["w_1f_in_race"] <= 3])
        line("ラスト1F レース内4番手以下", frame[frame["w_1f_in_race"] > 3])
        for year in sorted(frame["race_date"].dt.year.unique()):
            y = frame[frame["race_date"].dt.year == year]
            line(f"{year}年 評価A以上", y[y["letter"].isin(["S", "A"])])
            line(f"{year}年 評価B以下", y[~y["letter"].isin(["S", "A"])])
    return 0


def cmd_comment_value(args: argparse.Namespace) -> int:
    """厩舎コメントに、モデルが取りこぼしている情報が残っているかを測る。

    ## 素の差は当てにならない

    コメントのある馬を前向き／中立／後ろ向きに分けると 3着内率は 26.1% /
    21.7% / 16.8% で、同じレースの中で比べても 9.1pt 開く。しかし**それは
    モデルが既に知っていることかもしれない。** コメントが出るのは新馬と
    9R以降の特別戦だけで、そこには騎手も実績も血統も偏りがある。

    問うべきは「モデルのスコアをそろえてから、まだ差が残るか」。残らなければ
    他の81列が同じことを言っているので、上乗せする理由が無い。

    ## 手元では測れない

    調教は artifact にしかなく、手元に無い状態で採点するとモデルが不利に
    なり、コメントの残差が過大に出る。**この測定は Actions で回すこと。**
    調教が入っていなければ警告を出す。

    ## 回収率も見る

    3着内率が上がっても、それが人気側に偏っていれば回収率は上がらない。
    後ろ向きの馬を外したときに払戻がどう動くかを、実際の払戻で決済して
    並べる。ここが下がるなら入れない。
    """
    import numpy as np
    import pandas as pd

    from keiba import dataset, ml

    with Store(args.db) as store:
        frame = dataset.prepare(store)
        if frame["w_last_3f"].notna().mean() < 0.05:
            print("::warning::調教が入っていない。モデルが不利な状態なので"
                  "コメントの残差が過大に出る")

        booster = ml.load(args.config_dir / "model.txt")
        if booster is None:
            log.error("モデルが無い。先に train を回すこと")
            return 1
        frame["p"] = ml.predict(booster, frame)

        sub = frame[frame["cm_net"].notna() & frame["placed"].notna()].copy()
        sub["dir"] = np.where(
            sub["cm_net"] > 0, "前向き",
            np.where(sub["cm_net"] < 0, "後ろ向き", "中立"),
        )
        log.info("対象 %d頭 / 3着内率 %.1f%%", len(sub), sub["placed"].mean() * 100)

        # モデルのスコアで5分割し、その中で向きごとに比べる
        sub["bin"] = pd.qcut(sub["p"], 5, labels=False)
        print("\nモデルのスコアをそろえてから比べる")
        print(f"{'帯':4s} {'前向き':>14s} {'中立':>14s} {'後ろ向き':>14s} {'前-後':>8s} {'中-後':>8s}")
        for b, g in sub.groupby("bin", observed=True):
            cells = {}
            for d in ("前向き", "中立", "後ろ向き"):
                m = g[g["dir"] == d]
                cells[d] = (m["placed"].mean(), len(m))
            def show(d):
                v, n = cells[d]
                return f"{v:.1%}(n={n:,})" if n >= 30 else f"-(n={n})"
            def gap(a, b2):
                (va, na), (vb, nb) = cells[a], cells[b2]
                return f"{100 * (va - vb):+.1f}" if na >= 30 and nb >= 30 else "-"
            print(f"{b:<4d} {show('前向き'):>14s} {show('中立'):>14s} "
                  f"{show('後ろ向き'):>14s} {gap('前向き','後ろ向き'):>8s} "
                  f"{gap('中立','後ろ向き'):>8s}")

        _comment_payout_check(store, sub)
    return 0


def _comment_payout_check(store: Store, sub) -> None:
    """後ろ向きのコメントが付いた馬を外すと、払戻がどう動くか。

    3着内率だけでは足りない。外した馬が人気薄なら的中は増えても配当は下がる。
    実際の払戻で決済して並べる。

    見るのは「モデル上位3頭の三連複」を1点だけ買った場合。買い方の議論を
    混ぜないために、いちばん単純な形に固定する。
    """
    import pandas as pd

    payouts = pd.read_sql_query(
        "SELECT race_id, combination, payout FROM payouts WHERE bet_type = '三連複'",
        store.conn,
    )
    table = {
        (r.race_id, frozenset(r.combination.split("-"))): r.payout
        for r in payouts.itertuples()
    }

    rows = []
    for race_id, g in sub.groupby("race_id", observed=True):
        if len(g) < 6:
            continue
        top3 = g.nlargest(3, "p")
        # 後ろ向きの馬を落として、次点を繰り上げる
        kept = g[g["cm_net"] >= 0].nlargest(3, "p")
        if len(kept) < 3:
            continue
        for label, pick in (("そのまま", top3), ("後ろ向きを外す", kept)):
            combo = frozenset(str(int(u)) for u in pick["umaban"])
            rows.append({
                "race_id": race_id, "how": label,
                "spend": 100,
                "back": table.get((race_id, combo), 0),
            })

    if not rows:
        print("\n払戻の比較: 対象レースなし")
        return

    df = pd.DataFrame(rows)
    print("\n三連複1点（モデル上位3頭）を実際の払戻で決済")
    print(f"{'買い方':16s} {'R数':>6s} {'的中':>5s} {'投資':>9s} {'払戻':>10s} {'回収率':>8s}")
    for how, g in df.groupby("how"):
        hit = (g["back"] > 0).sum()
        spend, back = g["spend"].sum(), g["back"].sum()
        print(f"{how:16s} {len(g):6,} {hit:5,} {spend:9,} {back:10,} "
              f"{back / spend:7.1%}")

    # 最高配当を除いた数字も出す。1本の大穴で結論が変わるのを防ぐ
    print("\n最高配当を除くと")
    for how, g in df.groupby("how"):
        g2 = g.drop(g["back"].idxmax())
        print(f"{how:16s} {g2['back'].sum() / g2['spend'].sum():7.1%}")


def cmd_probe_race(args: argparse.Namespace) -> int:
    """1レースぶんを netkeiba から全部引けるか、構造だけ見る。

    ## 何を確かめたいか

    このシステムは中央しか扱えない。3年分のバックフィルも、種牡馬適性も、
    モデルの学習も、全部 JRA のもの。地方をやるなら同じ手順を1周回す、と
    答えたが、**1レースだけならその場で全部引けるのではないか**という問いが
    残っている。

    要るのは出走馬と過去走。netkeiba には馬柱（shutuba_past.html）があり、
    ここに全出走馬の過去5走が1リクエストで載っているはず。以前これを
    「JavaScript の空シェルで使えない」と判定したが、**その測定は未ログイン
    時のもの**で、同じ判定で oikiri と comment を2回取りこぼしている。

    測り直す。出すのは表の見出し・class・行数と title だけ。中身は出さない。
    """
    from bs4 import BeautifulSoup

    from keiba.sources import netkeiba, netkeiba_auth

    fetcher = Fetcher(cache_dir=args.cache)
    netkeiba_auth.login(fetcher, required=True)

    stamp = args.day.strftime("%Y%m%d")
    listing = fetcher.fetch(
        f"https://db.netkeiba.com/race/list/{stamp}/", force=True
    )
    ids = netkeiba.parse_race_list(listing, jra_only=False)
    log.info("%s の race_id: %d件", args.day, len(ids))

    codes = sorted({i[4:6] for i in ids})
    log.info("場コード: %s", codes)
    target = [i for i in ids if i[4:6] == args.venue_code]
    if not target:
        log.error("場コード %s のレースが見つからない", args.venue_code)
        return 1
    race_id = target[args.race_no - 1] if len(target) >= args.race_no else target[0]
    log.info("調べる race_id: %s（%d件中）", race_id, len(target))

    for name in ("shutuba", "shutuba_past", "comment", "oikiri"):
        url = f"https://race.netkeiba.com/race/{name}.html?race_id={race_id}"
        try:
            html = fetcher.fetch(url, force=True)
        except Exception as exc:  # noqa: BLE001
            log.info("  %-13s 取れない: %s", name, exc)
            continue
        soup = BeautifulSoup(html, "lxml")
        title = (soup.title.get_text(strip=True) if soup.title else "")[:70]
        tables = soup.select("table")
        log.info("  %-13s %6d bytes / 表 %d個 / %s", name, len(html), len(tables), title)
        for table in tables[:4]:
            rows = table.find_all("tr")
            head = (
                [netkeiba._text(c) for c in rows[0].find_all(["th", "td"])]
                if rows else []
            )
            log.info(
                "      class=%s 行=%d 見出し=%s",
                ".".join(table.get("class") or []) or "-",
                max(len(rows) - 1, 0), "|".join(head)[:150],
            )
    return 0


def cmd_probe_workouts(args: argparse.Namespace) -> int:
    """今週の追い切りが取れない原因を切り分ける。

    2026-08-28 の収集で、今週の出走馬514頭ぶんのページを引いて 10,981本の
    調教レコードは取れたのに、**直近21日の調教を持つ馬は93頭（18.1%）**しか
    いなかった。量は取れていて新しいぶんだけ来ていない、という形。

    有力な仮説は「最新の追い切りが別の表に載っていて、パーサが弾いている」。
    parse_horse_training は見出しに「調教タイム」を含む表しか読まないので、
    見出しの違う表があれば、そこに何行あっても静かに落ちる。

    ## ログに何を出すか

    Actions のログは公開される。調教は有料データなので、**日付・タイム・
    評価などのセルの中身は一切出さない**。出すのは表の見出しと件数、そして
    そこから計算した「最新が何日前か」だけにする。見出しはページの構造で
    あってデータではないため、これは出してよい（他の切り分けでも同じ線を
    引いてきた）。
    """
    import datetime as dt

    from bs4 import BeautifulSoup

    from keiba import backfill
    from keiba.sources import netkeiba, netkeiba_auth

    fetcher = Fetcher(cache_dir=args.cache)
    netkeiba_auth.login(fetcher, required=True)

    with Store(args.db) as store:
        rebuild(store, args.raw_dir)
        today = dt.date.today()
        horses = [
            r[0]
            for r in store.conn.execute(
                "SELECT DISTINCT e.horse_id FROM entries e"
                " JOIN races r ON r.race_id = e.race_id"
                " WHERE r.race_date >= ? AND e.horse_id <> ''"
                " ORDER BY e.horse_id LIMIT ?",
                (today.isoformat(), args.limit),
            )
        ]

    log.info("対象 %d頭（今週の出走馬から）", len(horses))
    accepted_total = ignored_total = 0
    unknown_headers: dict[str, int] = {}
    fresh = 0

    for i, horse_id in enumerate(horses, 1):
        html = fetcher.fetch(
            backfill.TRAINING_URL.format(horse_id=horse_id), force=True
        )
        soup = BeautifulSoup(html, "lxml")
        log.info("--- %d/%d  html %d bytes", i, len(horses), len(html))

        for table in soup.select("table"):
            rows = table.find_all("tr")
            if not rows:
                continue
            headers = [
                netkeiba._text(c) for c in rows[0].find_all(["th", "td"])
            ]
            body = len(rows) - 1
            ok = "調教タイム" in headers
            accepted_total += body if ok else 0
            if not ok:
                ignored_total += body
                key = "|".join(headers)[:120]
                unknown_headers[key] = unknown_headers.get(key, 0) + body
            log.info(
                "    表 class=%s 行=%d 採用=%s 見出し=%s",
                ".".join(table.get("class") or []) or "-", body, ok,
                "|".join(headers)[:160],
            )

        parsed = netkeiba.parse_horse_training(html, horse_id)
        if parsed:
            newest = max(w.workout_date for w in parsed)
            age = (today - newest).days
            recent = sum(1 for w in parsed if (today - w.workout_date).days <= 21)
            fresh += int(age <= 21)
            log.info("    解析 %d本 / 最新は %d日前 / 直近21日 %d本",
                     len(parsed), age, recent)
        else:
            log.info("    解析 0本")

    log.info("=" * 60)
    log.info("採用された行 %d / 弾いた行 %d", accepted_total, ignored_total)
    log.info("直近21日の調教を持つ馬 %d/%d", fresh, len(horses))
    if unknown_headers:
        log.info("パーサが読んでいない表の見出し（行数の多い順）:")
        for headers, n in sorted(unknown_headers.items(), key=lambda kv: -kv[1])[:10]:
            log.info("  %4d行  %s", n, headers)

    # 馬ごとのページに今週ぶんが無いなら、レース単位のページを見るしかない。
    # 中身は出さず、サーバ側で描かれているか（＝requests で取れるか）だけを見る。
    if not args.race_id:
        return 0
    log.info("=" * 60)
    log.info("レース単位のページを見る: %s", args.race_id)

    # 新しいパーサが実ページで動くかを、件数だけで確かめる。
    # 中身は出さない（有料データ・公開ログ）。
    oikiri = f"https://race.netkeiba.com/race/oikiri.html?race_id={args.race_id}"
    try:
        rows = netkeiba.parse_race_oikiri(fetcher.fetch(oikiri, force=True))
    except Exception as exc:  # noqa: BLE001
        log.info("parse_race_oikiri が落ちた: %r", exc)
    else:
        horses = {w.horse_id for w in rows}
        timed = sum(1 for w in rows if any(t is not None for t in w.times))
        newest = min(((date.today() - w.workout_date).days for w in rows), default=None)
        log.info(
            "parse_race_oikiri → %d本 / %d頭 / タイムあり %d本 / 最新 %s日前",
            len(rows), len(horses), timed, newest,
        )

    comment_url = f"https://race.netkeiba.com/race/comment.html?race_id={args.race_id}"
    try:
        comments = netkeiba.parse_race_comments(
            fetcher.fetch(comment_url, force=True), args.race_id
        )
    except Exception as exc:  # noqa: BLE001
        log.info("parse_race_comments が落ちた: %r", exc)
    else:
        lengths = [len(c.body) for c in comments]
        log.info(
            "parse_race_comments → %d頭 / 本文の文字数 最小%s 中央%s 最大%s",
            len(comments),
            min(lengths, default=0),
            sorted(lengths)[len(lengths) // 2] if lengths else 0,
            max(lengths, default=0),
        )

    for url in (
        oikiri,
        f"https://race.netkeiba.com/race/newspaper.html?race_id={args.race_id}",
        # 厩舎コメントの在り処を探す。馬別の kyusya_comment は課金の壁で
        # 本文が伏せられていた（提供元はデイリースポーツ）。調教と同じく
        # レース単位のページなら出るかもしれない。
        f"https://race.netkeiba.com/race/comment.html?race_id={args.race_id}",
        f"https://race.netkeiba.com/race/danwa.html?race_id={args.race_id}",
    ):
        try:
            html = fetcher.fetch(url, force=True)
        except Exception as exc:  # noqa: BLE001 — 切り分けなので種類を問わず出す
            log.info("  %s → 取得できない: %s", url.split("/")[-1], exc)
            continue
        soup = BeautifulSoup(html, "lxml")
        title = (soup.title.get_text(strip=True) if soup.title else "")[:80]
        tables = soup.select("table")
        from keiba.sources.netkeiba_auth import WALL_PAGE_MARKERS
        walled = [m for m in WALL_PAGE_MARKERS if m in html]
        log.info("  %s", url.split("/")[-1])
        log.info(
            "    %d bytes / title=%s / 表 %d個 / 課金の壁=%s",
            len(html), title, len(tables), walled or "なし",
        )
        if not tables:
            # 表が無いページは、どの要素で組んでいるかを class 名と件数だけで見る
            # （中身は出さない）。平場の厩舎コメントがこの形だった。
            from collections import Counter

            classes = Counter(
                ".".join(el.get("class"))
                for el in soup.find_all(["div", "ul", "li", "dl", "section"])
                if el.get("class")
            )
            horse_links = len(soup.find_all("a", href=netkeiba.HORSE_LINK_RE))
            log.info("    馬リンク %d個 / よく出る class:", horse_links)
            for name, n in classes.most_common(25):
                log.info("      %4d  %s", n, name[:100])
        for table in tables[:6]:
            rows = table.find_all("tr")
            headers = (
                [netkeiba._text(c) for c in rows[0].find_all(["th", "td"])]
                if rows else []
            )
            log.info(
                "      class=%s 行=%d 見出し=%s",
                ".".join(table.get("class") or []) or "-",
                max(len(rows) - 1, 0),
                "|".join(headers)[:160],
            )
            _dump_row_shape(rows[1:])
    return 0


# セルの中身は出さずに、行の形だけを出すための道具。
# 有料データを公開ログへ出さずにパーサを直すために要る。
_DATE_PATTERNS = {
    "yyyy/m/d": re.compile(r"\d{4}/\d{1,2}/\d{1,2}"),
    "m/d": re.compile(r"^\d{1,2}/\d{1,2}"),
    "m月d日": re.compile(r"\d{1,2}月\d{1,2}日"),
}


def _dump_row_shape(rows: list) -> None:
    """行あたりのセル数の分布と、日付らしき列の位置を出す。

    rowspan で列が省かれる表は、行によってセル数が変わる。どの行がどれだけ
    ずれているかが分からないと列を引き当てられない。中身は出さず、
    セル数・文字数・日付の書式に一致するか、だけを見る。
    """
    from collections import Counter

    from keiba.sources import netkeiba

    shapes = Counter(len(r.find_all(["td", "th"])) for r in rows)
    linked = sum(1 for r in rows if r.find("a", href=re.compile(r"/horse/\d+")))
    log.info("        セル数の分布=%s / 馬リンクを持つ行=%d/%d",
             dict(sorted(shapes.items())), linked, len(rows))

    for label, row in (("先頭行", rows[0] if rows else None),
                       ("2行目", rows[1] if len(rows) > 1 else None)):
        if row is None:
            continue
        marks = []
        for i, cell in enumerate(row.find_all(["td", "th"])):
            text = netkeiba._text(cell)
            hit = [name for name, rx in _DATE_PATTERNS.items() if rx.search(text)]
            marks.append(f"{i}:len{len(text)}{'=' + '/'.join(hit) if hit else ''}")
        log.info("        %s %s", label, " ".join(marks))


def _review_one(store: Store, day: str, args: argparse.Namespace) -> int | None:
    """1日ぶんの回顧。照合できたレース数を返す。対象外なら None。"""
    path = args.data_dir / f"{day}.json"
    if not path.exists():
        log.error("予想ファイルが無い: %s（先に predict を実行すること）", path)
        return None

    payload = json.loads(path.read_text(encoding="utf-8"))
    # 暫定予想は買い目を組んでいない（発走前に出す印だけの版）。これを回顧すると
    # 「対象36R・買い0R・見送り36R・結果未照合」という、成績に見えるが成績では
    # ない記録が残る。2026-08-29 に、当日回顧の cron が4時間遅れて JST の日付が
    # 翌日へ回り、まだ走っていない 8/30 に対してこれが起きた。
    if payload.get("provisional"):
        log.error("%s は暫定予想（買い目なし）。回顧の対象ではない", day)
        return None

    payload = review.review_day(store, payload)
    predict.write_day(payload, args.data_dir)
    review.append_lessons(payload, args.lessons)
    s = payload["summary"]
    log.info(
        "%s: 照合 %s/%sR・的中 %s R / 投資 %s円 → 払戻 %s円（回収率 %s%%）",
        day, s.get("graded"), s["races"], s.get("hits"),
        s["spend"], s.get("returned"), s.get("roi"),
    )
    return s.get("graded", 0)


def _unreviewed_days(data_dir: Path, before: str) -> list[str]:
    """まだ全レースを照合できていない過去の開催日。

    db.netkeiba への着順の反映は遅れる。当日夜に走らせると0件のことがあり、
    これまでは実戦ログに「翌日に再実行すること」と書いて人に投げていた。
    書いた本人が忘れれば、その日の成績は永久に残らない。機械が拾い直す。
    """
    days = []
    for path in sorted(data_dir.glob("[0-9]*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["date"] >= before or data.get("provisional"):
            continue
        summary = data.get("summary") or {}
        if summary.get("graded", 0) < summary.get("races", 0):
            days.append(data["date"])
    return days


def cmd_review(args: argparse.Namespace) -> int:
    """指定日の予想に実結果を突き合わせ、成績と教訓ログを更新する。"""
    day = args.day.isoformat()
    with Store(args.db) as store:
        graded = _review_one(store, day, args)
        if graded is None:
            return 1

        # 取りこぼした過去日を拾い直す。着順が既に取れていれば埋まる。
        if args.catch_up:
            for missed in _unreviewed_days(args.data_dir, before=day):
                log.info("%s は未照合のぶんが残っている。拾い直す", missed)
                _review_one(store, missed, args)

        overall = review.totals(store)

    review.write_ledger(args.data_dir, args.lessons)
    log.info("通算: %s", overall)
    if graded == 0:
        log.warning(
            "%s は着順を1件も取得できていない。次回の回顧で拾い直す", day
        )
    return 0


def cmd_strategy(args: argparse.Namespace) -> int:
    """「勝ちそうな馬を買う」を素直にやったら、いくらになるかを測る。

    人気での足切りはしない。16番人気でもモデルが上位に置いたなら買う。
    穴を狙うのではなく、良いと思った馬を買った結果として穴が混ざる形。
    """
    import numpy as np
    import pandas as pd

    from keiba import dataset, edge, ml, strategy

    with Store(args.db) as store:
        df = dataset.prepare(store, speed_before=pd.Timestamp(str(args.valid_from)))
        result = ml.train(
            df, valid_from=args.valid_from,
            objective=getattr(args, "objective", "binary"),
        )
        valid = df[df["race_date"] >= str(args.valid_from)].copy()
        scores = ml.predict(result.booster, valid)

        place = edge.payout_map(store, "複勝")
        win = edge.payout_map(store, "単勝")

    log.info("検証 %d レース / AUC %.5f", valid["race_id"].nunique(), result.auc)

    rows = []
    for n in (1, 2, 3):
        picks = strategy.top_n_by_race(valid, scores, n)
        rows.append(strategy.evaluate(picks, place, f"モデル上位{n}頭", "複勝"))
    rows.append(
        strategy.evaluate(
            strategy.top_n_by_race(valid, scores, 1), win, "モデル1位", "単勝"
        )
    )

    # 比較のため、市場のとおりに買った場合も出す。モデルがこれを下回るなら
    # 「モデルを使う意味が無い」ということになる。
    market = -valid["market_popularity"].to_numpy(dtype=float)
    for n in (1, 3):
        picks = strategy.top_n_by_race(valid, market, n)
        rows.append(strategy.evaluate(picks, place, f"人気上位{n}頭", "複勝"))
    rows.append(
        strategy.evaluate(
            strategy.top_n_by_race(valid, market, 1), win, "1番人気", "単勝"
        )
    )
    print()
    print(strategy.format_results(rows))

    # ここからが本題。別々の測定で「市場が緩んでいるかもしれない」と出た
    # 2つを掛け合わせる。荒れ型のレース × モデルが市場より高く評価した馬。
    # 人気では一切切らない。
    curve = edge.market_curve(df[df["race_date"] < str(args.valid_from)], dataset.TARGET)
    gap = scores - edge.apply_curve(valid, curve).to_numpy()
    shape = edge.race_shape(valid).to_numpy()

    focused = []
    for name in ("荒れ型", "堅型", "その他"):
        in_shape = shape == name
        if in_shape.sum() < 500:
            continue
        # そのレース形の中で、乖離の上位1/3を買う
        threshold = pd.Series(gap[in_shape]).quantile(2 / 3)
        picked = in_shape & (gap >= threshold) & np.isfinite(gap)
        if picked.sum() < 200:
            continue
        focused.append(
            strategy.evaluate(
                valid[picked], place, f"{name}・乖離上位1/3", "複勝"
            )
        )
        # 比べる相手として、同じレース形の全馬も出す
        focused.append(
            strategy.evaluate(valid[in_shape], place, f"{name}・全馬", "複勝")
        )
    if focused:
        print()
        print(strategy.format_results(focused))
    return 0


def cmd_chaos(args: argparse.Namespace) -> int:
    """レースが荒れるかどうかを、市場の形から読めるかを測る。

    いまの自信度は「自分の上位3頭の人気和」で決めており、測っているのは
    「モデルが市場に同意しているか」であって「レースが荒れるか」ではない。
    2026-08-09 新潟11R はモデルが人気馬を推したので見送ったが、実際は
    三連複36,980円の波乱だった。荒れは市場の形に出ているはずで、それは
    オッズ層で使ってよい情報。
    """
    from keiba import chaos

    with Store(args.db) as store:
        df = chaos.load(store)
    if df.empty:
        log.error("三連複の払戻を持つレースが無い。build を先に走らせること")
        return 1
    print(chaos.report(df))
    return 0


def cmd_eval_speed(args: argparse.Namespace) -> int:
    """タイム指数を足すと精度が動くかを、同じ分割で並べて測る。

    調教のときと同じ扱い。効くと分かってから本番の特徴量に入れる。
    基準タイムと馬場差は検証期間より前のデータだけで作る（種牡馬適性表と
    同じ）。ここに未来を混ぜると、そのコースの基準を未来から知っている
    ことになる。
    """
    import pandas as pd

    from keiba import dataset, ml, speed, workout_slices

    with Store(args.db) as store:
        df = dataset.prepare(store, speed_before=pd.Timestamp(str(args.valid_from)))
    covered = speed.coverage(df[df["race_date"] >= str(args.valid_from)])
    log.info("指数あり %.1f%%（検証期間）", covered * 100)

    valid = df[df["race_date"] >= str(args.valid_from)]
    scores: dict[str, object] = {}
    importance: list[tuple[str, int]] = []
    for label, features in (
        ("時計なし", [c for c in dataset.FEATURE_COLUMNS
                    if c not in speed.SPEED_FEATURES]),
        ("時計あり", dataset.FEATURE_COLUMNS),
    ):
        result = ml.train(df, valid_from=args.valid_from, features=features)
        scores[label] = result.booster.predict(
            valid[features], num_iteration=result.booster.best_iteration
        )
        print()
        print(f"【{label}】特徴量 {len(features)}個  AUC {result.auc:.5f}")
        print(ml.format_ranking(ml.evaluate_ranking(valid, scores[label])))
        if label == "時計あり":
            importance = result.importance

    print()
    print(workout_slices.format_slices(
        workout_slices.compare(
            valid, dataset.TARGET, scores["時計なし"], scores["時計あり"]
        ),
        subject="時計",
    ))

    used = [(n, g) for n, g in importance if n in speed.SPEED_FEATURES]
    total = sum(g for _, g in importance) or 1
    print()
    print("時計の特徴量の寄与（gain・全体に占める割合）")
    for name, gain in used:
        print(f"  {name:<18}{gain:>12,}{gain / total:>8.2%}")
    print(f"  {'合計':<18}{sum(g for _, g in used):>12,}"
          f"{sum(g for _, g in used) / total:>8.2%}")
    return 0


def cmd_edge(args: argparse.Namespace) -> int:
    """モデルと市場の食い違いに妙味があるかを、実払戻で測る。

    モデルの順位付けは市場より下手だが、それは儲からないことを意味しない。
    賭けで必要なのは平均的に上手いことではなく、市場が間違えている場所を
    見つけること。ここで妙味がゼロなら、能力モデルを積み増しても構造は
    変わらない可能性が高い。次に何をするかがこの測定で決まる。
    """
    import numpy as np
    import pandas as pd

    from keiba import dataset, edge, ml

    with Store(args.db) as store:
        df = dataset.prepare(store, speed_before=pd.Timestamp(str(args.valid_from)))
        train = df[df["race_date"] < str(args.valid_from)]
        valid = df[df["race_date"] >= str(args.valid_from)].copy()
        if train.empty or valid.empty:
            log.error("分割が空になった（境界 %s）", args.valid_from)
            return 1

        # 市場カーブは学習期間だけで作る。未来を混ぜると市場が実際より
        # 賢く見え、モデルの乖離が過小評価される。
        curve = edge.market_curve(train, dataset.TARGET)
        log.info("市場の織り込み（単勝オッズ帯 → 3着内率）:\n%s", curve.to_string())

        result = ml.train(
            df, valid_from=args.valid_from,
            objective=getattr(args, "objective", "binary"),
        )
        p_model = ml.predict(result.booster, valid)
        p_market = edge.apply_curve(valid, curve).to_numpy()

        place = edge.returns_for(valid, edge.payout_map(store, "複勝"))
        win = edge.returns_for(valid, edge.payout_map(store, "単勝"))

    print()
    print(f"モデル AUC {result.auc:.5f} / 検証 {len(valid):,} 行")
    table = edge.by_edge(valid, dataset.TARGET, p_model - p_market, place, win)
    print(edge.format_table(table, "モデルと市場の乖離ごとの実回収率"))

    # 全体の表は人気-穴のバイアスと混ざる。人気馬は元々回収率が高く、
    # モデルが市場より低く見るのは主に人気馬なので、「乖離が負のほうが
    # 儲かる」という見かけの関係が勝手に出る。オッズ帯を固定して確かめる。
    print()
    print(edge.format_bands(
        edge.by_odds_band(valid, dataset.TARGET, p_model - p_market, place)
    ))

    # 配当が大きい場所（荒れ型）が分かっても、そこで市場が正確なら期待値は
    # 変わらない。荒れ型でだけ市場が緩んでいるかを確かめる。ここが本題。
    shape = edge.race_shape(valid)
    for name in ("荒れ型", "堅型"):
        mask = (shape == name).to_numpy()
        if mask.sum() < 2000:
            continue
        print()
        print(f"■ {name}（{mask.sum():,} 行 / "
              f"{valid.loc[mask, 'race_id'].nunique():,} レース）")
        print(edge.format_bands(
            edge.by_odds_band(
                valid[mask], dataset.TARGET, (p_model - p_market)[mask], place[mask]
            )
        ))

    # 狙いは穴なので、人気薄に絞っても同じことを見る。全体で妙味が無くても
    # 人気薄だけにあるなら、そこが買い場になる。
    longshot = valid["market_popularity"] >= args.longshot_from
    if longshot.sum() > 1000:
        mask = longshot.to_numpy()
        print()
        print(edge.format_table(
            edge.by_edge(
                valid[mask], dataset.TARGET,
                (p_model - p_market)[mask], place[mask], win[mask],
                buckets=5,
            ),
            f"人気薄（{args.longshot_from}番人気以下）だけで見た場合",
        ))
    return 0


def cmd_eval_workouts(args: argparse.Namespace) -> int:
    """調教を足すと精度が動くかを、同じ分割で並べて測る。

    本番の学習には手を入れない。効くと分かってから FEATURE_COLUMNS に
    入れる。効かなければ入れない。10時間かけて集めたから使う、では
    順序が逆になる。

    調教が揃っているのは直近だけ（新しい馬から引いているため）なので、
    被覆率の高い期間に絞って比べる。揃っていない期間を混ぜると、調教が
    効かないのかデータが無いのか区別が付かなくなる。
    """
    import numpy as np  # noqa: F401  （型注釈で使う）

    from keiba import dataset, ml, workout_features, workout_slices

    with Store(args.db) as store:
        df = dataset.prepare(store)
        workouts = workout_features.load_workouts(store)

    if workouts.empty:
        log.error("調教が1件も入っていない。backfill-workouts を先に走らせること")
        return 1

    # 貼り付けは dataset.prepare が済ませている（本番の特徴量に入ったため）
    df = df[df["race_date"] >= str(args.since)]
    covered = workout_features.coverage(df)
    log.info(
        "調教あり %.1f%%（%s 以降 %d行 / %d レース）",
        covered * 100, args.since, len(df), df["race_id"].nunique(),
    )
    if covered < args.min_coverage:
        log.error(
            "被覆率 %.1f%% は低すぎる。この状態で測っても、効かないのか"
            " データが足りないのか分からない。--since を新しくするか"
            " バックフィルの続きを走らせること",
            covered * 100,
        )
        return 1

    valid = df[df["race_date"] >= str(args.valid_from)]
    scores: dict[str, "np.ndarray"] = {}
    importance: list[tuple[str, int]] = []

    # 調教は本番の FEATURE_COLUMNS に入れたので、「なし」は引き算で作る。
    # 足し算のままだと、同じ列を二度渡して「なし」と「あり」が同じものになる。
    without = [
        c for c in dataset.FEATURE_COLUMNS
        if c not in workout_features.WORKOUT_FEATURES
    ]
    for label, features in (
        ("調教なし", without),
        ("調教あり", dataset.FEATURE_COLUMNS),
    ):
        result = ml.train(df, valid_from=args.valid_from, features=features)
        scores[label] = result.booster.predict(
            valid[features], num_iteration=result.booster.best_iteration
        )
        print()
        print(f"【{label}】特徴量 {len(features)}個  AUC {result.auc:.5f}")
        print(ml.format_ranking(ml.evaluate_ranking(valid, scores[label])))
        if label == "調教あり":
            importance = result.importance

    # 全体で潰れても、特定の条件だけ効くことはある。むしろ調教はそういう
    # 性質のデータなので、切り口ごとに見る。切り口は先に決めてあり、
    # データを見てから増やさない（増やせば必ず「効いた」切り口が見つかる）。
    print()
    print(workout_slices.format_slices(
        workout_slices.compare(
            valid, dataset.TARGET, scores["調教なし"], scores["調教あり"]
        )
    ))

    # モデルがそもそも調教を使っているか。使っていないなら、切り口を
    # 探す以前の問題（データが薄いか、特徴量の作り方が悪い）。
    used = [(n, g) for n, g in importance if n in workout_features.WORKOUT_FEATURES]
    total = sum(g for _, g in importance) or 1
    print()
    print("調教特徴量の寄与（gain・全体に占める割合）")
    for name, gain in used:
        print(f"  {name:<16}{gain:>12,}{gain / total:>8.2%}")
    print(f"  {'合計':<16}{sum(g for _, g in used):>12,}"
          f"{sum(g for _, g in used) / total:>8.2%}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """能力モデルを学習する。

    手置きの重みでは能力順位が市場の半分しか当たらなかったため、順位付けは
    学習に任せる。SKILL.md の観点は dataset.py の特徴量として残っている。
    """
    from keiba import dataset, ml

    meta_path = args.config_dir / "model.json"
    # 前回の AUC を model.json から読んで比べる形にしていたが、**あれは別の
    # 期間で測った数字**だった。検証窓は毎回ずらすので、比べているのは
    # 「モデルの良し悪し」ではなく「その期間の当てやすさ」になる。
    #
    # 実際に踏んだ。調教を入れた再学習が 0.78502 → 0.77478 で弾かれたが、
    # 旧モデルの検証は 25,895行、新しいほうは 11,240行と 2.3倍違っていて、
    # そもそも比較になっていなかった。
    #
    # 前のモデルを**今回と同じ検証行**で採点し直して比べる。
    previous_booster = ml.load(args.config_dir / "model.txt")

    import pandas as pd

    with Store(args.db) as store:
        # 検証期間より前だけで指数の基準を作る。ここを全期間にすると、
        # 報告する AUC が本番より良く出てしまう。
        df = dataset.prepare(store, speed_before=pd.Timestamp(str(args.valid_from)))
        result = ml.train(
            df, valid_from=args.valid_from,
            objective=getattr(args, "objective", "binary"),
        )
        print(result.report())

        valid = df[df["race_date"] >= str(args.valid_from)]
        scores = ml.predict(result.booster, valid)
        print()
        print(ml.format_ranking(ml.evaluate_ranking(valid, scores)))

        # 定期再学習で黙って悪いモデルに差し替わらないようにする。
        # 月1で自動実行する以上、誰も数字を見ないまま入れ替わる回が必ず来る。
        #
        # 比較は同じ検証行の上で行う。前のモデルにも今回の valid を採点させ、
        # そこで負けているときだけ止める。列は ml.predict がモデル自身の
        # feature_name() で選ぶので、特徴量を足した直後でもそのまま通る。
        # 前のモデルが今回の検証期間を学習済みなら、同じ行で比べても前の
        # モデルが有利になるだけ（見た答えで採点される）。その場合は比べない。
        previous_through = None
        if meta_path.exists():
            previous_through = json.loads(meta_path.read_text(encoding="utf-8")).get(
                "trained_through"
            )
        if previous_through and previous_through >= str(args.valid_from):
            log.info(
                "前のモデルは %s まで学習済みで、検証期間（%s〜）を見ている。"
                "同じ行での比較は公平でないので飛ばす", previous_through, args.valid_from,
            )
            previous_booster = None
            # 毎開催日の再学習では前のモデルが必ず検証期間を見ているので、
            # 上の比較は常に飛ぶ。代わりに下限で止める（データ欠けなどで
            # 壊れたモデルが黙って入るのを防ぐ）。実測は 0.76〜0.77。
            if result.auc is not None and result.auc < args.min_auc and not args.force:
                log.error(
                    "検証 AUC %.5f が下限 %.5f を下回ったので差し替えない",
                    result.auc, args.min_auc,
                )
                return 1
        if previous_booster is not None and not args.force:
            previous = ml.roc_auc(
                valid[dataset.TARGET].to_numpy(),
                ml.predict(previous_booster, valid),
            )
            if previous is None:
                log.warning("前のモデルを採点できなかった。比較を飛ばす")
            else:
                drop = previous - result.auc
                if drop > args.max_auc_drop:
                    log.error(
                        "同じ検証行で AUC %.5f（前）→ %.5f（新）。%.5f を超える"
                        "低下なので差し替えない。意図的に入れ替えるなら --force",
                        previous, result.auc, drop, args.max_auc_drop,
                    )
                    return 1
                log.info(
                    "同じ検証行で AUC %.5f（前）→ %.5f（新）／%+.5f",
                    previous, result.auc, -drop,
                )

        _check_score_separation(valid, scores, args.config_dir)
        # 止めどころと AUC は上で測った。本番には検証期間も学んだモデルを置く
        result = ml.refit(df, result, objective=getattr(args, "objective", "binary"))
        ml.save(result, args.config_dir / "model.txt", meta_path)
        log.info("モデルを差し替えた: %s", args.config_dir / "model.txt")
    return 0


def _check_score_separation(valid, scores, config_dir) -> None:
    """◎ の閾値がモデルのスケールに合っているかを確かめる。

    ## なぜ要るか

    min_score_separation は「スコア1位と4位の差」で、**モデルのスコアの
    スケールに依存する**。手置きスコア（中央値50前後）から学習モデルの
    確率×100（中央値20前後）へ切り替えたとき、この値だけ 6.0 のまま残り、
    **97%のレースが ◎** になっていた。その1位の勝率は全体平均と同じ。

    型でも例外でも捕まらず、予想は普通に出るので誰も気づかない。モデルを
    入れ替えるたびに起こりうるので、再学習のたびに機械で見張る。

    狙いは「◎ は4レースに1つくらい」。実測の75%点から外れていたら鳴らす。
    """
    import numpy as np
    import yaml

    work = valid[["race_id"]].copy()
    work["score"] = scores * 100
    seps = [
        s.iloc[0] - s.iloc[3]
        for _, g in work.groupby("race_id", observed=True)
        if len(s := g["score"].sort_values(ascending=False)) >= 4
    ]
    if not seps:
        return

    fitted = float(np.quantile(seps, 0.75))
    cfg = yaml.safe_load((config_dir / "weights.yml").read_text())
    current = float(cfg["confidence"]["min_score_separation"])
    share = float(np.mean(np.array(seps) >= current))

    log.info(
        "◎ の閾値: 設定 %.2f → ◎になる割合 %.0f%%（実測の75%%点は %.2f）",
        current, share * 100, fitted,
    )
    # 4レースに1つのつもりが半分以上、あるいは1割未満なら、もう区別として
    # 機能していない。数字を出すだけでは見落とすので警告にする。
    if not 0.10 <= share <= 0.50:
        log.warning(
            "::warning::◎ が %.0f%% のレースに付いている。モデルのスケールと"
            " 合っていない可能性が高い。weights.yml の min_score_separation を"
            " %.1f 付近へ直すこと",
            share * 100, fitted,
        )


def _ml_scores(store, config_dir, start, end) -> dict | None:
    """期間内の全レースぶんの ML スコアを作る。モデルが無ければ None。"""
    from keiba import dataset, ml

    import pandas as pd

    booster = ml.load(config_dir / "model.txt")
    if booster is None:
        return None
    # 指数の基準も期間開始より前だけで作る。種牡馬適性表と同じ理屈で、
    # 全期間から作ると「未来のコース水準を知って過去を予想する」ことになる。
    df = dataset.prepare(store, speed_before=pd.Timestamp(str(start)))
    window = df[(df["race_date"] >= str(start)) & (df["race_date"] <= str(end))].copy()
    if window.empty:
        return None
    window["p"] = ml.predict(booster, window)
    return {
        rid: dict(zip(g["umaban"], g["p"]))
        for rid, g in window.groupby("race_id", observed=True)
    }


def cmd_backtest(args: argparse.Namespace) -> int:
    """過去データに対してエンジンを回し、的中率と回収率を出す。"""
    weights = yaml.safe_load((args.config_dir / "weights.yml").read_text())
    if args.trio_shape:
        # 買い目の組み方を測るための上書き。weights.yml は触らない。
        weights["betting"]["trio_shape"] = args.trio_shape
        log.info("三連複の組み方: %s", args.trio_shape)
    with Store(args.db) as store:
        scores = None if args.no_model else _ml_scores(
            store, args.config_dir, args.start, args.end
        )
        if scores:
            log.info("学習モデルのスコアで採点する（%d レース）", len(scores))
        result = backtest.run(store, weights, args.start, args.end, ml_scores=scores)
    print(result.report())
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    with Store(args.db) as store:
        print(json.dumps(store.counts(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """引数パーサを組み立てる。

    実行から切り離してあるのは、ワークフローに書かれたコマンドが解釈できるかを
    テストから確かめるため。--help を足して確認する方法だと argparse が
    そこで正常終了してしまい、引数の誤りに到達しない。
    """
    parser = argparse.ArgumentParser(prog="keiba", description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--pedigree", type=Path, default=PEDIGREE_PATH)
    parser.add_argument("--workouts", type=Path, default=WORKOUT_PATH)
    parser.add_argument("--cache", type=Path, default=Path(".cache/keiba"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--lessons", type=Path, default=LESSONS_PATH)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backfill-races", help="期間内の中央レースを収集する")
    p.add_argument("--from", dest="start", type=_date, required=True)
    p.add_argument("--to", dest="end", type=_date, required=True)
    p.add_argument(
        "--repair", action="store_true",
        help="既にある日の、欠けているレースだけを取り直す",
    )
    p.add_argument(
        "--refill", action="store_true",
        help="既にあるレースの欠けた欄（馬場・枠・馬体重・着順）を db.netkeiba で埋める",
    )
    p.set_defaults(func=cmd_backfill_races)

    p = sub.add_parser("backfill-pedigree", help="出走馬の血統を収集する")
    p.add_argument("--limit", type=int, default=None, help="1回で引く頭数の上限")
    p.add_argument(
        "--offset", type=int, default=0, help="対象リストの先頭から飛ばす頭数（並列分割用）"
    )
    p.add_argument(
        "--newest-first", action="store_true",
        help="新しい馬（新馬・2歳）から引く。週次の運用用",
    )
    p.set_defaults(func=cmd_backfill_pedigree)

    p = sub.add_parser("eval-star", help="☆の選び方を学習外の期間で比べる（調教込み）")
    p.add_argument("--valid-from", type=_date, default=date(2026, 3, 28))
    p.add_argument("--test-from", type=_date, default=date(2026, 6, 27))
    p.set_defaults(func=cmd_eval_star)

    p = sub.add_parser("nk-login-check", help="netkeiba のログインが有料会員として効いているかを見る")
    p.add_argument("--race-id", default="202605041111")
    p.set_defaults(func=cmd_nk_login_check)

    p = sub.add_parser(
        "nk-entries", help="netkeiba の確定前の出馬表から馬名と馬IDを出す"
    )
    p.add_argument("race_ids", nargs="+")
    p.set_defaults(func=cmd_nk_entries)

    p = sub.add_parser(
        "longshot-workouts",
        help="人気薄の3着内率を追い切りの評価ごとに数える（件数と率だけ出す）",
    )
    p.add_argument("--since", type=_date, default=date(2024, 1, 1))
    p.set_defaults(func=cmd_longshot_workouts)

    p = sub.add_parser(
        "comment-value",
        help="厩舎コメントにモデルが取りこぼした情報が残っているか測る",
    )
    p.set_defaults(func=cmd_comment_value)

    p = sub.add_parser("health", help="有料データがその開催日ぶん入っているか数える")
    p.add_argument("--date", dest="day", type=_date, required=True)
    p.add_argument(
        "--strict", action="store_true",
        help="足りなければ exit 1 で落とす（収集のときに使う）",
    )
    p.add_argument("--floor", type=float, default=HEALTH_FLOOR)
    p.add_argument(
        "--refetch", action="store_true",
        help="有料データの無いレースを引き直してから数える",
    )
    p.set_defaults(func=cmd_health)

    p = sub.add_parser(
        "replay",
        help="過ぎた開催を、いまあるデータで予想し直して実際の予想と比べる",
    )
    p.add_argument("--date", dest="day", type=_date, required=True)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser(
        "collect-paid",
        help="今週の追い切りと厩舎コメントをレース単位で取る（要 netkeiba 有料）",
    )
    p.add_argument("--date", dest="day", type=_date, required=True)
    p.add_argument(
        "--days", type=int, default=1,
        help="この日から何日ぶんを対象にするか（土日をまとめて取るなら 2）",
    )
    p.set_defaults(func=cmd_collect_paid)

    p = sub.add_parser(
        "probe-race", help="1レースぶんを netkeiba から引けるか構造だけ見る"
    )
    p.add_argument("--date", dest="day", type=_date, required=True)
    p.add_argument("--venue-code", default="48", help="場コード（名古屋=48）")
    p.add_argument("--race-no", type=int, default=1)
    p.set_defaults(func=cmd_probe_race)

    p = sub.add_parser(
        "probe-workouts",
        help="今週の追い切りが取れない原因を切り分ける（表の見出しと件数だけを出す）",
    )
    p.add_argument("--limit", type=int, default=5, help="調べる頭数（既定 5）")
    p.add_argument(
        "--race-id", default=None,
        help="このレースの調教ページも見る（レース単位のページに今週ぶんが"
        " 載っているかの確認）",
    )
    p.set_defaults(func=cmd_probe_workouts)

    p = sub.add_parser("backfill-workouts", help="調教タイムを収集する（要 netkeiba 有料）")
    p.add_argument("--limit", type=int, default=None, help="1回で引く頭数の上限")
    p.add_argument(
        "--offset", type=int, default=0, help="対象リストの先頭から飛ばす頭数（並列分割用）"
    )
    p.add_argument(
        "--upcoming",
        action="store_true",
        help="今週の出走馬だけを引き直す（毎週の運用）。過去の一括収集と違い、"
        " 一度引いた馬も対象にする。調教は毎週更新され、21日より古いものは"
        " 特徴量として使われないため",
    )
    p.add_argument(
        "--fresh-days", type=int, default=10,
        help="--upcoming のとき、この日数以内の調教があれば引き直さない（既定 10）",
    )
    p.set_defaults(func=cmd_backfill_workouts)

    p = sub.add_parser(
        "eval-speed", help="タイム指数を足すと精度が動くかを並べて測る"
    )
    p.add_argument("--valid-from", type=_date, required=True)
    p.set_defaults(func=cmd_eval_speed)

    p = sub.add_parser(
        "strategy", help="勝ちそうな馬を素直に買った場合の実回収率を測る"
    )
    p.add_argument("--valid-from", type=_date, required=True)
    p.set_defaults(func=cmd_strategy)

    p = sub.add_parser(
        "chaos", help="荒れやすさが市場の形から読めるかを測る"
    )
    p.set_defaults(func=cmd_chaos)

    p = sub.add_parser(
        "edge", help="モデルと市場の乖離に妙味があるかを実払戻で測る"
    )
    p.add_argument("--valid-from", type=_date, required=True)
    p.add_argument(
        "--longshot-from", type=int, default=6, help="人気薄とみなす人気順"
    )
    p.set_defaults(func=cmd_edge)

    p = sub.add_parser(
        "eval-workouts", help="調教を足すと精度が動くかを並べて測る"
    )
    p.add_argument("--since", type=_date, required=True, help="測定に使う期間の開始日")
    p.add_argument("--valid-from", type=_date, required=True)
    p.add_argument(
        "--min-coverage", type=float, default=0.7,
        help="この割合まで調教が揃っていなければ測らない",
    )
    p.set_defaults(func=cmd_eval_workouts)

    p = sub.add_parser("build", help="raw から SQLite と種牡馬適性を作る")
    p.add_argument("--min-sire-runs", type=int, default=30)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("collect", help="開催日まわりのレースを取り込む")
    # --upcoming は JRA公式が公開している開催を全部取るので日付を取らない
    p.add_argument("--date", dest="day", type=_date, default=None)
    p.add_argument("--days-ahead", type=int, default=0, help="何日先まで取るか")
    p.add_argument(
        "--results", action="store_true", help="結果の入ったレースだけ残す（回顧用）"
    )
    p.add_argument(
        "--upcoming",
        action="store_true",
        help="JRA公式から発走前の出馬表を取る（--date は無視する）。"
        " db.netkeiba には発走前の race_id が存在しないため",
    )
    p.add_argument(
        "--from-jra",
        action="store_true",
        help="--results と併用。着順と払戻をJRA公式から取る。"
        " db.netkeiba は反映が遅く、開催当日には結果が出ていない",
    )
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("predict", help="指定日の全レースを予想する")
    p.add_argument("--date", dest="day", type=_date, required=True)
    p.add_argument(
        "--provisional",
        action="store_true",
        help="暫定予想。オッズ確定前（木曜など）に能力評価だけを出す。"
        " 買い目は組まず、当日の本予想で上書きする前提",
    )
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("review", help="指定日の予想に実結果を突き合わせる")
    p.add_argument("--date", dest="day", type=_date, required=True)
    p.add_argument(
        "--catch-up", action="store_true",
        help="照合しきれていない過去の開催日も拾い直す",
    )
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("train", help="能力モデルを学習する")
    p.add_argument(
        "--valid-from", type=_date, required=True,
        help="この日以降を検証に回す（時系列で切る。ランダム分割はしない）",
    )
    p.add_argument(
        "--max-auc-drop", type=float, default=0.005,
        help="前回モデルからのAUC低下がこれを超えたら差し替えない（既定 0.005）",
    )
    p.add_argument(
        "--min-auc", type=float, default=0.74,
        help="前回モデルと比べられないとき、検証AUCがこれ未満なら差し替えない（既定 0.74）",
    )
    p.add_argument(
        "--objective", choices=["binary", "lambdarank"], default="binary",
        help="binary は1頭ずつ独立に採点する。lambdarank はレースの中の順位を学習する",
    )
    p.add_argument(
        "--force", action="store_true",
        help="AUCが下がっていても差し替える",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("backtest", help="過去データで的中率・回収率を出す")
    p.add_argument(
        "--no-model", action="store_true", help="学習モデルを使わずルールベースで測る"
    )
    p.add_argument(
        "--trio-shape", choices=["axis", "box"], default=None,
        help="三連複の組み方を上書きして測る（既定は weights.yml）",
    )
    p.add_argument("--from", dest="start", type=_date, required=True)
    p.add_argument("--to", dest="end", type=_date, required=True)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("stats", help="投入済みデータの件数を表示する")
    p.set_defaults(func=cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
