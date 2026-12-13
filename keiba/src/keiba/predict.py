"""1開催日ぶんの予想を作り、ボードが読む JSON に落とす。

「全てのレースを記録する」という要求どおり、× で見送ったレースも payload に
残す。買わない判断も記録の一部であり、あとから「なぜ買わなかったか」を
辿れないと回顧ができない。
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from keiba import betting, confidence, engine
from keiba.features import build_features
from dataclasses import replace

from keiba.models import RaceCard
from keiba.store import Store, read_jsonl

log = logging.getLogger(__name__)

JST = timezone.utc  # 表示は日付単位なのでUTCのまま持ち、描画側で扱う


def predict_race(race_id: str, store: Store, weights: dict, sire_table: dict) -> dict | None:
    """1レースを予想して、そのまま JSON に落とせる dict を返す。"""
    card = store.load_card(race_id)
    if card is None:
        return None
    return predict_card(card, store, weights, sire_table)


def model_scores(
    store: Store,
    day: date,
    config_dir: Path,
    *,
    aptitude_weight: float = 0.0,
    aptitude_share: float = 0.0,
    notes: dict[str, dict[int, list[str]]] | None = None,
    aptitude: dict[str, dict[int, dict]] | None = None,
    factors: dict[str, dict[int, dict[str, float]]] | None = None,
) -> dict[str, dict[int, float]]:
    """その日の全出走馬に、学習モデルの3着以内確率を付ける。

    ## なぜ要るのか

    バックテストは `--no-model` を付けない限り学習モデルで採点している。
    一方、実際にボードへ出していた予想は `weights.yml` の手置きスコアだけで
    動いていた。**測っているものと出しているものが別だった**。

    タイム指数を足して AUC が上がったのも、調教を測っていたのも、すべて
    モデル側の話で、ボードには一度も届いていない。ここを繋いで初めて、
    集めたデータが予想に効く。

    モデルが無い・今日のレースが表に出ない場合は空を返す。呼び出し側は
    手置きスコアにそのまま落ちる。
    """
    from keiba import dataset, ml

    booster = ml.load(config_dir / "model.txt")
    if booster is None:
        log.warning(
            "%s が無い。手置きの重みで採点する（順位付けの精度は落ちる）",
            config_dir / "model.txt",
        )
        return {}

    # まだ結果の無いレースを含めて読む。内側 JOIN のままだと、これから走る
    # レースは results が無いという理由だけで1行も出てこない。
    df = dataset.prepare(store, include_unfinished=True)
    today = df[df["race_date"] == str(day)]
    if today.empty:
        log.warning("%s の行が特徴量の表に無い。手置きの重みで採点する", day)
        return {}

    today = today.copy()
    blanked = _blank_unknown_draw(today)
    today["p"] = ml.predict(booster, blanked)
    # 何を根拠にした点数かを6項目に分ける（毎レースの表に出す）
    parts = None
    if factors is not None:
        from keiba import factors as factor_mod

        parts = factor_mod.breakdown(booster, blanked)

    # 適性評価（aptitude_view）を掛ける。モデルだけでは印が人気順とほぼ同じに
    # なり、市場と違う結論を出せない。そのコース・回り・道悪・休み明け・
    # 位置取り・枠の実績を、数えた倍率としてモデルの確率に掛ける。
    if aptitude_weight or aptitude_share or notes is not None or aptitude is not None:
        from keiba import aptitude_view

        view = aptitude_view.attach(df)
        view = view.loc[today.index]
        if aptitude_weight:
            today["p"] = aptitude_view.adjust(today["p"], view, aptitude_weight)
            log.info("適性評価を重み %.2f で掛けた", aptitude_weight)
        if aptitude_share:
            today["p"] = aptitude_view.blend(today["p"], view, aptitude_share)
            log.info("順位の %.0f%% を適性で決めた", aptitude_share * 100)
        if parts is not None:
            from keiba import factors as factor_mod

            parts = factor_mod.add_aptitude_view(parts, view["apt_log"], aptitude_share)
        if notes is not None or aptitude is not None:
            for idx, row in view.iterrows():
                race_id, umaban = row["race_id"], int(row["umaban"])
                why = aptitude_view.reasons(row)
                if why and notes is not None:
                    notes.setdefault(race_id, {})[umaban] = why
                if aptitude is not None:
                    aptitude.setdefault(race_id, {})[umaban] = aptitude_view.summary(row)
    if parts is not None and factors is not None:
        for idx, row in parts.iterrows():
            race_id, umaban = today.at[idx, "race_id"], int(today.at[idx, "umaban"])
            factors.setdefault(race_id, {})[umaban] = {
                k: round(float(v), 3) for k, v in row.items()
            }
    scores = {
        race_id: dict(zip(group["umaban"], group["p"]))
        for race_id, group in today.groupby("race_id", observed=True)
    }
    log.info("学習モデルで採点: %d レース / %d頭", len(scores), len(today))
    return scores


# 枠順が決まって初めて意味を持つ列。枠順確定前の行は仮番号なので、
# ここを欠損にしてモデルに「枠は分からない」と渡す。
DRAW_COLUMNS = ("waku", "umaban", "draw_ratio", "pc_draw_x_front")


def _blank_unknown_draw(df):
    """枠が未確定（waku が空）の行の枠由来の列を欠損にした写しを返す。

    仮番号は出馬表の表示順（五十音順）でしかない。そのまま渡すと、
    モデルは「1番の馬」「大外の馬」として採点してしまう。
    """
    unknown = df["waku"].isna()
    if not unknown.any():
        return df
    out = df.copy()
    for col in DRAW_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype(float)
            out.loc[unknown, col] = float("nan")
    return out


# 穴（☆）は適性で選ぶ。2024-01〜2026-09 の6番人気以下 82,148頭で:
#
#   距離・回り・コースの＋が0個          3着内 7.5〜8.5%
#   ＋が2個以上・弱点なし               3着内 13.4〜14.8%（3年とも同じ水準）
#
# 弱点は、距離・回り・コースの－、位置取りの－（後ろからになりやすい）、
# 休み明けの好走歴なし。人気の確率ではなく、その馬の実績を根拠にする。
LONGSHOT_FROM = 6
STRENGTHS = {"距離", "回り", "コース"}
WEAKNESSES = {"距離", "回り", "コース", "位置", "休み明け"}


def longshot_candidates(horses, aptitude: dict[int, dict]) -> list:
    """適性の根拠がある人気薄。＋の数が多い順、同数ならスコア順。"""
    out = []
    for h in horses:
        a = aptitude.get(h.umaban)
        if not a or not h.market_popularity or h.market_popularity < LONGSHOT_FROM:
            continue
        plus = STRENGTHS & set(a.get("plus", []))
        if len(plus) >= 2 and not (WEAKNESSES & set(a.get("minus", []))):
            out.append((len(plus), h.score, h))
    return [h for _, _, h in sorted(out, key=lambda x: (-x[0], -x[1]))]


def pick_longshot_by_aptitude(horses, aptitude: dict[int, dict]) -> None:
    """☆ を、適性の根拠がある人気薄に付け替える。候補がいなければ触らない。"""
    cands = longshot_candidates(horses, aptitude)
    if not cands:
        return
    best = cands[0]
    if best.mark:
        return  # すでに印が付いている（拾えている）
    current = next((h for h in horses if h.mark == "☆"), None)
    if current is not None:
        current.mark = None
    best.mark = "☆"
    plus = "・".join(sorted(STRENGTHS & set(aptitude[best.umaban]["plus"])))
    best.reasons = [f"適性で選んだ穴（{plus}に好走実績・弱点なし）"] + best.reasons


def top3_prob(horses) -> float:
    """能力上位3頭の、モデルの3着内確率の合計（スコアは確率×100）。"""
    return sum(sorted((h.score for h in horses), reverse=True)[:3]) / 100


def is_solid(horses, bcfg: dict) -> bool:
    """堅いレースか。上位3頭の3着内確率の合計が閾値以上。

    2026-06-27〜09-21 の931R（モデルの学習外）で、この合計の上位1割
    （1.92以上・93R）は、上位4頭の三連複ボックス4点が的中46%・回収104%、
    上位3頭の1点が的中23%・回収163%。残り9割は4頭ボックスで的中7〜23%。
    「この3頭で来ると言えるなら安くても買う」をここで実装する。
    再学習で確率の尺度が変わったら閾値を測り直すこと。
    """
    th = bcfg.get("solid_top3_prob")
    return th is not None and top3_prob(horses) >= float(th)


def judge_by_longshot(grade, cands):
    """買うか見送るかを、適性の根拠がある穴がいるかで決める。

    2026-06-27〜09-21 の931R（モデルは学習に使っていない期間）で、印5頭の
    三連複ボックス（☆は適性で選び直し）を全レース買うと:

        適性の根拠がある穴がいるレース  433R  回収100%
        いないレース                    498R  回収 64%

    人気の組み合わせで決めていた見送り（上位3頭の人気和）は使わない。
    オッズ待ち（?）はそのまま。
    """
    if grade.grade == confidence.PENDING:
        return grade
    if cands:
        names = "・".join(h.horse_name for h in cands[:2])
        note = f"適性の根拠がある穴がいる（{names}）"
        # △ に落とすと穴枠の1日上限で黙って削られる。本線（○）として扱う
        g = grade.grade if grade.grade != confidence.SKIP else "○"
        # 人気の組み合わせによる説明（人気和など）は載せない。判断は適性でしている
        return replace(grade, grade=g, reason=note)
    return replace(
        grade, grade=confidence.SKIP,
        reason="適性の根拠がある穴がいないので見送り",
    )


def predict_card(
    card: RaceCard,
    store: Store,
    weights: dict,
    sire_table: dict,
    ml_scores: dict[int, float] | None = None,
    notes: dict[int, list[str]] | None = None,
    aptitude: dict[int, dict] | None = None,
) -> dict | None:
    """出馬表そのものから予想する。

    木曜の JRA 出馬表は枠順確定前で、馬番が空のまま返る。以前はそこで予想ごと
    捨てていたが、馬名も血統も騎手も揃っているので能力評価はできる。
    捨てていたのは「買い目を偽の馬番で組まないため」であって、印まで出せない
    理由は無い。

    枠順が未確定のときは、内部の突き合わせにだけ仮の通し番号を使い、
    **出力には馬番を載せず、買い目も組まない**。仮番号が券に化けないよう、
    ここで断ち切る。
    """
    race = card.race
    entries = card.live_entries()
    if len(entries) < 6:
        return None

    unconfirmed = any(e.umaban is None for e in entries)
    if unconfirmed:
        # 仮番号は engine と features の突き合わせにしか使わない。
        # 出馬表に並んでいる順（＝JRA の表示順）をそのまま振る。
        entries = [
            replace(e, umaban=i) if e.umaban is None else e
            for i, e in enumerate(entries, 1)
        ]
        log.info("%s: 枠順未確定。印だけ出して買い目は組まない", race.race_id)
        # DB 側も store.pseudo_numbered で同じ仮番号を振っている（取消を除いた
        # 表示順の通し番号）ので、モデルのスコアはそのまま突き合わせられる。
        # 以前はここで捨てていて、木曜の印は手置きの重みだけで付いていた。

    features = build_features(
        race, entries, store, sire_table, weights, as_of=race.race_date
    )
    horses = engine.run(
        features, {e.umaban: e for e in entries}, weights, ml_scores
    )
    # 適性の根拠（そのコースの成績・道悪など）を理由の先頭に出す
    for h in horses:
        if notes and h.umaban in notes:
            h.reasons = list(notes[h.umaban]) + h.reasons
    if aptitude:
        pick_longshot_by_aptitude(horses, aptitude)
    grade = confidence.grade(horses, weights)
    bcfg = weights.get("betting") or {}
    solid = ml_scores is not None and is_solid(horses, bcfg)
    if solid:
        grade = replace(
            grade, grade="○",
            reason=f"堅い（能力上位3頭の記録が抜けている・3着内確率の合計 {top3_prob(horses):.2f}）",
        )
    elif aptitude and bcfg.get("bet_only_with_longshot"):
        grade = judge_by_longshot(grade, longshot_candidates(horses, aptitude))
    # 8頭以下は券種だけ三連単に変える（利用者の指定）。買うか見送るかの
    # 判断は他のレースと同じ。見送りのレースまで買う形にはしない。
    small = len(entries) <= int(bcfg.get("trifecta_field_max", 0) or 0)
    if unconfirmed:
        tickets = []
    elif small:
        tickets = (
            [] if grade.grade in (confidence.SKIP, confidence.PENDING)
            else betting.small_field_trifecta(horses, bcfg["unit"])
        )
    elif solid:
        tickets = betting.solid_box(horses, int(bcfg.get("solid_box", 4)), bcfg["unit"])
    else:
        tickets = betting.build(horses, grade, weights)

    # 見送りの条件に当たるレースも、少額で買う（利用者の指定 2026-11-02:
    # 「500円内で買い目を出して」）。印上位4頭の三連複ボックス（4点・400円）。
    skip_box = int(bcfg.get("skip_box", 0) or 0)
    if skip_box and not unconfirmed and grade.grade == confidence.SKIP:
        tickets = [
            replace(t, rationale="見送り条件（印上位の三連複ボックス・少額）")
            for t in betting.solid_box(horses, skip_box, bcfg["unit"])
        ]
        grade = replace(grade, reason=grade.reason + f"。少額（{len(tickets) * bcfg['unit']}円）で印上位{skip_box}頭のボックス")

    # 展開は全頭共通の判断なので、1頭ぶんの理由から取り出して見出しにする
    pace_note = next(
        (r for f in features for r in f.reasons if "想定" in r and "ペース" in r), ""
    )

    return {
        "race_id": race.race_id,
        "venue": race.venue,
        "race_no": race.race_no,
        "name": race.name,
        "grade": race.grade,
        "race_class": race.race_class,
        "surface": race.surface,
        "distance": race.distance,
        "direction": race.direction,
        "going": race.going,
        "weather": race.weather,
        "post_time": race.post_time,
        "field_size": race.field_size,
        "post_positions_confirmed": not unconfirmed,
        "confidence": grade.grade,
        "confidence_reason": grade.reason,
        "popularity_sum": grade.popularity_sum,
        "separation": grade.separation,
        "expected_odds": grade.expected_odds,
        "pace": pace_note.split("・")[0].replace("想定", "") if pace_note else None,
        "horses": [
            {
                # 仮番号を本物として出さない。枠順が決まるまで馬番は無い。
                "umaban": None if unconfirmed else h.umaban,
                "name": h.horse_name,
                "mark": h.mark,
                "score": h.score,
                "style": h.style,
                "popularity": h.market_popularity,
                "odds": h.market_odds,
                "lone_front_runner": h.is_lone_front_runner,
                "reasons": h.reasons,
                # 適性の要約（回顧で「なぜ走ったか／なぜ拾えなかったか」を見る）
                "aptitude": (aptitude or {}).get(h.umaban),
            }
            for h in horses
        ],
        "bets": [
            {
                "type": t.bet_type,
                "combination": t.combination,
                "amount": t.amount,
                "why": t.rationale,
            }
            for t in tickets
        ],
        "spend": sum(t.amount for t in tickets),
        # 結果は review が後から埋める
        "result": None,
    }


# 予算を削る順序。◎ は最後まで守る。実測で最も回収率の高い帯なので、
# ここを削ったら期待値の一番良いところから捨てることになる。
TRIM_ORDER = ("△", "○", "◎")
LONGSHOT_GRADE = "△"


def apply_longshot_cap(races: list[dict], cfg: dict) -> list[str]:
    """穴枠（△）の1日上限を、本線とは別の財布として適用する。

    穴の帯は実測で回収率が本線より明確に低い（9-13が89.9%に対し14-19が63.3%、
    20-27が18.2%）。当たれば大きいので残すが、本線の予算を食わないよう
    財布を分ける。ここが混ざると、期待値の良い本線が穴に押し出される。
    """
    cap = cfg.get("longshot_daily_cap")
    if not cap:
        return []

    longshots = [r for r in races if r["confidence"] == LONGSHOT_GRADE and r["bets"]]
    spent = sum(r["spend"] for r in longshots)
    if spent <= cap:
        return []

    # 妙味の薄い（人気和の小さい）穴レースから落とす
    dropped = 0
    for race in sorted(longshots, key=lambda r: r["popularity_sum"]):
        if spent <= cap:
            break
        spent -= race["spend"]
        race["bets"] = []
        race["spend"] = 0
        race["budget_skipped"] = True
        dropped += 1
    return [f"穴枠を {dropped}R 見送り（穴枠上限 {cap:,}円）"] if dropped else []


def apply_daily_cap(races: list[dict], cfg: dict) -> list[str]:
    """1日の総額を上限に収める。

    開催日は36レースあり、1レース10点前後を素直に積むと簡単に数万円になる。
    削り方には順序があり、まず自信度の低いレースを最小単位へ落とし、それでも
    収まらなければ低いほうから買い目ごと落とす。◎ は最後まで守る。

    戻り値は何をしたかの記録（ボードとログに出す）。
    """
    cap = cfg.get("daily_cap")
    unit = cfg["unit"]
    if not cap:
        return []

    def total() -> int:
        return sum(r["spend"] for r in races)

    actions: list[str] = []
    if total() <= cap:
        return actions

    # 第1段: 自信度の低い順に、全点を最小単位へ落とす
    for grade in TRIM_ORDER:
        for race in races:
            if race["confidence"] != grade or not race["bets"]:
                continue
            if all(b["amount"] <= unit for b in race["bets"]):
                continue
            for bet in race["bets"]:
                bet["amount"] = unit
            race["spend"] = sum(b["amount"] for b in race["bets"])
        if total() <= cap:
            actions.append(f"{grade} までを最小単位に減額して上限に収めた")
            return actions
    actions.append("全レースを最小単位まで減額した")

    # 第2段: それでも超えるなら、低い自信度のレースから買い目ごと落とす
    for grade in TRIM_ORDER[:-1]:  # ◎ は落とさない
        dropped = 0
        for race in sorted(
            (r for r in races if r["confidence"] == grade and r["bets"]),
            key=lambda r: r["popularity_sum"],  # 妙味の薄いレースから捨てる
        ):
            if total() <= cap:
                break
            race["bets"] = []
            race["spend"] = 0
            race["budget_skipped"] = True
            dropped += 1
        if dropped:
            actions.append(f"{grade} を {dropped}R 見送り（予算上限）")
        if total() <= cap:
            return actions

    actions.append(f"◎ だけで上限を超えている（{total():,}円 > {cap:,}円）")
    return actions


def _workout_ranks(store: Store, day: date, within_days: int = 21) -> dict[str, str]:
    """馬ID → 直近の追い切りの評価（netkeiba の S/A/B/C/D）。"""
    since = (day - timedelta(days=within_days)).isoformat()
    try:
        rows = store.conn.execute(
            "SELECT horse_id, rank FROM horse_workouts"
            " WHERE workout_date < ? AND workout_date >= ?"
            " AND rank IS NOT NULL AND rank != ''"
            " ORDER BY workout_date",
            (day.isoformat(), since),
        ).fetchall()
    except Exception as exc:  # noqa: BLE001 — 調教が無くても予想は出す
        log.warning("調教の評価を読めない: %s", exc)
        return {}
    return {horse_id: rank for horse_id, rank in rows}  # 後の日付で上書き＝最新


def _append_workout_rank(payload: dict, card: RaceCard, ranks: dict[str, str]) -> None:
    """予想の文章の最後に、追い切りの評価を載せる（ユーザーの指定）。"""
    ids = {e.horse_name: e.horse_id for e in card.entries}
    for h in payload["horses"]:
        rank = ranks.get(ids.get(h["name"]) or "")
        if rank:
            h["reasons"] = list(h["reasons"] or []) + [f"調教評価 {rank}"]
            h["workout_rank"] = rank


def _attach_factors(
    payload: dict, card: RaceCard, values: dict[int, dict[str, float]] | None
) -> None:
    """馬ごとに6項目のレース内順位（1が一番良い）を付ける。

    枠順確定前は馬番が仮なので、馬名で突き合わせる（仮番号は
    store.pseudo_numbered と同じ振り方）。
    """
    from keiba import factors as factor_mod
    from keiba.store import pseudo_numbered

    if not values:
        return
    ranked = factor_mod.ranks(values)
    number = {e.horse_name: e.umaban for e in pseudo_numbered(card)}
    for h in payload["horses"]:
        u = number.get(h["name"])
        if u in ranked:
            h["factors"] = ranked[u]


def _model_trained_through(config_dir: Path | None) -> str | None:
    """モデルが学んだ最後のレース日。古い形式は検証開始の前日まで。"""
    if config_dir is None or not (config_dir / "model.json").exists():
        return None
    meta = json.loads((config_dir / "model.json").read_text(encoding="utf-8"))
    if meta.get("trained_through"):
        return meta["trained_through"]
    if meta.get("valid_from"):
        return (date.fromisoformat(meta["valid_from"]) - timedelta(days=1)).isoformat()
    return None


def predict_day(
    store: Store,
    weights: dict,
    sire_table: dict,
    day: date,
    *,
    provisional: bool = False,
    raw_dir: Path | None = None,
    config_dir: Path | None = None,
) -> dict:
    """その日の中央全レースを予想する。

    provisional=True は木曜など発走前の暫定運用。能力評価と印はそのまま出すが、
    買い目は組まない。オッズが確定していない段階の妙味判定はあてにならず、
    たまたま一部レースだけオッズが出ていると「一部だけ買い目が付く」という
    中途半端な出方をするため、金額に関わる部分は当日の本予想に一本化する。
    """
    # 枠順確定前の馬は DB に入れられない（馬番が entries の主キーなので）。
    # 暫定運用ではその馬こそ見たいので、生データから直に読む。ここを DB 経由に
    # したままだと、木曜は毎回「0レース」で終わる（実際そうなっていた）。
    cards: list[RaceCard] = []
    if provisional and raw_dir is not None:
        path = Path(raw_dir) / str(day.year) / f"{day.isoformat()}.jsonl.gz"
        if path.exists():
            cards = [c for c in read_jsonl(path) if c.race.race_date == day]
            log.info("%s: 生データから %d レース", day, len(cards))

    if not cards:
        cards = [
            card
            for card in (
                store.load_card(r[0])
                for r in store.conn.execute(
                    "SELECT race_id FROM races WHERE race_date = ? ORDER BY race_id",
                    (day.isoformat(),),
                )
            )
            if card is not None
        ]
        log.info("%s: %d レース", day, len(cards))

    # 学習モデルで能力を採点する。ここが無いと、バックテストで測っている
    # ものとボードに出るものが別になる。
    scores: dict[str, dict[int, float]] = {}
    notes: dict[str, dict[int, list[str]]] = {}
    aptitude: dict[str, dict[int, dict]] = {}
    factors: dict[str, dict[int, dict[str, float]]] = {}
    if config_dir is not None and cards:
        try:
            apt_cfg = weights.get("aptitude_view") or {}
            scores = model_scores(
                store, day, config_dir,
                aptitude_weight=float(apt_cfg.get("weight", 0.0)),
                aptitude_share=float(apt_cfg.get("share", 0.0)),
                notes=notes,
                aptitude=aptitude,
                factors=factors,
            )
        except (KeyError, ValueError) as exc:
            # 採点できなくても手置きの重みで予想自体は出せる。ただし黙って
            # 落ちると「モデルを繋いだつもりで繋がっていない」に戻るので残す。
            log.warning("モデルでの採点に失敗: %s（手置きの重みで続ける）", exc)

    ranks = _workout_ranks(store, day)
    races: list[dict] = []
    for card in cards:
        race_id = card.race.race_id
        try:
            payload = predict_card(
                card, store, weights, sire_table, scores.get(race_id),
                notes.get(race_id), aptitude.get(race_id),
            )
        except (AssertionError, KeyError, ValueError) as exc:
            log.warning("%s の予想に失敗: %s", race_id, exc)
            continue
        if payload:
            _append_workout_rank(payload, card, ranks)
            _attach_factors(payload, card, factors.get(race_id))
            races.append(payload)

    if provisional:
        # 暫定段階では金額に関わる判断をしない。印と能力評価だけを残す。
        for race in races:
            race["bets"] = []
            race["spend"] = 0
        budget_actions = []
    else:
        # 穴枠を先に財布ごと締めてから、全体の上限を当てる
        budget_actions = apply_longshot_cap(races, weights["betting"])
        budget_actions += apply_daily_cap(races, weights["betting"])
        for action in budget_actions:
            log.info("予算調整: %s", action)

    bet_races = [r for r in races if r["bets"]]
    return {
        "date": day.isoformat(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_version": weights["engine_version"],
        "provisional": provisional,
        # 何で採点したか。手置きと学習モデルでは順位付けの精度が違うので、
        # 後から回顧するときにこれが分からないと成績を比べられない。
        "scored_by": "model" if scores else "weights",
        # モデルが何日のレースまで学んだか。古いまま予想していないかを
        # ボードで見えるようにする。
        "model_trained_through": _model_trained_through(config_dir) if scores else None,
        "summary": {
            "races": len(races),
            "bet": len(bet_races),
            "skipped": len(races) - len(bet_races),
            "spend": sum(r["spend"] for r in races),
            "spend_main": sum(
                r["spend"] for r in races if r["confidence"] != LONGSHOT_GRADE
            ),
            "spend_longshot": sum(
                r["spend"] for r in races if r["confidence"] == LONGSHOT_GRADE
            ),
            "budget_actions": budget_actions,
            "by_confidence": {
                g: sum(1 for r in races if r["confidence"] == g)
                for g in ("◎", "○", "△", "×", "?")
            },
        },
        "races": races,
    }


def keep_started(payload: dict, data_dir: Path, now: datetime | None = None) -> int:
    """発走時刻を過ぎたレースは、前回の予想と買い目をそのまま残す。

    当日はオッズが出るのを待って朝に何度か予想を作り直す（2026-12-13 は
    9時過ぎまでオッズが出ず、作り直しが要った）。作り直しが発走後に終わると、
    もう買えない買い目に差し替わり、回顧がボードに出ていた買い目と食い違う。
    前回が暫定（木曜の下見）なら残さない。戻り値は残したレース数。
    """
    if payload.get("provisional") or not payload.get("races"):
        return 0
    path = data_dir / f"{payload['date']}.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if old.get("provisional"):
        return 0
    now = now or datetime.now(timezone(timedelta(hours=9)))
    old_races = {
        r["race_id"]: r for r in old.get("races", []) if isinstance(r, dict) and "race_id" in r
    }
    kept = 0
    for i, race in enumerate(payload["races"]):
        prev = old_races.get(race["race_id"])
        post = prev and prev.get("post_time")
        if not post:
            continue
        hh, mm = (int(x) for x in post.split(":"))
        start = datetime.fromisoformat(payload["date"]).replace(
            hour=hh, minute=mm, tzinfo=timezone(timedelta(hours=9))
        )
        if now >= start:
            payload["races"][i] = prev
            kept += 1
    if kept:
        races = payload["races"]
        s = payload["summary"]
        bet = [r for r in races if r["bets"]]
        s.update(
            bet=len(bet), skipped=len(races) - len(bet),
            spend=sum(r["spend"] for r in races),
            spend_main=sum(r["spend"] for r in races if r["confidence"] != LONGSHOT_GRADE),
            spend_longshot=sum(r["spend"] for r in races if r["confidence"] == LONGSHOT_GRADE),
            by_confidence={g: sum(1 for r in races if r["confidence"] == g)
                           for g in ("◎", "○", "△", "×", "?")},
        )
    return kept


def save_predictions(store: Store, payload: dict) -> None:
    """予想と買い目を DB にも残す。回顧のときに突き合わせる。"""
    for race in payload["races"]:
        store.conn.execute(
            "INSERT OR REPLACE INTO predictions"
            " (race_id, generated_at, engine_version, confidence, payload)"
            " VALUES (?,?,?,?,?)",
            (
                race["race_id"],
                payload["generated_at"],
                payload["engine_version"],
                race["confidence"],
                json.dumps(race, ensure_ascii=False),
            ),
        )
        for bet in race["bets"]:
            store.conn.execute(
                "INSERT OR REPLACE INTO bets"
                " (race_id, bet_type, combination, amount, rationale) VALUES (?,?,?,?,?)",
                (race["race_id"], bet["type"], bet["combination"], bet["amount"], bet["why"]),
            )
    store.conn.commit()


def write_day(payload: dict, data_dir: Path) -> Path:
    """1日ぶんの JSON を書き、日付インデックスを更新する。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / f"{payload['date']}.json"
    out.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    rebuild_index(data_dir)
    return out


def rebuild_index(data_dir: Path) -> Path:
    """ボードが最初に読む日付一覧。新しい順。"""
    days = []
    for path in sorted(data_dir.glob("[0-9]*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        days.append(
            {
                "date": data["date"],
                "races": data["summary"]["races"],
                "bet": data["summary"]["bet"],
                "spend": data["summary"]["spend"],
                "returned": data["summary"].get("returned"),
                "hits": data["summary"].get("hits"),
                # 暫定（木曜の下見）か本予想かをボードで区別できるようにする
                "provisional": data.get("provisional", False),
            }
        )

    index = data_dir / "index.json"
    index.write_text(
        json.dumps({"days": days}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return index
