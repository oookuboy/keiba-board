"""netkeiba の出馬表パーサ（JRA公式が 403 のときの代わり、2026-12-12）。

HTML は 2026-12-12 に Actions で見た構造をそのまま縮めたもの。
"""
from datetime import date

from keiba.sources import nk_card

ROW = """
<tr class="HorseList">
 <td class="Waku1 Txt_C"><span>1</span></td>
 <td class="Umaban1 Txt_C">{uma}</td>
 <td class="CheckMark Horse_Select">--</td>
 <td class="HorseInfo"><span class="HorseName"><a href="https://db.netkeiba.com/horse/{hid}">{name}</a></span></td>
 <td class="Barei Txt_C">牡2</td>
 <td class="Txt_C">56.0</td>
 <td class="Jockey"><a href="https://db.netkeiba.com/jockey/result/recent/00422/">▲内田博</a></td>
 <td class="Trainer"><span class="Label1">美浦</span><a href="https://db.netkeiba.com/trainer/result/recent/01093/">松永康</a></td>
 <td class="Weight">480<small>(+2)</small></td>
 <td class="Txt_R Popular"><span>---.-</span></td>
 <td class="Popular Popular_Ninki Txt_C"><span>**</span></td>
</tr>"""

PAGE = """<html><head><title>{title} 出馬表 | 2026年12月13日 中山11R レース情報(JRA) - netkeiba</title></head>
<body><div class="RaceList_NameBox">
<div class="RaceNum">11R</div><div class="RaceName">{title}</div>
<div class="RaceData01">15:25発走 / {course} / 天候:晴<span class="Icon_Weather"></span><span class="Item03">/ 馬場:良</span></div>
<div class="RaceData02"><span>5回</span><span>中山</span><span>4日目</span><span>サラ系３歳以上</span><span>{cls}</span><span>(国際)(特指)</span><span>別定</span><span>16頭</span><span>本賞金:4100,1600,1000,620,410万円</span></div>
</div><table class="Shutuba_Table">{rows}</table></body></html>"""


def _page(title="カペラＳ(G3)", course="ダ1200m (右)", cls="オープン"):
    rows = ROW.format(uma=1, hid="2024103738", name="カヤドーシュバルツ") + ROW.format(
        uma=2, hid="2024108242", name="クロスザナイル"
    )
    return PAGE.format(title=title, course=course, cls=cls, rows=rows)


def test_parse_shutuba_race_and_entries():
    card = nk_card.parse_shutuba(_page(), "202606050411")
    r = card.race
    assert r.race_date == date(2026, 12, 13)
    assert (r.venue, r.kai, r.nichi, r.race_no) == ("中山", 5, 4, 11)
    assert (r.surface, r.distance, r.direction) == ("ダ", 1200, "右")
    assert (r.grade, r.race_class) == ("GIII", "オープン")
    assert r.name == "カペラステークス"
    assert (r.going, r.weather, r.post_time, r.field_size, r.prize) == ("良", "晴", "15:25", 16, 4100)
    e = card.entries[0]
    assert (e.waku, e.umaban, e.horse_id, e.horse_name) == (1, 1, "2024103738", "カヤドーシュバルツ")
    assert (e.sex, e.age, e.weight_carried) == ("牡", 2, 56.0)
    assert (e.jockey, e.jockey_id) == ("内田博", "00422")
    assert (e.trainer, e.trainer_id, e.affiliation) == ("松永康", "01093", "美浦")
    assert (e.body_weight, e.body_weight_diff) == (480, 2)
    assert e.market_odds is None and not e.scratched


def test_class_from_meeting_line_without_grade():
    card = nk_card.parse_shutuba(
        _page(title="２歳未勝利", course="ダ1200m 右", cls="未勝利"), "202606050401"
    )
    assert (card.race.grade, card.race.race_class, card.race.name) == (None, "未勝利", "2歳未勝利")
    assert card.race.direction == "右"


def test_race_ids_and_odds():
    html = '<a href="../race/shutuba.html?race_id=202606050401">1R</a>' \
           '<a href="../race/shutuba.html?race_id=202644121201">地方</a>'
    assert nk_card.race_ids_on(html) == ["202606050401"]
    payload = '{"data":{"odds":{"1":{"01":["3.4","","2"],"02":["12.5","","5"]}}}}'
    assert nk_card.parse_odds(payload) == {1: (3.4, 2), 2: (12.5, 5)}
    assert nk_card.parse_odds("not json") == {}


def test_going_from_forecast():
    page = _page(title="常総S", course="芝1800m 右 A / 予報 稍重 / 直線：弱向風", cls="3勝クラス")
    page = page.replace(" / 天候:晴", "").replace("/ 馬場:良", "")
    card = nk_card.parse_shutuba(page, "202606050311")
    assert (card.race.going, card.race.surface, card.race.direction) == ("稍重", "芝", "右")
    assert card.race.name == "常総ステークス"


def test_short_jockey_name_is_same_person():
    from keiba.features import _same_person

    assert _same_person("石川 裕紀人", "石川裕紀")
    assert _same_person("佐々木大", "佐々木 大輔")
    assert _same_person("C.ルメール", "ルメール")
    assert not _same_person("横山 武史", "横山 和生")
    assert not _same_person("岩田 望来", "横山武史")
