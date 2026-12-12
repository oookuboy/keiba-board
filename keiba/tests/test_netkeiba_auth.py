"""netkeiba ログインの検証。

netkeiba は未ログインでも有料ページを 200 で返し、本文だけを
「スーパープレミアムコースからご利用頂けます」に差し替える。つまり
**ログインに失敗しても取得は成功する**。

この開発では「収集は成功・中身は空」を何度も踏んでいる（出馬表0件、
着順0件、予想0件）。同じ形を認証でも作らないよう、ログイン失敗が
例外になることをここで固定する。
"""

from __future__ import annotations

import pytest

from keiba.sources.http import Fetcher
from keiba.sources.netkeiba_auth import (
    LoginError,
    credentials,
    is_paywalled,
    login,
)


class FakeFetcher(Fetcher):
    """ネットワークに出ない Fetcher。返す HTML を差し替えられる。"""

    def __init__(self, verify_html: str) -> None:
        super().__init__(use_cache=False)
        self.verify_html = verify_html
        self.calls: list[tuple[str, str]] = []

    def fetch(self, url, *, method="GET", data=None, force=False):  # type: ignore[override]
        self.calls.append((method, url))
        if "action=auth" in url:
            return "<html>ok</html>"
        return self.verify_html


import pytest as _pytest


@_pytest.fixture(autouse=True)
def _login_enabled(monkeypatch, request):
    """ログインの手順そのものを試すテストでは、停止中のスイッチを外す。"""
    if request.node.name != "test_login_is_suspended_while_netkeiba_blocks_programs":
        monkeypatch.setattr("keiba.sources.netkeiba_auth.LOGIN_SUSPENDED", False)


def test_login_is_suspended_while_netkeiba_blocks_programs():
    """2026-12-12: netkeiba がプログラムからのログインを 403 で拒否。試さない。"""
    from keiba.sources import netkeiba_auth
    from keiba.sources.http import Fetcher

    assert netkeiba_auth.LOGIN_SUSPENDED
    assert netkeiba_auth.login(Fetcher(use_cache=False)) is False
    with _pytest.raises(netkeiba_auth.LoginError):
        netkeiba_auth.login(Fetcher(use_cache=False), required=True)


def test_no_credentials_runs_anonymously(monkeypatch) -> None:
    """認証情報が無ければ、落とさず無料範囲で動く。"""
    monkeypatch.delenv("NETKEIBA_EMAIL", raising=False)
    monkeypatch.delenv("NETKEIBA_PASSWORD", raising=False)
    assert credentials() is None
    assert login(FakeFetcher("")) is False


def test_missing_credentials_can_be_made_fatal(monkeypatch) -> None:
    """有料データが前提の処理では、認証情報が無い時点で落とせること。"""
    monkeypatch.delenv("NETKEIBA_EMAIL", raising=False)
    monkeypatch.delenv("NETKEIBA_PASSWORD", raising=False)
    with pytest.raises(LoginError):
        login(FakeFetcher(""), required=True)


def test_failed_login_raises_instead_of_continuing(monkeypatch) -> None:
    """ログインできていないのに続行しない。

    ここが通ってしまうと、伏せ字のページを延々と取り込んで
    「調教タイム0件」のデータが静かに積み上がる。
    """
    monkeypatch.setenv("NETKEIBA_EMAIL", "someone@example.com")
    monkeypatch.setenv("NETKEIBA_PASSWORD", "wrong")
    fetcher = FakeFetcher("<html>ログインしてください</html>")

    with pytest.raises(LoginError):
        login(fetcher)
    # 失敗したら名前空間を戻す。会員用キャッシュに未ログインの中身を残さない
    assert fetcher.cache_namespace == ""


def test_successful_login_switches_cache_namespace(monkeypatch) -> None:
    """成功したらキャッシュを分ける。

    分けないと、ログイン前に取った伏せ字のページがキャッシュから返り続け、
    ログインした意味が無くなる。
    """
    monkeypatch.setenv("NETKEIBA_EMAIL", "someone@example.com")
    monkeypatch.setenv("NETKEIBA_PASSWORD", "right")
    fetcher = FakeFetcher("<html>マイページ ログアウト</html>")
    fetcher.session.cookies.set("nkauth", "x", domain=".netkeiba.com")

    assert login(fetcher) is True
    assert fetcher.cache_namespace == "auth"


def test_password_is_never_put_in_the_error(monkeypatch) -> None:
    """例外メッセージにパスワードを載せない。ログに残る。"""
    monkeypatch.setenv("NETKEIBA_EMAIL", "someone@example.com")
    monkeypatch.setenv("NETKEIBA_PASSWORD", "hunter2-secret")
    with pytest.raises(LoginError) as exc:
        login(FakeFetcher("<html>会員登録</html>"))
    assert "hunter2-secret" not in str(exc.value)


def test_paywall_is_detected() -> None:
    """有料の壁を見分けられること。収集時にも使う。

    ここを間違えると両方向に損をする。壁を見逃せば空データが静かに溜まり、
    壁だと誤判定すれば課金したのに使わない。実際に後者を踏んだ。
    """
    assert is_paywalled("※スーパープレミアムコースからご利用頂けます")
    assert not is_paywalled("<table><tr><td>栗東CW 82.4</td></tr></table>")


def test_pricing_table_is_still_a_paywall() -> None:
    """料金案内ページを「表があるから中身が取れた」と誤判定しないこと。

    未ログインで有料ページを開くと「プレミアムサービス案内」へ飛ばされる。
    このページは料金比較の表を97行持っており、表の有無だけで見ると
    「取れている」と誤判定する。
    """
    html = (
        "<html><head><title>プレミアムサービス案内 - netkeiba</title></head>"
        "<body><table><tr><th>コース</th></tr>"
        "<tr><td>マスター 4,980円/月</td></tr></table></body></html>"
    )
    assert is_paywalled(html)


def test_member_page_keeps_its_upsell_links() -> None:
    """会員ページに残る課金導線で壁だと誤判定しないこと。

    ログイン後のページにも「プレミアム」への導線はヘッダに残る。文言だけで
    見ていたため、調教タイムの表が出ているのに壁だと判定していた。
    """
    html = (
        "<html><body><a href='/?pid=premium'>プレミアム登録</a>"
        "<table class='nk_tb_common'>"
        "<tr><th>日付</th><th>調教タイム</th></tr>"
        "<tr><td>2026/08/06</td><td>82.4</td></tr></table></body></html>"
    )
    assert not is_paywalled(html)


def test_member_fixtures_are_not_committable() -> None:
    """会員ページのHTMLが公開リポジトリに入らないこと。

    ログイン後のページはヘッダにアカウント名やメールアドレスを含む。
    このリポジトリは公開なので、コミットすると漏れる。gitignore で塞ぐ。

    以前ここは fixtures/member/ を見ていたが、probe の実際の出力先は
    fixtures/probe/member/ だった。存在しないパスを見ていたので通り続け、
    その裏で4回コミットしていた。**実際の出力先**を書くこと。
    """
    import pathlib
    import subprocess

    repo = pathlib.Path(__file__).parents[2]
    target = "keiba/tests/fixtures/probe/member/kyusya_comment_0.html"
    result = subprocess.run(
        ["git", "check-ignore", target],
        cwd=repo, capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"{target} が gitignore されていない。会員ページを公開リポジトリへ"
        " コミットするとアカウント情報が漏れる"
    )


def test_no_committed_fixture_carries_account_information() -> None:
    """コミット済みのフィクスチャにアカウント情報が無いこと。

    gitignore のパスを1つ守るテストでは足りなかった。ログインすると会員
    ページに限らず**あらゆるページ**のヘッダにニックネームが入るため、
    一覧ページ経由でも漏れていた。

    パスを当てにいくのをやめ、実際に追跡されているファイルを全部見る。
    こうしておけば、次に置き場所が変わっても気づける。
    """
    import pathlib
    import subprocess

    repo = pathlib.Path(__file__).parents[2]
    tracked = subprocess.run(
        ["git", "ls-files", "keiba/tests/fixtures"],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.split()

    markers = ("header_nickname", "findfriends.jp/img/profile")
    guilty = []
    for name in tracked:
        path = repo / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(m in text for m in markers):
            guilty.append(name)

    assert not guilty, (
        "ログイン後のヘッダ（アカウント名・プロフィール画像）を含むファイルが"
        f" コミットされている: {guilty[:5]}"
    )


def test_scrub_removes_the_logged_in_header() -> None:
    """書き出す前にアカウント情報を落とせること。

    gitignore のパス指定は綴りを間違えれば黙って効かなくなる。実際にそれで
    漏らした。パスに頼らず、書き出す直前に必ず落とす側の保険をここで固定する。
    """
    from keiba.probe import scrub_account

    # 履歴の洗浄でこのテストごと書き換えられて、何も確かめない状態に
    # なっていたことがある。入力も組み立てて作る。
    nickname = "だれかの表示名"
    html = (
        '<span class="' + "header_nickname" + '">' + nickname + "</span>"
        '<img src="https://cdnv2.findfriends.jp/img/profile/15/1234_4.jpg?897" />'
        "<a>someone@example.com</a>"
        '<table class="race_table_01"><tr><td>栗東CW 82.4</td></tr></table>'
    )
    out = scrub_account(html)
    assert nickname not in out
    assert "findfriends.jp" not in out
    assert "someone@example.com" not in out
    assert "82.4" in out, "本文の表は残すこと"


def test_structure_summary_hides_cell_contents() -> None:
    """構造の要約に本文を含めないこと。

    Actions のログは公開リポジトリでは誰でも読める。表のクラス名と見出しは
    パーサを書くのに要るが、セルの中身を出す必要は無い。
    """
    from keiba.probe import _table_structure

    html = """
    <html><body>
      <div class="user">oookuboy@example.com でログイン中</div>
      <table class="race_table_01">
        <tr><th>日付</th><th>コース</th><th>タイム</th></tr>
        <tr><td class="d">2026/08/05</td><td class="c">栗東CW</td><td>82.4</td></tr>
      </table>
    </body></html>
    """
    dumped = str(_table_structure(html))
    assert "race_table_01" in dumped, "クラス名は要る"
    assert "日付" in dumped, "列見出しは要る"
    assert "oookuboy@example.com" not in dumped
    assert "栗東CW" not in dumped, "セルの中身を出さない"
    assert "82.4" not in dumped


def test_extracted_tables_carry_no_account_information() -> None:
    """会員ページから切り出す表に、アカウント情報を混ぜないこと。

    パーサを手元でテストするには実物の表が要るが、ページ全体はヘッダに
    アカウント名とメールアドレスを持つ。データ表だけを採り、レイアウト用の
    table は落とす。
    """
    from keiba.probe import _extract_tables

    html = """
    <html><body>
      <table class="header_nav">
        <tr><th>ようこそ</th></tr>
        <tr><td>oookuboy@example.com さん</td></tr>
      </table>
      <table class="nk_tb_common db_table_01">
        <tr><th>日付</th><th>調教タイム</th></tr>
        <tr><td>2026/08/06</td><td class="TrainingTimeData">82.4</td></tr>
      </table>
    </body></html>
    """
    out = _extract_tables(html)
    assert "82.4" in out, "データ表は残すこと"
    assert "oookuboy@example.com" not in out
    assert "ようこそ" not in out, "レイアウト用の table を持ち込まない"


def test_extraction_bails_out_when_an_address_survives() -> None:
    """データ表の中にメールアドレスが残るなら、切り出しごと見送ること。

    公開リポジトリに置くものなので、判断に迷ったら出さない側に倒す。
    """
    from keiba.probe import _extract_tables

    html = """
    <html><body><table class="nk_tb_common">
      <tr><th>日付</th></tr>
      <tr><td>連絡先 someone@example.com</td></tr>
    </table></body></html>
    """
    assert _extract_tables(html) == ""


def test_cache_namespace_changes_the_key() -> None:
    """名前空間が違えばキャッシュのパスも違うこと。"""
    anon = Fetcher(use_cache=False)
    auth = Fetcher(use_cache=False, cache_namespace="auth")
    url = "https://db.netkeiba.com/?pid=horse_training&id=1"
    assert anon._cache_path(url, "GET", "") != auth._cache_path(url, "GET", "")


def test_rejected_login_is_not_taken_for_success(monkeypatch) -> None:
    """投稿がログイン画面のまま返り、クッキーも無いなら失敗。

    「ログアウト」の語は未ログインのページにも出る。語だけで判定していたので、
    2026-10-30〜31 はログインを弾かれているのに「ログインした」と出て、
    無料会員向けのページを取り込んでいた（調教 304頭中40頭）。
    """
    monkeypatch.setenv("NETKEIBA_EMAIL", "someone@example.com")
    monkeypatch.setenv("NETKEIBA_PASSWORD", "pw")

    class Rejecting(FakeFetcher):
        def fetch(self, url, *, method="GET", data=None, force=False):  # type: ignore[override]
            if method == "POST":
                return "<html><title>ログイン - netkeiba</title>パスワード</html>"
            return self.verify_html

    with pytest.raises(LoginError):
        login(Rejecting("<html>ログアウト マイページ</html>"))


def test_hidden_fields_come_from_the_login_form():
    """2026-12-12: 画面を経ずに送ると 403。隠し項目（mem_tp など）を画面から取って添える。"""
    from keiba.sources.netkeiba_auth import _hidden_fields

    html = """
    <form action="//www.netkeiba.com/"><input type="hidden" name="pid" value="search">
      <input name="word"></form>
    <form action="https://regist.netkeiba.com/" method="post">
      <input type="hidden" name="pid" value="login"><input type="hidden" name="action" value="auth">
      <input type="hidden" name="rtn_url" value=""><input type="hidden" name="mem_tp" value="1">
      <input type="text" name="login_id"><input type="password" name="pswd"></form>"""
    assert _hidden_fields(html) == {"pid": "login", "action": "auth", "rtn_url": "", "mem_tp": "1"}
