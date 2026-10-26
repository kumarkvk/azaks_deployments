import io
import os
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from niftypred import config
from niftypred import data as D

# --------------------------------------------------------------------------- doubles


class Resp:
    def __init__(self, status=200, text="", content=b"", payload=None):
        self.status_code, self.text, self.content, self._payload = status, text, content, payload

    def json(self):
        return self._payload


class FakeHTTP:
    """Stands in for requests.Session: records every call and answers through `handler`."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.handler(url, params)


def scripted(*items):
    it = iter(items)

    def handler(url, params):
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    return handler


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(D.time, "sleep", lambda s: None)


# --------------------------------------------------------------------------- bar completeness and cleaning


def _bars(*days):
    return pd.DataFrame({"close": range(len(days))}, index=pd.to_datetime(list(days)))


@pytest.mark.parametrize(
    "now, kept",
    [
        (datetime(2026, 10, 23, 10, 0), 1),  # session still running
        (datetime(2026, 10, 23, 15, 44), 1),  # closed, but the provisional close is not published yet
        (datetime(2026, 10, 23, 15, 45), 2),
        (datetime(2026, 10, 23, 23, 0), 2),
        (datetime(2026, 10, 24, 9, 0), 2),  # a later calendar day: the last bar is a finished session
    ],
)
def test_drop_incomplete_bar_only_removes_todays_unfinished_bar(now, kept):
    assert len(D.drop_incomplete_bar(_bars("2026-10-22", "2026-10-23"), now)) == kept


def test_drop_incomplete_bar_handles_an_empty_frame():
    assert D.drop_incomplete_bar(_bars(), datetime(2026, 10, 23, 10, 0)).empty


def test_now_ist_is_timezone_aware_with_the_indian_offset():
    assert D.now_ist().utcoffset() == timedelta(hours=5, minutes=30)


def _raw_market():
    idx = pd.bdate_range("2025-03-03", periods=5)
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 102.0, 103.0],
            "high": [101.0, 101.0, 103.0, 103.0, 151.0],
            "low": [99.0, 99.5, 101.0, 102.5, 102.0],
            "close": [100.5, 101.2, 0.0, 102.0, 150.0],
            "vix": 14.0,
        },
        index=idx,
    )


def test_clean_market_repairs_bad_ohlc_and_drops_unusable_rows():
    raw = _raw_market()
    out = D.clean_market(raw.iloc[::-1])  # also sorts
    assert list(out.index) == [raw.index[0], raw.index[1], raw.index[3]]  # zero close and the 38% jump are gone
    assert out.loc[raw.index[1], "high"] == 101.2  # high below the close is lifted to it
    assert out.loc[raw.index[3], "low"] == 102.0  # low above open/close is pulled down
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all() and (out["low"] <= out[["open", "close"]].min(axis=1)).all()


@pytest.mark.parametrize("log_move, kept", [(0.18, True), (-0.18, True), (0.22, False), (-0.22, False)])
def test_clean_market_drops_only_close_to_close_jumps_beyond_twenty_percent_in_logs(log_move, kept):
    idx = pd.bdate_range("2025-03-03", periods=3)
    close = [100.0, 100.0, 100.0 * np.exp(log_move)]
    raw = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "vix": 14.0}, index=idx)
    assert (idx[2] in D.clean_market(raw).index) is kept


def test_clean_market_drops_rows_with_missing_prices():
    raw = _raw_market()
    raw.loc[raw.index[0], "open"] = np.nan
    assert raw.index[0] not in D.clean_market(raw).index


def test_flatten_collapses_multiindex_columns_and_leaves_plain_frames_alone():
    df = pd.DataFrame([[1.0, 2.0]], columns=pd.MultiIndex.from_product([["Open", "Close"], ["^NSEI"]]))
    assert list(D._flatten(df).columns) == ["Open", "Close"]
    plain = pd.DataFrame({"a": [1]})
    assert D._flatten(plain) is plain


def test_naive_dates_drop_timezone_and_time_of_day():
    idx = pd.DatetimeIndex(["2025-03-03 00:00:00+05:30", "2025-03-04 09:15:00+05:30"])
    assert list(D._naive_dates(idx)) == [pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-04")]


# --------------------------------------------------------------------------- market download and cache


def test_download_market_aligns_vix_to_sessions_and_limits_forward_fill(monkeypatch):
    sessions = pd.bdate_range("2025-03-03", periods=9)
    close = np.linspace(22_000.0, 22_080.0, 9)
    nifty = pd.DataFrame({"Open": close - 5, "High": close + 10, "Low": close - 10, "Close": close}, index=sessions.tz_localize("Asia/Kolkata"))
    repeated = nifty.iloc[[2]].copy()
    repeated["Close"] = 22_025.0  # a repeated session: the later print wins
    nifty = pd.concat([nifty.iloc[:3], repeated, nifty.iloc[3:]])
    vix = pd.DataFrame({"Close": [14.0, 14.5, 15.0, 15.5]}, index=sessions[:4].tz_localize("Asia/Kolkata"))  # VIX stops after the 4th session

    def download(ticker, **kwargs):
        df = nifty if ticker == config.NIFTY_TICKER else vix
        df = df.copy()
        df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])
        return df

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=download))
    m = D.download_market()
    assert m.index.tz is None and list(m.index) == list(sessions) and list(m.columns) == ["open", "high", "low", "close", "vix"]
    assert m.loc[sessions[2], "close"] == 22_025.0
    assert m["vix"].iloc[:7].tolist() == [14.0, 14.5, 15.0, 15.5, 15.5, 15.5, 15.5]  # at most 3 sessions are carried forward
    assert m["vix"].iloc[7:].isna().all()


def test_download_market_refuses_an_empty_download(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **k: pd.DataFrame()))
    with pytest.raises(RuntimeError, match="no data"):
        D.download_market()


@pytest.fixture
def market_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MARKET_CSV", tmp_path / "market.csv")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cached = pd.DataFrame(
        {"open": [1.0, 2.0], "high": [1.5, 2.5], "low": [0.5, 1.5], "close": [1.2, 2.2], "vix": [15.0, 16.0]},
        index=pd.to_datetime(["2025-03-03", "2025-03-04"]),
    )
    cached.to_csv(config.MARKET_CSV)
    return cached


def _boom(*args, **kwargs):
    raise ConnectionError("offline")


def test_load_market_serves_a_fresh_cache_without_downloading(market_cache, monkeypatch):
    monkeypatch.setattr(D, "download_market", _boom)
    out = D.load_market()
    assert list(out.index) == list(market_cache.index) and out["close"].tolist() == [1.2, 2.2]


def test_load_market_refresh_downloads_and_rewrites_the_cache(market_cache, monkeypatch):
    fresh = market_cache * 2
    monkeypatch.setattr(D, "download_market", lambda: fresh)
    assert D.load_market(refresh=True)["close"].tolist() == [2.4, 4.4]
    assert D._read_market(config.MARKET_CSV)["close"].tolist() == [2.4, 4.4]


def test_load_market_falls_back_to_a_stale_cache_when_the_download_fails(market_cache, monkeypatch, capsys):
    ten_hours_ago = time.time() - 10 * 3600
    os.utime(config.MARKET_CSV, (ten_hours_ago, ten_hours_ago))
    monkeypatch.setattr(D, "download_market", _boom)
    assert D.load_market()["close"].tolist() == [1.2, 2.2]
    assert "refresh failed" in capsys.readouterr().out


def test_load_market_raises_when_there_is_neither_a_cache_nor_a_download(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MARKET_CSV", tmp_path / "missing.csv")
    monkeypatch.setattr(D, "download_market", _boom)
    with pytest.raises(ConnectionError):
        D.load_market()


# --------------------------------------------------------------------------- NSE session


def _session(handler):
    s = D.NSESession()
    s._s = FakeHTTP(handler)
    return s


def test_get_json_warms_up_once_then_returns_the_payload():
    s = _session(scripted(Resp(200, "<html>"), Resp(200, '{"ok": true}', payload={"ok": True})))
    assert s.get_json("/api/x", {"a": 1}) == {"ok": True}
    assert s._s.calls == [(config.NSE_HOME + "/option-chain", None), (config.NSE_HOME + "/api/x", {"a": 1})]


def test_get_json_rewarms_and_retries_after_being_blocked():
    blocked = Resp(403, "<html>Access Denied</html>")
    s = _session(scripted(Resp(200, "<html>"), blocked, Resp(200, "<html>"), Resp(200, "[1]", payload=[1])))
    assert s.get_json("/api/x") == [1]
    assert [u.rsplit("/", 1)[-1] for u, _ in s._s.calls] == ["option-chain", "x", "option-chain", "x"]


@pytest.mark.parametrize(
    "bad, message",
    [(Resp(403, "<html>Denied</html>"), "HTTP 403"), (Resp(200, "<html>try later</html>"), "HTTP 200")],
)
def test_get_json_gives_up_after_the_retries(bad, message):
    warm = Resp(200, "<html>")
    s = _session(scripted(warm, bad, warm, bad, warm, bad))
    with pytest.raises(RuntimeError, match=f"/api/x: {message}"):
        s.get_json("/api/x")
    assert len(s._s.calls) == 6


def test_get_json_reports_network_errors_by_type():
    warm = Resp(200, "<html>")
    err = requests.ConnectionError("boom")
    s = _session(scripted(warm, err, warm, err, warm, err))
    with pytest.raises(RuntimeError, match="ConnectionError"):
        s.get_json("/api/x")


# --------------------------------------------------------------------------- bhavcopy URLs and parsing


def test_bhav_url_before_july_2024_is_the_legacy_archive_only():
    assert D._bhav_urls(date(2024, 6, 28)) == [
        "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/2024/JUN/fo28JUN2024bhav.csv.zip"
    ]


def test_bhav_urls_try_the_udiff_file_first_from_july_2024():
    new, old = D._bhav_urls(date(2024, 7, 1))
    assert new == "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_20240701_F_0000.csv.zip"
    assert old.endswith("/DERIVATIVES/2024/JUL/fo01JUL2024bhav.csv.zip")


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("bhav.csv", text)
    return buf.getvalue()


LEGACY_HEADER = "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"


def _legacy(instrument="OPTIDX", symbol="NIFTY", expiry="25-Jul-2019", strike=12000, typ="CE", close=150.5, volume=100, oi=5000):
    return f"{instrument},{symbol},{expiry},{strike},{typ},{close},{close},{close},{close},{close},{volume},1.0,{oi},10,01-Jul-2019,"


def _legacy_zip(*rows: str) -> bytes:
    return _zip("\n".join([LEGACY_HEADER, *rows]) + "\n")


def test_parse_legacy_bhavcopy_keeps_only_traded_nifty_options_near_expiry():
    out = D._parse_bhav(
        _legacy_zip(
            _legacy(strike=12000, typ="CE", close=150.5),
            _legacy(strike=12100, typ="PE", close=80.0),
            _legacy(strike=12400, typ="CE ", close=3.0),  # NSE pads some option types with a space
            _legacy(symbol="BANKNIFTY", strike=30000),
            _legacy(instrument="FUTIDX", strike=0, typ="XX"),
            _legacy(strike=12500, volume=0),  # nothing traded
            _legacy(strike=12600, close=0.0),
            _legacy(strike=12700, expiry="26-Sep-2019"),  # 87 days out
            _legacy(strike=12800, expiry="27-Jun-2019"),  # already expired
        )
    )
    assert list(out.columns) == D.OPTION_COLUMNS
    assert out["strike"].tolist() == [12000.0, 12100.0, 12400.0]
    assert out["type"].tolist() == ["CE", "PE", "CE"]
    assert out["close"].tolist() == [150.5, 80.0, 3.0]
    assert set(out["date"]) == {pd.Timestamp("2019-07-01")} and set(out["expiry"]) == {pd.Timestamp("2019-07-25")}


UDIFF_HEADER = "TradDt,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,SttlmPric,TtlTradgVol,OpnIntrst"


def _udiff(tp="IDO", symbol="NIFTY", expiry="2024-07-04", strike=24000.0, typ="CE", close=105.5, volume=2500, oi=5000):
    return f"2024-07-01,{tp},{symbol},{expiry},{strike},{typ},{close},{close},{close},{close},{close},{volume},{oi}"


def test_parse_udiff_bhavcopy_keeps_only_traded_nifty_options_near_expiry():
    text = "\n".join(
        [
            UDIFF_HEADER,
            _udiff(strike=24000.0, typ="CE"),
            _udiff(strike=24100.0, typ="PE", close=88.0),
            _udiff(symbol="BANKNIFTY", strike=51000.0),
            _udiff(tp="IDF", typ=""),  # a future
            _udiff(strike=24200.0, volume=0),
            _udiff(strike=24300.0, expiry="2024-12-26"),
        ]
    )
    out = D._parse_bhav(_zip(text + "\n"))
    assert list(out.columns) == D.OPTION_COLUMNS
    assert out["strike"].tolist() == [24000.0, 24100.0] and out["type"].tolist() == ["CE", "PE"]
    assert out["close"].tolist() == [105.5, 88.0]
    assert set(out["date"]) == {pd.Timestamp("2024-07-01")} and set(out["expiry"]) == {pd.Timestamp("2024-07-04")}


# --------------------------------------------------------------------------- bhavcopy download and cache


def _bhav_http(monkeypatch, handler):
    fake = FakeHTTP(handler)
    monkeypatch.setattr(D, "_local", SimpleNamespace(session=fake))
    return fake


def test_fetch_bhav_day_falls_back_to_the_legacy_file_when_udiff_is_missing(monkeypatch):
    legacy_url = D._bhav_urls(date(2024, 7, 2))[1]
    fake = _bhav_http(monkeypatch, lambda url, params: Resp(200, content=_legacy_zip(_legacy())) if url == legacy_url else Resp(404))
    assert len(D._fetch_bhav_day(date(2024, 7, 2))) == 1
    assert [u for u, _ in fake.calls] == D._bhav_urls(date(2024, 7, 2))


def test_fetch_bhav_day_before_the_udiff_cutover_asks_only_the_legacy_archive(monkeypatch):
    fake = _bhav_http(monkeypatch, lambda url, params: Resp(200, content=_legacy_zip(_legacy())))
    assert len(D._fetch_bhav_day(date(2019, 7, 1))) == 1
    assert [u for u, _ in fake.calls] == D._bhav_urls(date(2019, 7, 1))


def test_fetch_bhav_day_returns_none_on_a_market_holiday(monkeypatch):
    _bhav_http(monkeypatch, lambda url, params: Resp(404))
    assert D._fetch_bhav_day(date(2025, 1, 26)) is None


def test_fetch_bhav_day_does_not_mistake_server_errors_for_holidays(monkeypatch):
    fake = _bhav_http(monkeypatch, lambda url, params: Resp(500))
    with pytest.raises(RuntimeError, match="giving up"):
        D._fetch_bhav_day(date(2019, 7, 1))
    assert len(fake.calls) == 4  # four attempts at the only URL


def test_fetch_bhav_day_gives_up_on_network_errors(monkeypatch):
    def handler(url, params):
        raise requests.ConnectionError("down")

    _bhav_http(monkeypatch, handler)
    with pytest.raises(RuntimeError, match="giving up"):
        D._fetch_bhav_day(date(2019, 7, 1))


@pytest.fixture
def bhav_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BHAV_DIR", tmp_path / "bhav")
    monkeypatch.setattr(D, "OPTIONS_CSV", tmp_path / "nifty_options.csv.gz")
    (tmp_path / "bhav").mkdir()
    return tmp_path / "bhav"


def _day(d: str, strikes):
    return pd.DataFrame(
        {"date": pd.Timestamp(d), "expiry": pd.Timestamp("2025-03-13"), "strike": strikes, "type": "CE",
         "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "settle": 1.0, "volume": 10, "oi": 100}
    )


def test_download_bhavcopies_skips_cached_days_and_reports_holidays(bhav_dir, monkeypatch, capsys):
    cached, fresh, holiday, broken = (date(2025, 3, n) for n in (3, 4, 5, 6))
    D._day_path(cached).write_bytes(b"already here")
    seen = []

    def fake_fetch(d):
        seen.append(d)
        if d == holiday:
            return None
        if d == broken:
            raise RuntimeError("giving up on http://example")
        return _day("2025-03-04", [100.0])

    monkeypatch.setattr(D, "_fetch_bhav_day", fake_fetch)
    assert D.download_bhavcopies([cached, fresh, holiday, broken], workers=2) == (1, [holiday])
    assert sorted(seen) == [fresh, holiday, broken]  # the cached day is never requested
    assert D._day_path(fresh).exists() and not D._day_path(holiday).exists() and not D._day_path(broken).exists()
    assert "giving up" in capsys.readouterr().out  # a failed day is reported, not fatal


def test_consolidate_options_merges_sorts_and_skips_empty_days(bhav_dir):
    _day("2025-03-04", [100.0, 50.0]).to_csv(D._day_path(date(2025, 3, 4)), index=False, compression="gzip")
    _day("2025-03-03", [75.0]).to_csv(D._day_path(date(2025, 3, 3)), index=False, compression="gzip")
    pd.DataFrame(columns=D.OPTION_COLUMNS).to_csv(D._day_path(date(2025, 3, 5)), index=False, compression="gzip")

    merged = D.consolidate_options()
    assert merged["strike"].tolist() == [75.0, 50.0, 100.0]
    assert list(merged["date"].dt.strftime("%m-%d")) == ["03-03", "03-04", "03-04"]

    again = D.load_options_history()  # the merged file now exists and is read back
    assert again["strike"].tolist() == [75.0, 50.0, 100.0]
    assert pd.api.types.is_datetime64_any_dtype(again["date"]) and pd.api.types.is_datetime64_any_dtype(again["expiry"])


def test_consolidate_options_without_any_cache_is_an_error(bhav_dir):
    with pytest.raises(FileNotFoundError, match="update-data"):
        D.consolidate_options()
