from datetime import date, datetime, timedelta, timezone
from io import StringIO
import math
import re
import threading
import time
import baostock as bs
import numpy as np
import pandas as pd
import akshare as ak
import requests
from bs4 import BeautifulSoup
from app.config import settings
try:
    import jqdatasdk as jq
except ImportError:
    jq = None
try:
    import tushare as ts
except ImportError:
    ts = None


COLUMN_MAP = {
    "日期": "trade_date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "换手率": "turnover_rate",
    "涨跌幅": "pct_change",
}

CHINA_TIMEZONE = timezone(timedelta(hours=8))
INDUSTRY_FLOW_PERIODS = {
    "1d": "即时",
    "3d": "3日排行",
    "5d": "5日排行",
    "10d": "10日排行",
    "20d": "20日排行",
}
_EASTMONEY_COOLDOWN_SECONDS = (300, 600, 1200, 2400)
_EASTMONEY_MIN_INTERVAL_SECONDS = 1.0
_eastmoney_state_lock = threading.Lock()
_eastmoney_request_lock = threading.Lock()
_eastmoney_cooldown_until = 0.0
_eastmoney_failure_streak = 0
_eastmoney_last_request_at: float | None = None
_baostock_request_lock = threading.Lock()
_joinquant_request_lock = threading.Lock()
_joinquant_authenticated = False
_tushare_request_lock = threading.Lock()

PROVIDER_LABELS = {
    "tushare": "Tushare",
    "eastmoney": "东方财富",
    "tencent": "腾讯",
    "baostock": "BaoStock",
    "joinquant": "聚宽",
    "sina": "新浪",
}
_SINA_INDUSTRY_CACHE_SECONDS = 600
_BAOSTOCK_INDUSTRY_CACHE_SECONDS = 6 * 60 * 60
_industry_cache_lock = threading.Lock()
_sina_industry_cache: tuple[float, pd.DataFrame] | None = None
_baostock_industry_cache: tuple[float, pd.DataFrame] | None = None


class EastmoneyCircuitOpenError(RuntimeError):
    """Raised when Eastmoney calls are skipped during the rate-limit cooldown."""


class IntradayDataUnavailableError(RuntimeError):
    """Raised when every configured intraday provider fails."""


def _looks_like_eastmoney_rate_limit(error: Exception) -> bool:
    message = f"{type(error).__name__}: {error}".lower()
    markers = (
        "rate limit",
        "rate limited",
        "too many requests",
        "请求过于频繁",
        "短时间内请求过多",
        "当前 ip 被临时限流",
        "当前ip被临时限流",
        "remote end closed connection without response",
        "remotedisconnected",
        "connection reset by peer",
        "远程主机强迫关闭",
    )
    return (
        any(marker in message for marker in markers)
        or re.search(r"\b429\b", message) is not None
        or (
            "push2" in message
            and ("disconnect" in message or "断开" in message)
        )
    )


def _eastmoney_cooldown_message() -> str:
    remaining = max(1, math.ceil(_eastmoney_cooldown_until - time.monotonic()))
    minutes, seconds = divmod(remaining, 60)
    duration = f"{minutes}分{seconds:02d}秒" if minutes else f"{seconds}秒"
    return f"东方财富疑似触发限流，已暂停请求，预计{duration}后自动恢复；等待期间不会重试该数据源"


def _call_eastmoney(fetch):
    global _eastmoney_cooldown_until, _eastmoney_failure_streak
    global _eastmoney_last_request_at

    with _eastmoney_request_lock:
        with _eastmoney_state_lock:
            if time.monotonic() < _eastmoney_cooldown_until:
                raise EastmoneyCircuitOpenError(_eastmoney_cooldown_message())

        now = time.monotonic()
        if _eastmoney_last_request_at is not None:
            wait = (
                _eastmoney_last_request_at
                + _EASTMONEY_MIN_INTERVAL_SECONDS
                - now
            )
            if wait > 0:
                time.sleep(wait)
        _eastmoney_last_request_at = time.monotonic()

        try:
            result = fetch()
        except Exception as exc:
            if _looks_like_eastmoney_rate_limit(exc):
                with _eastmoney_state_lock:
                    cooldown_index = min(
                        _eastmoney_failure_streak,
                        len(_EASTMONEY_COOLDOWN_SECONDS) - 1,
                    )
                    cooldown = _EASTMONEY_COOLDOWN_SECONDS[cooldown_index]
                    _eastmoney_failure_streak += 1
                    _eastmoney_cooldown_until = time.monotonic() + cooldown
                    message = _eastmoney_cooldown_message()
                raise EastmoneyCircuitOpenError(f"{message}。原始错误：{exc}") from exc
            raise

        with _eastmoney_state_lock:
            _eastmoney_cooldown_until = 0.0
            _eastmoney_failure_streak = 0
        return result


def _call_baostock_with_session(fetch):
    with _baostock_request_lock:
        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {login.error_msg}")
        try:
            return fetch()
        finally:
            bs.logout()


def _baostock_result_frame(result) -> pd.DataFrame:
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock query failed: {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    return pd.DataFrame(rows, columns=result.fields)


def _call_baostock(fetch) -> pd.DataFrame:
    return _call_baostock_with_session(
        lambda: _baostock_result_frame(fetch())
    )


def _baostock_stock_code(symbol: str) -> str:
    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"Invalid A-share symbol for BaoStock: {symbol}")
    market = "sh" if symbol.startswith("6") else "sz"
    return f"{market}.{symbol}"


def _baostock_adjustflag() -> str:
    adjustment = settings.akshare_adjust.lower()
    if adjustment in {"qfq", "2"}:
        return "2"
    if adjustment in {"hfq", "1"}:
        return "1"
    if adjustment in {"", "none", "3"}:
        return "3"
    raise ValueError(f"Unsupported BaoStock adjustment setting: {settings.akshare_adjust}")


def _baostock_date(value: str) -> str:
    return pd.to_datetime(value).strftime("%Y-%m-%d")


def _joinquant_adjust() -> str:
    adjustment = settings.akshare_adjust.lower()
    if adjustment in {"qfq", "2"}:
        return "pre"
    if adjustment in {"hfq", "1"}:
        return "post"
    if adjustment in {"", "none", "3"}:
        return "none"
    raise ValueError(f"Unsupported JoinQuant adjustment setting: {settings.akshare_adjust}")


def _joinquant_security(symbol: str) -> str:
    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"Invalid A-share symbol for JoinQuant: {symbol}")
    market = "XSHG" if symbol.startswith("6") else "XSHE"
    return f"{symbol}.{market}"


def _joinquant_index_security(index_code: str) -> str:
    if index_code.startswith("000"):
        return f"{index_code}.XSHG"
    if index_code.startswith("399"):
        return f"{index_code}.XSHE"
    raise ValueError(f"Unsupported JoinQuant index code: {index_code}")


def _call_joinquant(fetch):
    global _joinquant_authenticated
    if jq is None:
        raise RuntimeError("JoinQuant SDK is not installed")
    if not settings.joinquant_username or not settings.joinquant_password:
        raise RuntimeError("JoinQuant credentials are not configured")

    with _joinquant_request_lock:
        if not _joinquant_authenticated:
            auth_result = jq.auth(
                settings.joinquant_username,
                settings.joinquant_password,
            )
            if isinstance(auth_result, tuple):
                authenticated = bool(auth_result[0])
                auth_message = auth_result[1] if len(auth_result) > 1 else ""
            else:
                authenticated = bool(auth_result)
                auth_message = ""
            if not authenticated:
                raise RuntimeError(f"JoinQuant authentication failed: {auth_message or 'unknown error'}")
            _joinquant_authenticated = True
        return fetch()


def _call_tushare(fetch):
    if ts is None:
        raise RuntimeError("Tushare SDK is not installed")
    if not settings.tushare_token:
        raise RuntimeError("Tushare token is not configured")
    with _tushare_request_lock:
        ts.set_token(settings.tushare_token)
        return fetch()


def _tushare_stock_code(symbol: str) -> str:
    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"Invalid A-share symbol for Tushare: {symbol}")
    if symbol.startswith("6"):
        suffix = "SH"
    elif symbol.startswith(("4", "8", "9")):
        suffix = "BJ"
    else:
        suffix = "SZ"
    return f"{symbol}.{suffix}"


def _tushare_index_code(index_code: str) -> str:
    if index_code.startswith("000"):
        return f"{index_code}.SH"
    if index_code.startswith("399"):
        return f"{index_code}.SZ"
    raise ValueError(f"Unsupported Tushare index code: {index_code}")


def _tushare_adjust() -> str | None:
    adjustment = settings.akshare_adjust.lower()
    if adjustment in {"qfq", "2"}:
        return "qfq"
    if adjustment in {"hfq", "1"}:
        return "hfq"
    if adjustment in {"", "none", "3"}:
        return None
    raise ValueError(f"Unsupported Tushare adjustment setting: {settings.akshare_adjust}")


def latest_completed_daily_end_date(now: datetime | None = None) -> str:
    current = now or datetime.now(CHINA_TIMEZONE)
    if current.tzinfo is None:
        current = current.replace(tzinfo=CHINA_TIMEZONE)
    else:
        current = current.astimezone(CHINA_TIMEZONE)
    completed_today = (current.hour, current.minute) >= (15, 5)
    end_date = current.date() if completed_today else current.date() - timedelta(days=1)
    return end_date.strftime("%Y%m%d")


def fetch_daily_bars(symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    """Fetch daily bars from Eastmoney, Tushare, Tencent, BaoStock, or JoinQuant."""
    start = start_date or settings.data_start_date
    end = end_date or settings.data_end_date or date.today().strftime("%Y%m%d")
    fallback_providers = (
        (
            "eastmoney",
            lambda: _call_eastmoney(
                lambda: ak.stock_zh_a_hist_em(
                    symbol=symbol,
                    period="daily",
                    start_date=start,
                    end_date=end,
                    adjust=settings.akshare_adjust,
                )
            ),
        ),
        (
            "tencent",
            lambda: ak.stock_zh_a_hist_tx(
                symbol=symbol,
                start_date=start,
                end_date=end,
                adjust=settings.akshare_adjust,
            ),
        ),
        (
            "baostock",
            lambda: _call_baostock(
                lambda: bs.query_history_k_data_plus(
                    _baostock_stock_code(symbol),
                    "date,open,high,low,close,volume,amount,pctChg",
                    start_date=_baostock_date(start),
                    end_date=_baostock_date(end),
                    frequency="d",
                    adjustflag=_baostock_adjustflag(),
                )
            ),
        ),
        (
            "joinquant",
            lambda: _call_joinquant(
                lambda: jq.get_price(
                    _joinquant_security(symbol),
                    start_date=_baostock_date(start),
                    end_date=_baostock_date(end),
                    frequency="daily",
                    fq=_joinquant_adjust(),
                    fields=["open", "high", "low", "close", "volume", "money"],
                )
            ),
        ),
    )
    # 东财优先；配置 TUSHARE_TOKEN 后 Tushare 作为第二备用源，其后才是腾讯 / BaoStock / 聚宽
    providers = list(fallback_providers)
    if settings.tushare_token and ts is not None:
        providers.insert(
            1,
            (
                "tushare",
                lambda: _call_tushare(
                    lambda: ts.pro_bar(
                        ts_code=_tushare_stock_code(symbol),
                        start_date=pd.to_datetime(start).strftime("%Y%m%d"),
                        end_date=pd.to_datetime(end).strftime("%Y%m%d"),
                        adj=_tushare_adjust(),
                        freq="D",
                    )
                ),
            ),
        )
    failures: list[tuple[str, Exception]] = []
    for provider, fetch in providers:
        try:
            frame = _normalize_daily_bars(fetch(), provider)
        except Exception as exc:
            failures.append((provider, exc))
            continue

        frame.attrs["data_source"] = provider
        if failures:
            frame.attrs["data_source_warning"] = _provider_fallback_warning(
                "日线", failures, provider
            )
        return frame

    raise RuntimeError(
        "日线数据源均不可用："
        + "；".join(f"{provider}: {error}" for provider, error in failures)
    )


def fetch_intraday_bars(
    symbol: str,
    period: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch normalized 15- or 60-minute A-share bars."""
    if period not in {"15", "60"}:
        raise ValueError("period must be '15' or '60'")

    current = datetime.now(CHINA_TIMEZONE)
    start = start_date or (current - timedelta(days=180)).strftime("%Y-%m-%d 09:30:00")
    end = end_date or current.strftime("%Y-%m-%d %H:%M:%S")
    baostock_start = pd.to_datetime(start).strftime("%Y-%m-%d")
    baostock_end = pd.to_datetime(end).strftime("%Y-%m-%d")
    providers = (
        (
            "eastmoney",
            lambda: _call_eastmoney(
                lambda: ak.stock_zh_a_hist_min_em(
                    symbol=symbol,
                    period=period,
                    start_date=start,
                    end_date=end,
                    adjust=settings.akshare_adjust,
                )
            ),
        ),
        (
            "baostock",
            lambda: _call_baostock(
                lambda: bs.query_history_k_data_plus(
                    _baostock_stock_code(symbol),
                    "date,time,open,high,low,close,volume,amount",
                    start_date=baostock_start,
                    end_date=baostock_end,
                    frequency=period,
                    adjustflag=_baostock_adjustflag(),
                )
            ),
        ),
        (
            "joinquant",
            lambda: _call_joinquant(
                lambda: jq.get_price(
                    _joinquant_security(symbol),
                    start_date=start,
                    end_date=end,
                    frequency=f"{period}m",
                    fq=_joinquant_adjust(),
                    fields=["open", "high", "low", "close", "volume", "money"],
                )
            ),
        ),
    )
    failures: list[tuple[str, Exception]] = []
    frame = pd.DataFrame()
    selected_provider = ""
    for provider, fetch in providers:
        try:
            raw = fetch()
            frame = _normalize_intraday_bars(raw, provider, symbol)
            frame = frame[
                (frame["trade_time"] >= pd.to_datetime(start))
                & (frame["trade_time"] <= pd.to_datetime(end))
            ].reset_index(drop=True)
            if frame.empty:
                raise ValueError(f"{provider} returned no {period}-minute bars for {symbol}")
        except Exception as exc:
            failures.append((provider, exc))
            continue
        selected_provider = provider
        break

    if not selected_provider:
        raise IntradayDataUnavailableError(
            f"{period}分钟数据源均不可用："
            + "；".join(f"{provider}: {error}" for provider, error in failures)
        )

    frame["trade_date"] = frame["trade_time"].dt.date
    frame = (
        frame.dropna(
            subset=["trade_time", "open", "high", "low", "close", "volume"]
        )
        .sort_values("trade_time")
        .drop_duplicates("trade_time", keep="last")
        .reset_index(drop=True)
    )
    frame.attrs["data_source"] = selected_provider
    frame.attrs["period_minutes"] = int(period)
    if failures:
        frame.attrs["data_source_warning"] = _provider_fallback_warning(
            f"{period}分钟线", failures, selected_provider
        )
    return frame[
        [
            "trade_time",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
        ]
    ]


def _normalize_intraday_bars(
    raw: pd.DataFrame | None,
    provider: str,
    symbol: str,
) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError(f"{provider} returned no intraday bars for {symbol}")
    frame = raw.copy()
    if provider == "eastmoney":
        column_map = {
            "时间": "trade_time",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
        }
        required = ("时间", "开盘", "收盘", "最高", "最低", "成交量")
    elif provider == "baostock":
        column_map = {
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
            "amount": "amount",
        }
        required = ("date", "time", "open", "high", "low", "close", "volume")
    elif provider == "joinquant":
        required = ("open", "high", "low", "close", "volume")
    else:
        raise ValueError(f"Unsupported intraday data provider: {provider}")

    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{provider} intraday response missing columns: {missing}; "
            f"received={list(frame.columns)}"
        )
    if provider == "baostock":
        compact_time = frame["time"].astype(str).str.replace(r"\D", "", regex=True)
        trade_time = pd.to_datetime(
            compact_time.str[:14],
            format="%Y%m%d%H%M%S",
            errors="coerce",
        )
        missing_time = trade_time.isna()
        if missing_time.any():
            trade_time.loc[missing_time] = pd.to_datetime(
                frame.loc[missing_time, "date"].astype(str)
                + " "
                + frame.loc[missing_time, "time"].astype(str),
                format="%Y-%m-%d %H:%M:%S",
                errors="coerce",
            )
        frame["trade_time"] = trade_time
    elif provider == "joinquant":
        frame["trade_time"] = pd.to_datetime(frame.index, errors="coerce")
        frame = frame.rename(columns={"money": "amount"}).copy()
    else:
        frame = frame.rename(columns=column_map)

    frame["trade_time"] = pd.to_datetime(frame["trade_time"], errors="coerce")
    numeric_columns = ("open", "high", "low", "close", "volume", "amount")
    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "amount" not in frame.columns:
        frame["amount"] = None
    if provider == "baostock":
        frame["volume"] = frame["volume"] / 100
    return frame


def _normalize_daily_bars(raw: pd.DataFrame | None, provider: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("provider returned no daily bars")
    if provider == "eastmoney":
        column_map = COLUMN_MAP
        required_source_columns = ("日期", "开盘", "收盘", "最高", "最低", "成交量")
    elif provider == "tencent":
        column_map = {
            "date": "trade_date",
            "turnover": "turnover_rate",
        }
        required_source_columns = ("date", "open", "close", "high", "low", "volume")
    elif provider == "baostock":
        column_map = {
            "date": "trade_date",
            "pctChg": "pct_change",
        }
        required_source_columns = ("date", "open", "close", "high", "low", "volume")
    elif provider == "sina":
        column_map = {"date": "trade_date"}
        required_source_columns = ("date", "open", "close", "high", "low", "volume")
    elif provider == "joinquant":
        column_map = {"money": "amount"}
        required_source_columns = ("open", "close", "high", "low", "volume")
    elif provider == "tushare":
        column_map = {"vol": "volume", "pct_chg": "pct_change"}
        required_source_columns = ("trade_date", "open", "close", "high", "low", "vol")
    else:
        raise ValueError(f"Unsupported daily data provider: {provider}")

    missing = [column for column in required_source_columns if column not in raw.columns]
    if missing:
        raise ValueError(
            f"{provider} response missing columns: {missing}; received={list(raw.columns)}"
        )

    df = raw.rename(columns=column_map).copy()
    if provider == "tushare":
        df["trade_date"] = pd.to_datetime(
            df["trade_date"], format="%Y%m%d", errors="coerce"
        ).dt.date
    elif provider == "joinquant":
        df["trade_date"] = pd.to_datetime(df.index, errors="coerce").date
    else:
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    numeric_cols = ["open", "high", "low", "close", "volume", "amount", "turnover_rate", "pct_change"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if provider == "tushare" and "amount" in df.columns:
        # Tushare 成交额单位为千元，统一转换为元。
        df["amount"] = df["amount"] * 1000

    if "amount" not in df.columns:
        df["amount"] = None
    if "turnover_rate" not in df.columns:
        df["turnover_rate"] = None
    if provider in {"tencent", "baostock"}:
        df["volume"] = df["volume"] / 100
    if provider == "tencent":
        df["turnover_rate"] = df["turnover_rate"] * 100
    df = df.sort_values("trade_date")
    if "pct_change" not in df.columns:
        df["pct_change"] = df["close"].pct_change() * 100

    df = df.dropna(subset=["trade_date", "open", "high", "low", "close", "volume"])
    return (
        df.drop_duplicates("trade_date", keep="last")
        [["trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "pct_change"]]
        .reset_index(drop=True)
    )


def _sina_index_symbol(index_code: str) -> str:
    if index_code.startswith("399"):
        return f"sz{index_code}"
    if index_code.startswith("000"):
        return f"sh{index_code}"
    raise ValueError(f"Unsupported Sina index code: {index_code}")


def fetch_index_daily_bars(
    index_code: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch normalized daily OHLCV bars for an A-share index."""
    start = start_date or settings.data_start_date
    end = end_date or date.today().strftime("%Y%m%d")
    start_ts = pd.to_datetime(start).date()
    end_ts = pd.to_datetime(end).date()
    providers = (
        (
            "eastmoney",
            lambda: _call_eastmoney(
                lambda: ak.index_zh_hist_em(
                    symbol=index_code,
                    period="daily",
                    start_date=start,
                    end_date=end,
                )
            ),
        ),
        (
            "sina",
            lambda: ak.index_zh_daily_sina(symbol=_sina_index_symbol(index_code)),
        ),
        (
            "baostock",
            lambda: _call_baostock(
                lambda: bs.query_history_k_data_plus(
                    _baostock_index_code(index_code),
                    "date,open,high,low,close,volume,amount",
                    start_date=_baostock_date(start),
                    end_date=_baostock_date(end),
                    frequency="d",
                    adjustflag="3",
                )
            ),
        ),
    )
    failures: list[tuple[str, Exception]] = []
    for provider, fetch in providers:
        try:
            frame = _normalize_daily_bars(fetch(), provider)
            if provider == "sina":
                frame = frame[
                    (frame["trade_date"] >= start_ts)
                    & (frame["trade_date"] <= end_ts)
                ].reset_index(drop=True)
            if frame.empty:
                raise ValueError(f"{provider} returned no index bars in range")
        except Exception as exc:
            failures.append((provider, exc))
            continue

        frame.attrs["data_source"] = provider
        if failures:
            frame.attrs["data_source_warning"] = _provider_fallback_warning(
                "指数日线", failures, provider
            )
        return frame

    raise RuntimeError(
        "指数日线数据源均不可用："
        + "；".join(f"{provider}: {error}" for provider, error in failures)
    )


def fetch_market_index_bars(
    index_code: str = "000001",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    start = start_date or settings.data_start_date
    end = end_date or settings.data_end_date or date.today().strftime("%Y%m%d")
    tencent_symbol = _tencent_index_symbol(index_code)
    fallback_providers = (
        (
            "eastmoney",
            lambda: _call_eastmoney(
                lambda: ak.index_zh_hist_em(
                    symbol=index_code,
                    period="daily",
                    start_date=start,
                    end_date=end,
                )
            ),
        ),
        (
            "tencent",
            lambda: ak.index_zh_daily_tx(
                symbol=tencent_symbol,
                start_date=start,
                end_date=end,
            ),
        ),
        (
            "baostock",
            lambda: _call_baostock(
                lambda: bs.query_history_k_data_plus(
                    _baostock_index_code(index_code),
                    "date,close",
                    start_date=_baostock_date(start),
                    end_date=_baostock_date(end),
                    frequency="d",
                    adjustflag="3",
                )
            ),
        ),
        (
            "joinquant",
            lambda: _call_joinquant(
                lambda: jq.get_price(
                    _joinquant_index_security(index_code),
                    start_date=_baostock_date(start),
                    end_date=_baostock_date(end),
                    frequency="daily",
                    fq="none",
                    fields=["open", "close", "high", "low", "volume", "money"],
                )
            ),
        ),
    )
    # 东财优先；配置 TUSHARE_TOKEN 后 Tushare 作为第二备用源
    providers = list(fallback_providers)
    if settings.tushare_token and ts is not None:
        providers.insert(
            1,
            (
                "tushare",
                lambda: _call_tushare(
                    lambda: ts.pro_api().index_daily(
                        ts_code=_tushare_index_code(index_code),
                        start_date=pd.to_datetime(start).strftime("%Y%m%d"),
                        end_date=pd.to_datetime(end).strftime("%Y%m%d"),
                    )
                ),
            ),
        )
    failures: list[tuple[str, Exception]] = []
    for provider, fetch in providers:
        try:
            frame = _normalize_market_index_bars(fetch(), provider)
        except Exception as exc:
            failures.append((provider, exc))
            continue

        frame.attrs["data_source"] = provider
        if failures:
            frame.attrs["data_source_warning"] = _provider_fallback_warning(
                "指数", failures, provider
            )
        return frame

    raise RuntimeError(
        "大盘指数数据源均不可用："
        + "；".join(f"{provider}: {error}" for provider, error in failures)
    )


def fetch_us_index_bars(symbol: str) -> pd.DataFrame:
    """Fetch historical daily bars for a supported US benchmark index."""
    supported_symbols = {".INX", ".IXIC", ".DJI"}
    if symbol not in supported_symbols:
        raise ValueError(f"Unsupported US index symbol: {symbol}")

    raw = ak.index_us_daily_sina(symbol=symbol)
    if raw is None or raw.empty:
        raise ValueError(f"Sina returned no daily bars for US index {symbol}")
    frame = raw.rename(columns={"date": "trade_date"}).copy()
    missing = {"trade_date", "close"}.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Sina US index response missing columns: {sorted(missing)}"
        )
    frame["trade_date"] = pd.to_datetime(
        frame["trade_date"], errors="coerce"
    ).dt.date
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = (
        frame.dropna(subset=["trade_date", "close"])
        .sort_values("trade_date")
        .drop_duplicates("trade_date", keep="last")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError(f"Sina returned no valid daily bars for US index {symbol}")
    frame["pct_change"] = frame["close"].pct_change() * 100
    frame.attrs["data_source"] = "sina"
    return frame[["trade_date", "close", "pct_change"]]


def _provider_fallback_warning(
    data_type: str,
    failures: list[tuple[str, Exception]],
    selected_provider: str,
) -> str:
    eastmoney_error = next(
        (error for provider, error in failures if provider == "eastmoney"),
        None,
    )
    failed_names = "、".join(
        PROVIDER_LABELS.get(provider, provider)
        for provider, _ in failures
    )
    fallback_label = PROVIDER_LABELS.get(selected_provider, selected_provider)
    if isinstance(eastmoney_error, EastmoneyCircuitOpenError):
        if len(failures) == 1:
            return f"东方财富疑似触发限流，已切换{fallback_label}备用源"
        return (
            f"东方财富疑似触发限流，{failed_names}{data_type}数据源不可用，"
            f"已切换{fallback_label}备用源"
        )
    return f"{failed_names}{data_type}数据源不可用，已切换{fallback_label}备用源"


def _tencent_index_symbol(index_code: str) -> str:
    if index_code.startswith("000"):
        return f"sh{index_code}"
    if index_code.startswith("399"):
        return f"sz{index_code}"
    raise ValueError(f"Unsupported Tencent index code: {index_code}")


def _baostock_index_code(index_code: str) -> str:
    if index_code.startswith("000"):
        return f"sh.{index_code}"
    if index_code.startswith("399"):
        return f"sz.{index_code}"
    raise ValueError(f"Unsupported BaoStock index code: {index_code}")


def _normalize_market_index_bars(raw: pd.DataFrame | None, provider: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("provider returned no index bars")
    if provider == "eastmoney":
        column_map = {"日期": "trade_date", "收盘": "close"}
    elif provider in {"tencent", "baostock"}:
        column_map = {"date": "trade_date"}
    elif provider == "joinquant":
        column_map = {}
    elif provider == "tushare":
        column_map = {}
    else:
        raise ValueError(f"Unsupported index data provider: {provider}")

    frame = raw.rename(columns=column_map).copy()
    if provider == "tushare":
        frame["trade_date"] = pd.to_datetime(
            frame["trade_date"], format="%Y%m%d", errors="coerce"
        ).dt.date
    elif provider == "joinquant":
        frame["trade_date"] = pd.to_datetime(frame.index, errors="coerce").date
    else:
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce").dt.date
    missing = {"trade_date", "close"}.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{provider} index response missing columns: {sorted(missing)}"
        )
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce").dt.date
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = (
        frame.dropna(subset=["trade_date", "close"])
        .sort_values("trade_date")
        .drop_duplicates("trade_date", keep="last")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError(f"{provider} returned no valid index bars")
    frame["pct_change"] = frame["close"].pct_change() * 100
    return frame[["trade_date", "close", "pct_change"]]


def fetch_stock_name(symbol: str) -> str | None:
    """Fetch the displayed company name for an A-share symbol."""
    frame = _call_eastmoney(lambda: ak.stock_individual_info_em(symbol=symbol))
    if frame is None or frame.empty:
        return None

    required = {"item", "value"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Stock info response missing columns: {sorted(missing)}")

    names = frame.loc[frame["item"] == "股票简称", "value"]
    if names.empty or pd.isna(names.iloc[0]):
        return None
    name = str(names.iloc[0]).strip()
    return name or None


def _market_prefix(symbol: str) -> str:
    """按代码段推断交易所前缀，用于腾讯/新浪行情接口。"""
    if symbol.startswith(("6", "9")):
        return "sh"
    if symbol.startswith(("4", "8")):
        return "bj"
    return "sz"


def _response_name(response: "requests.Response") -> str | None:
    match = re.search(r'"([^"]*)"', response.text)
    if not match:
        return None
    return match.group(1)


def _fetch_stock_name_tencent(symbol: str) -> str | None:
    """腾讯行情备用源：v_sz000001="1~平安银行~000001~..."。"""
    response = requests.get(f"https://qt.gtimg.cn/q={_market_prefix(symbol)}{symbol}", timeout=8)
    response.raise_for_status()
    response.encoding = "gbk"
    payload = _response_name(response)
    if not payload:
        return None
    parts = payload.split("~")
    if len(parts) < 2:
        return None
    return parts[1].strip() or None


def _fetch_stock_name_sina(symbol: str) -> str | None:
    """新浪行情备用源：hq_str_sz000001="平安银行,10.00,..."。"""
    response = requests.get(
        f"https://hq.sinajs.cn/list={_market_prefix(symbol)}{symbol}",
        timeout=8,
        headers={"Referer": "https://finance.sina.com.cn"},
    )
    response.raise_for_status()
    response.encoding = "gbk"
    payload = _response_name(response)
    if not payload:
        return None
    return payload.split(",")[0].strip() or None


def fetch_stock_name_with_fallback(symbol: str) -> str | None:
    """东方财富优先，限流或异常时自动切换腾讯、新浪备用源。"""
    errors: list[str] = []
    sources = (
        ("东方财富", fetch_stock_name),
        ("腾讯行情", _fetch_stock_name_tencent),
        ("新浪行情", _fetch_stock_name_sina),
    )
    for label, fetcher in sources:
        try:
            name = fetcher(symbol)
        except Exception as exc:  # noqa: BLE001 - 逐个数据源降级，最后统一抛出
            errors.append(f"{label}：{exc}")
            continue
        if name:
            return name
        errors.append(f"{label}：未返回名称")
    raise ValueError("；".join(errors))


def _sina_industry_frame() -> pd.DataFrame:
    global _sina_industry_cache
    with _industry_cache_lock:
        cached = _sina_industry_cache
    if (
        cached is not None
        and time.monotonic() - cached[0] < _SINA_INDUSTRY_CACHE_SECONDS
    ):
        return cached[1]

    frame = ak.stock_sector_spot(indicator="新浪行业")
    if frame is None or frame.empty:
        raise ValueError("Sina returned no industry sector data")
    required = {"label", "板块"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Sina industry response missing columns: {sorted(missing)}")

    with _industry_cache_lock:
        _sina_industry_cache = (time.monotonic(), frame)
    return frame


def _baostock_industry_frame() -> pd.DataFrame:
    global _baostock_industry_cache
    with _industry_cache_lock:
        cached = _baostock_industry_cache
    if (
        cached is not None
        and time.monotonic() - cached[0] < _BAOSTOCK_INDUSTRY_CACHE_SECONDS
    ):
        return cached[1]

    frame = _call_baostock(bs.query_stock_industry)
    if frame is None or frame.empty:
        raise ValueError("BaoStock returned no industry classification data")
    required = {"code", "code_name", "industry"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"BaoStock industry response missing columns: {sorted(missing)}"
        )

    with _industry_cache_lock:
        _baostock_industry_cache = (time.monotonic(), frame)
    return frame


def _industry_display_name(raw) -> str:
    if raw is None or pd.isna(raw):
        return ""
    name = str(raw).strip()
    if not name:
        return ""
    return re.sub(r"^[A-Z]\d{2}", "", name).strip() or name


def _normalize_board_symbol(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    symbol = str(value).strip()
    if not symbol:
        return None
    if symbol.endswith(".0"):
        symbol = symbol[:-2]
    if "." in symbol:
        symbol = symbol.rsplit(".", 1)[-1]
    if not symbol.isdigit():
        return None
    symbol = symbol.zfill(6)
    if len(symbol) != 6 or symbol[0] not in "013468":
        return None
    return symbol


def _board_stock_rows(rows, board_name: str, source: str) -> list[dict]:
    stocks_by_symbol = {}
    for raw_symbol, raw_name in rows:
        symbol = _normalize_board_symbol(raw_symbol)
        if symbol is None:
            continue
        name = None if raw_name is None or pd.isna(raw_name) else str(raw_name).strip()
        normalized_name = (name or "").upper()
        if normalized_name.startswith(("ST", "*ST", "S*ST", "退市")):
            continue
        stocks_by_symbol[symbol] = {
            "symbol": symbol,
            "name": name or None,
            "board": board_name,
            "source": source,
        }

    if not stocks_by_symbol:
        raise ValueError(f"Board {board_name} contained no eligible A-share stocks")
    return [stocks_by_symbol[symbol] for symbol in sorted(stocks_by_symbol)]


def _eastmoney_industry_boards() -> list[dict]:
    frame = _call_eastmoney(ak.stock_board_industry_name_em)
    if frame is None or frame.empty:
        raise ValueError("Eastmoney returned no industry board data")

    required = {"板块名称"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Industry board response missing columns: {sorted(missing)}")

    codes = frame["板块代码"] if "板块代码" in frame.columns else [None] * len(frame)
    boards = {}
    for name, code in zip(frame["板块名称"], codes):
        board_name = "" if pd.isna(name) else str(name).strip()
        if not board_name:
            continue
        boards[board_name] = {
            "name": board_name,
            "code": None if code is None or pd.isna(code) else str(code).strip() or None,
        }

    if not boards:
        raise ValueError("Industry board response contained no board names")
    return [boards[name] for name in sorted(boards)]


def _sina_industry_boards() -> list[dict]:
    frame = _sina_industry_frame()
    boards = {}
    for item in frame[["label", "板块"]].to_dict("records"):
        name = "" if pd.isna(item["板块"]) else str(item["板块"]).strip()
        if not name:
            continue
        label = None if pd.isna(item["label"]) else str(item["label"]).strip()
        boards[name] = {"name": name, "code": label or None}

    if not boards:
        raise ValueError("Sina industry response contained no board names")
    return [boards[name] for name in sorted(boards)]


def _baostock_industry_boards() -> list[dict]:
    frame = _baostock_industry_frame()
    boards = {}
    for raw in frame["industry"].fillna("").astype(str):
        name = _industry_display_name(raw)
        if not name:
            continue
        boards[name] = {"name": name, "code": raw.strip()}

    if not boards:
        raise ValueError("BaoStock industry response contained no board names")
    return [boards[name] for name in sorted(boards)]


def fetch_industry_boards() -> dict:
    """Fetch industry boards, falling back from Eastmoney to Sina and BaoStock."""
    failures: list[tuple[str, Exception]] = []
    providers = (
        ("eastmoney", _eastmoney_industry_boards),
        ("sina", _sina_industry_boards),
        ("baostock", _baostock_industry_boards),
    )
    for provider, fetch in providers:
        try:
            boards = fetch()
        except Exception as exc:
            failures.append((provider, exc))
            continue

        warning = (
            _provider_fallback_warning("行业板块", failures, provider)
            if failures
            else None
        )
        return {
            "data_source": provider,
            "data_source_label": PROVIDER_LABELS.get(provider, provider),
            "warning": warning,
            "boards": boards,
        }

    raise RuntimeError(
        "行业板块数据源均不可用："
        + "；".join(f"{provider}: {error}" for provider, error in failures)
    )


def _eastmoney_board_stocks(board_name: str) -> list[dict]:
    frame = _call_eastmoney(lambda: ak.stock_board_industry_cons_em(symbol=board_name))
    if frame is None or frame.empty:
        raise ValueError(f"Eastmoney returned no constituents for board: {board_name}")

    required = {"代码", "名称"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Board constituent response missing columns: {sorted(missing)}")

    records = frame[["代码", "名称"]].dropna(subset=["代码"]).to_dict("records")
    return _board_stock_rows(
        ((item["代码"], item["名称"]) for item in records),
        board_name,
        "eastmoney",
    )


def _sina_board_stocks(board_name: str) -> list[dict]:
    frame = _sina_industry_frame()
    matches = frame[
        frame["板块"].fillna("").astype(str).str.strip() == board_name
    ]
    if matches.empty:
        raise ValueError(f"Sina industry board not found: {board_name}")

    label = str(matches.iloc[0]["label"]).strip()
    detail = ak.stock_sector_detail(sector=label)
    if detail is None or detail.empty:
        raise ValueError(f"Sina returned no constituents for board: {board_name}")

    required = {"code", "name"}
    missing = required.difference(detail.columns)
    if missing:
        raise ValueError(f"Sina constituent response missing columns: {sorted(missing)}")

    records = detail[["code", "name"]].dropna(subset=["code"]).to_dict("records")
    return _board_stock_rows(
        ((item["code"], item["name"]) for item in records),
        board_name,
        "sina",
    )


def _baostock_board_stocks(board_name: str) -> list[dict]:
    frame = _baostock_industry_frame()
    raw_names = frame["industry"].fillna("").astype(str).str.strip()
    display_names = raw_names.map(_industry_display_name)
    matches = frame[(raw_names == board_name) | (display_names == board_name)]
    if matches.empty:
        raise ValueError(f"BaoStock industry board not found: {board_name}")

    records = matches[["code", "code_name"]].dropna(subset=["code"]).to_dict("records")
    return _board_stock_rows(
        ((item["code"], item["code_name"]) for item in records),
        board_name,
        "baostock",
    )


def fetch_board_stocks(board: str) -> list[dict]:
    """Fetch board constituents, falling back from Eastmoney to Sina and BaoStock."""
    board_name = (board or "").strip()
    if not board_name:
        raise ValueError("Board name is required")

    failures: list[tuple[str, Exception]] = []
    providers = (
        ("eastmoney", lambda: _eastmoney_board_stocks(board_name)),
        ("sina", lambda: _sina_board_stocks(board_name)),
        ("baostock", lambda: _baostock_board_stocks(board_name)),
    )
    for provider, fetch in providers:
        try:
            return fetch()
        except Exception as exc:
            failures.append((provider, exc))
            continue

    raise RuntimeError(
        "板块成分股数据源均不可用："
        + "；".join(f"{provider}: {error}" for provider, error in failures)
    )


def _fetch_chip_concentration(symbol: str) -> tuple[pd.DataFrame, list[str]]:
    """东方财富筹码集中度（70%）；失败返回空表，由调用方决定是否本地估算。"""
    notes: list[str] = []
    try:
        chip = _call_eastmoney(
            lambda: ak.stock_cyq_em(
                symbol=symbol,
                adjust=settings.akshare_adjust,
            )
        )
        if chip is None or chip.empty:
            return pd.DataFrame(), ["筹码集中度接口未返回数据"]
        required = {"日期", "70集中度"}
        missing = required.difference(chip.columns)
        if missing:
            return pd.DataFrame(), [f"筹码集中度响应缺少字段: {sorted(missing)}"]
        chip_data = chip[["日期", "70集中度"]].rename(
            columns={"日期": "trade_date", "70集中度": "chip_concentration_70"}
        )
        chip_data["trade_date"] = pd.to_datetime(
            chip_data["trade_date"], errors="coerce"
        ).dt.date
        chip_data["chip_concentration_70"] = pd.to_numeric(
            chip_data["chip_concentration_70"], errors="coerce"
        )
        chip_data = chip_data.dropna(subset=["trade_date"])
        if chip_data["chip_concentration_70"].notna().sum() < 6:
            notes.append("筹码集中度有效历史不足6个交易日")
        return chip_data, notes
    except EastmoneyCircuitOpenError:
        return pd.DataFrame(), ["东方财富疑似触发限流"]
    except Exception as exc:
        return pd.DataFrame(), [f"筹码集中度接口失败: {exc}"]


def _fetch_fund_flow(symbol: str) -> tuple[pd.DataFrame, list[str]]:
    """东方财富个股主力资金流；失败返回空表，由调用方决定是否本地估算。"""
    market = "sh" if symbol.startswith("6") else "bj" if symbol.startswith(("4", "8", "9")) else "sz"
    try:
        flow = _call_eastmoney(
            lambda: ak.stock_fund_flow_individual_hist_em(
                symbol=symbol,
                market=market,
            )
        )
        if flow is None or flow.empty:
            return pd.DataFrame(), ["个股资金流接口未返回数据"]
        required = {"日期", "主力净流入-净额"}
        missing = required.difference(flow.columns)
        if missing:
            return pd.DataFrame(), [f"个股资金流响应缺少字段: {sorted(missing)}"]
        flow_data = flow[["日期", "主力净流入-净额"]].rename(
            columns={
                "日期": "trade_date",
                "主力净流入-净额": "main_net_inflow",
            }
        )
        flow_data["trade_date"] = pd.to_datetime(
            flow_data["trade_date"], errors="coerce"
        ).dt.date
        flow_data["main_net_inflow"] = pd.to_numeric(
            flow_data["main_net_inflow"], errors="coerce"
        )
        flow_data = flow_data.dropna(subset=["trade_date"])
        notes = []
        if flow_data["main_net_inflow"].notna().sum() < 5:
            notes.append("主力资金有效历史不足5个交易日")
        return flow_data, notes
    except EastmoneyCircuitOpenError:
        return pd.DataFrame(), ["东方财富疑似触发限流"]
    except Exception as exc:
        return pd.DataFrame(), [f"个股资金流接口失败: {exc}"]


def estimate_chip_concentration_70(bars: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """本地估算 70% 筹码集中度：近 window 日成交量加权价格分布的 70% 区间。

    集中度 = (P85 - P15) / (P85 + P15)，与东方财富 70集中度的取值口径一致（小数）。
    仅在东方财富不可用时作为兜底，数据会被标记为估算值。
    """
    required = {"trade_date", "high", "low", "close", "volume"}
    if bars is None or bars.empty or not required.issubset(bars.columns):
        return pd.DataFrame()
    prices = (
        (pd.to_numeric(bars["high"], errors="coerce")
         + pd.to_numeric(bars["low"], errors="coerce")
         + pd.to_numeric(bars["close"], errors="coerce")) / 3
    ).to_numpy(dtype=float)
    weights = pd.to_numeric(bars["volume"], errors="coerce").to_numpy(dtype=float)
    dates = pd.to_datetime(bars["trade_date"], errors="coerce").dt.date.to_numpy()
    rows = []
    for index in range(len(bars)):
        start = max(0, index - window + 1)
        price_slice = prices[start : index + 1]
        weight_slice = weights[start : index + 1]
        mask = np.isfinite(price_slice) & np.isfinite(weight_slice) & (weight_slice > 0)
        if mask.sum() < 20:
            continue
        price_values = price_slice[mask]
        weight_values = weight_slice[mask]
        order = np.argsort(price_values)
        price_values = price_values[order]
        cumulative = np.cumsum(weight_values[order])
        total = cumulative[-1]
        if total <= 0:
            continue
        low_price = np.interp(total * 0.15, cumulative, price_values)
        high_price = np.interp(total * 0.85, cumulative, price_values)
        if high_price + low_price <= 0:
            continue
        rows.append({
            "trade_date": dates[index],
            "chip_concentration_70": float((high_price - low_price) / (high_price + low_price)),
        })
    return pd.DataFrame(rows)


def estimate_main_net_inflow(bars: pd.DataFrame) -> pd.DataFrame:
    """本地估算主力资金：收盘价与当日成交均价偏离 × 成交量（单位：元）。

    成交均价无法从日线直接得到时用 amount / 成交量 推导；量纲按成交额与量价关系自动识别。
    """
    required = {"trade_date", "close", "volume", "amount"}
    if bars is None or bars.empty or not required.issubset(bars.columns):
        return pd.DataFrame()
    close = pd.to_numeric(bars["close"], errors="coerce")
    volume = pd.to_numeric(bars["volume"], errors="coerce")
    amount = pd.to_numeric(bars["amount"], errors="coerce")
    implied = amount / volume.replace(0, np.nan)
    # 成交量可能以「手」或「股」为单位：用成交额/成交量与收盘价的倍数关系自动识别
    ratio = implied / close.replace(0, np.nan)
    shares = volume.where(ratio <= 1.5, volume * 100)
    average_price = amount / shares.replace(0, np.nan)
    estimate = (close - average_price) * shares
    result = pd.DataFrame({
        "trade_date": pd.to_datetime(bars["trade_date"], errors="coerce").dt.date,
        "main_net_inflow": estimate,
    })
    return result.dropna(subset=["trade_date", "main_net_inflow"])


def fetch_supplemental_factors(
    symbol: str, bars: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """获取筹码集中度与主力资金流。

    优先东方财富；接口不可用（如限流）且有日线时，用本地估算兜底，
    保证扫描覆盖率不被补充数据拖累，并在提示中明确标注「估算」。
    """
    data = pd.DataFrame(columns=["trade_date"])
    errors: list[str] = []

    chip, chip_notes = _fetch_chip_concentration(symbol)
    if chip.empty:
        chip = estimate_chip_concentration_70(bars) if bars is not None else pd.DataFrame()
        if chip.empty:
            errors.extend(chip_notes)
        else:
            errors.append("筹码集中度：东方财富不可用，已使用本地估算（近60日成交量加权价格分布）")
    else:
        errors.extend(chip_notes)

    flow, flow_notes = _fetch_fund_flow(symbol)
    if flow.empty:
        flow = estimate_main_net_inflow(bars) if bars is not None else pd.DataFrame()
        if flow.empty:
            errors.extend(flow_notes)
        else:
            errors.append("主力资金：东方财富不可用，已使用本地估算（收盘价与成交均价偏离×成交量）")
    else:
        errors.extend(flow_notes)

    if not chip.empty:
        data = chip if data.empty else data.merge(chip, on="trade_date", how="outer")
    if not flow.empty:
        data = flow if data.empty else data.merge(flow, on="trade_date", how="outer")

    if not data.empty:
        data = (
            data.sort_values("trade_date")
            .drop_duplicates("trade_date", keep="last")
            .reset_index(drop=True)
        )
    return data, errors


def _parse_industry_flow_number(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().replace(",", "").replace("%", "")
    for suffix in ("亿元", "亿"):
        text = text.removesuffix(suffix)
    if text in {"", "--", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


_THS_FLOW_HEADERS = {
    "Accept": "text/html, */*; q=0.01",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "http://data.10jqka.com.cn/funds/hyzjl/",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "X-Requested-With": "XMLHttpRequest",
}
_THS_FLOW_BOARDS = {"3d": 3, "5d": 5, "10d": 10, "20d": 20}


def _fetch_ths_industry_flow_raw(period: str) -> pd.DataFrame:
    """Request the Tonghuashun industry flow table directly.

    akshare's helper occasionally receives an empty response and then fails on
    ``r.text``; issuing the request ourselves keeps this module usable.
    """
    board = _THS_FLOW_BOARDS.get(period)
    if board:
        template = (
            "http://data.10jqka.com.cn/funds/hyzjl/board/{board}/"
            "field/tradezdf/order/desc/page/{page}/ajax/1/free/1/"
        )
    else:
        template = (
            "http://data.10jqka.com.cn/funds/hyzjl/"
            "field/tradezdf/order/desc/page/{page}/ajax/1/free/1/"
        )

    def request_page(page: int) -> str:
        response = requests.get(
            template.format(board=board, page=page),
            headers=_THS_FLOW_HEADERS,
            timeout=20,
        )
        response.raise_for_status()
        return response.text

    first_html = request_page(1)
    soup = BeautifulSoup(first_html, "lxml")
    page_info = soup.find("span", attrs={"class": "page_info"})
    page_count = 1
    if page_info is not None:
        parts = page_info.get_text(strip=True).split("/")
        if len(parts) == 2 and parts[1].isdigit():
            page_count = max(1, int(parts[1]))
    frames = [pd.read_html(StringIO(first_html))[0]]
    for page in range(2, page_count + 1):
        frames.append(pd.read_html(StringIO(request_page(page)))[0])
    return pd.concat(frames, ignore_index=True)


def _normalise_ths_flow_frame(raw: pd.DataFrame, period: str) -> pd.DataFrame:
    """Map the raw Tonghuashun table to the columns the normalizer expects."""
    if period == "1d":
        data = raw.rename(
            columns={
                "涨跌幅": "行业-涨跌幅",
                "流入资金(亿)": "流入资金",
                "流出资金(亿)": "流出资金",
                "净额(亿)": "净额",
                "涨跌幅.1": "领涨股-涨跌幅",
                "当前价(元)": "当前价",
            }
        )
        for column in ("行业-涨跌幅", "领涨股-涨跌幅"):
            if column in data:
                data[column] = data[column].astype(str).str.replace("%", "", regex=False)
        return data
    data = raw.rename(
        columns={
            "流入资金(亿)": "流入资金",
            "流出资金(亿)": "流出资金",
            "净额(亿)": "净额",
        }
    )
    if "阶段涨跌幅" in data:
        data["阶段涨跌幅"] = data["阶段涨跌幅"].astype(str).str.replace("%", "", regex=False)
    return data


def fetch_industry_fund_flow(period: str) -> pd.DataFrame:
    """Fetch normalized Tonghuashun industry returns and fund flows."""
    if period not in INDUSTRY_FLOW_PERIODS:
        raise ValueError(f"Unsupported industry fund-flow period: {period}")

    errors = []
    raw = None
    try:
        raw = ak.stock_fund_flow_industry_ths(
            symbol=INDUSTRY_FLOW_PERIODS[period]
        )
    except Exception as exc:
        errors.append(f"akshare：{exc}")
    if raw is None or raw.empty:
        try:
            raw = _normalise_ths_flow_frame(
                _fetch_ths_industry_flow_raw(period), period
            )
        except Exception as exc:
            errors.append(f"直连同花顺：{exc}")
    if raw is None or raw.empty:
        raise ValueError(
            "同花顺行业资金流不可用：" + ("；".join(errors) if errors else "返回空数据")
        )

    change_column = "行业-涨跌幅" if period == "1d" else "阶段涨跌幅"
    required = {
        "序号",
        "行业",
        "行业指数",
        change_column,
        "流入资金",
        "流出资金",
        "净额",
        "公司家数",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(
            f"Tonghuashun industry flow response missing columns: {sorted(missing)}"
        )

    data = raw.rename(
        columns={
            "序号": "rank",
            "行业": "industry",
            "行业指数": "industry_index",
            change_column: "pct_change",
            "流入资金": "inflow_yi",
            "流出资金": "outflow_yi",
            "净额": "net_inflow_yi",
            "公司家数": "company_count",
            "领涨股": "leading_stock",
            "领涨股-涨跌幅": "leading_stock_pct_change",
        }
    ).copy()
    numeric_columns = (
        "rank",
        "industry_index",
        "pct_change",
        "inflow_yi",
        "outflow_yi",
        "net_inflow_yi",
        "company_count",
        "leading_stock_pct_change",
    )
    for column in numeric_columns:
        if column in data:
            data[column] = data[column].map(_parse_industry_flow_number)
    data["industry"] = data["industry"].astype("string").str.strip()
    data = data.dropna(subset=["industry"])
    data = data.astype(object).where(pd.notna(data), None)
    return data[
        [
            column
            for column in (
                "rank",
                "industry",
                "industry_index",
                "pct_change",
                "inflow_yi",
                "outflow_yi",
                "net_inflow_yi",
                "company_count",
                "leading_stock",
                "leading_stock_pct_change",
            )
            if column in data
        ]
    ].reset_index(drop=True)
