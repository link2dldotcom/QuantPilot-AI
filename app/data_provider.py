from datetime import date, datetime, timedelta, timezone
import math
import re
import threading
import time
import baostock as bs
import pandas as pd
import akshare as ak
from app.config import settings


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
_EASTMONEY_COOLDOWN_SECONDS = (300, 600, 1200, 2400)
_EASTMONEY_MIN_INTERVAL_SECONDS = 1.0
_eastmoney_state_lock = threading.Lock()
_eastmoney_request_lock = threading.Lock()
_eastmoney_cooldown_until = 0.0
_eastmoney_failure_streak = 0
_eastmoney_last_request_at: float | None = None
_baostock_request_lock = threading.Lock()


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


def _call_baostock(fetch) -> pd.DataFrame:
    with _baostock_request_lock:
        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {login.error_msg}")
        try:
            result = fetch()
            if result.error_code != "0":
                raise RuntimeError(f"BaoStock query failed: {result.error_msg}")
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            return pd.DataFrame(rows, columns=result.fields)
        finally:
            bs.logout()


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
    """Fetch daily bars from Eastmoney, Tencent, or BaoStock."""
    start = start_date or settings.data_start_date
    end = end_date or settings.data_end_date or date.today().strftime("%Y%m%d")
    providers = (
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
    else:
        raise ValueError(f"Unsupported daily data provider: {provider}")

    missing = [column for column in required_source_columns if column not in raw.columns]
    if missing:
        raise ValueError(
            f"{provider} response missing columns: {missing}; received={list(raw.columns)}"
        )

    df = raw.rename(columns=column_map).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    numeric_cols = ["open", "high", "low", "close", "volume", "amount", "turnover_rate", "pct_change"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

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


def fetch_market_index_bars(
    index_code: str = "000001",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    start = start_date or settings.data_start_date
    end = end_date or settings.data_end_date or date.today().strftime("%Y%m%d")
    tencent_symbol = _tencent_index_symbol(index_code)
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


def _provider_fallback_warning(
    data_type: str,
    failures: list[tuple[str, Exception]],
    selected_provider: str,
) -> str:
    eastmoney_error = next(
        (error for provider, error in failures if provider == "eastmoney"),
        None,
    )
    providers = {
        "eastmoney": "东方财富",
        "tencent": "腾讯",
        "baostock": "BaoStock",
    }
    failed_names = "、".join(
        providers.get(provider, provider)
        for provider, _ in failures
    )
    warning = (
        f"{failed_names}{data_type}数据源不可用，"
        f"已切换{providers.get(selected_provider, selected_provider)}备用源"
    )
    if isinstance(eastmoney_error, EastmoneyCircuitOpenError):
        return f"{eastmoney_error}；{warning}"
    return warning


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
    else:
        raise ValueError(f"Unsupported index data provider: {provider}")

    frame = raw.rename(columns=column_map).copy()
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


def fetch_main_board_chinext_stocks() -> list[dict]:
    """Fetch the current main-board and ChiNext stock universe from Eastmoney."""
    frame = _call_eastmoney(ak.stock_zh_a_spot_em)
    if frame is None or frame.empty:
        raise ValueError("Eastmoney returned no A-share spot data")

    required = {"代码", "名称"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"A-share spot response missing columns: {sorted(missing)}")

    stocks_by_symbol = {}
    for item in frame[["代码", "名称"]].dropna(subset=["代码"]).to_dict("records"):
        symbol = str(item["代码"]).strip()
        if symbol.endswith(".0"):
            symbol = symbol[:-2]
        if not symbol.isdigit():
            continue
        symbol = symbol.zfill(6)
        if len(symbol) != 6:
            continue

        if symbol.startswith(("000", "001", "002", "003", "600", "601", "603", "605")):
            board = "主板"
        elif symbol.startswith(("300", "301")):
            board = "创业板"
        else:
            continue

        name = None if pd.isna(item["名称"]) else str(item["名称"]).strip()
        normalized_name = (name or "").upper()
        if normalized_name.startswith(("ST", "*ST", "S*ST", "退市")):
            continue
        stocks_by_symbol[symbol] = {
            "symbol": symbol,
            "name": name or None,
            "board": board,
        }

    if not stocks_by_symbol:
        raise ValueError("A-share spot data contained no main-board or ChiNext stocks")
    return [stocks_by_symbol[symbol] for symbol in sorted(stocks_by_symbol)]


def fetch_supplemental_factors(symbol: str) -> tuple[pd.DataFrame, list[str]]:
    """Fetch recent chip concentration and main-fund flow data from AkShare."""
    data = pd.DataFrame(columns=["trade_date"])
    errors = []

    try:
        chip = _call_eastmoney(
            lambda: ak.stock_cyq_em(
                symbol=symbol,
                adjust=settings.akshare_adjust,
            )
        )
        if chip is None or chip.empty:
            errors.append("筹码集中度接口未返回数据")
        else:
            required = {"日期", "70集中度"}
            missing = required.difference(chip.columns)
            if missing:
                errors.append(f"筹码集中度响应缺少字段: {sorted(missing)}")
            else:
                chip_data = chip[["日期", "70集中度"]].rename(
                    columns={"日期": "trade_date", "70集中度": "chip_concentration_70"}
                )
                chip_data["trade_date"] = pd.to_datetime(
                    chip_data["trade_date"], errors="coerce"
                ).dt.date
                chip_data["chip_concentration_70"] = pd.to_numeric(
                    chip_data["chip_concentration_70"], errors="coerce"
                )
                data = chip_data.dropna(subset=["trade_date"])
                if data["chip_concentration_70"].notna().sum() < 6:
                    errors.append("筹码集中度有效历史不足6个交易日")
    except EastmoneyCircuitOpenError as exc:
        errors.append(str(exc))
        return data, errors
    except Exception as exc:
        errors.append(f"筹码集中度接口失败: {exc}")

    market = "sh" if symbol.startswith("6") else "bj" if symbol.startswith(("4", "8", "9")) else "sz"
    try:
        flow = _call_eastmoney(
            lambda: ak.stock_fund_flow_individual_hist_em(
                symbol=symbol,
                market=market,
            )
        )
        if flow is None or flow.empty:
            errors.append("个股资金流接口未返回数据")
        else:
            required = {"日期", "主力净流入-净额"}
            missing = required.difference(flow.columns)
            if missing:
                errors.append(f"个股资金流响应缺少字段: {sorted(missing)}")
            else:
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
                if flow_data["main_net_inflow"].notna().sum() < 5:
                    errors.append("主力资金有效历史不足5个交易日")
                data = data.merge(flow_data, on="trade_date", how="outer")
    except Exception as exc:
        errors.append(f"个股资金流接口失败: {exc}")

    if not data.empty:
        data = (
            data.sort_values("trade_date")
            .drop_duplicates("trade_date", keep="last")
            .reset_index(drop=True)
        )
    return data, errors


def fetch_active_sectors(limit: int = 5) -> list[dict]:
    """Return the most active industry and concept boards by turnover rate."""
    if limit < 1:
        raise ValueError("limit must be positive")

    concept_loader = getattr(
        ak.stock_board_concept_name_em,
        "__globals__",
        {},
    ).get("__stock_board_concept_name_em")
    clear_cache = getattr(concept_loader, "cache_clear", None)
    if callable(clear_cache):
        # AkShare caches this quote table for the process lifetime.
        clear_cache()

    board_sources = [
        ("industry", ak.stock_board_industry_name_em),
        ("concept", ak.stock_board_concept_name_em),
    ]
    boards = []
    for sector_type, fetcher in board_sources:
        frame = _call_eastmoney(fetcher)
        if frame is None or frame.empty:
            continue
        required = {"板块名称", "板块代码", "涨跌幅", "换手率"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"{sector_type} board response missing columns: {sorted(missing)}"
            )

        data = frame[list(required)].copy()
        data["换手率"] = pd.to_numeric(data["换手率"], errors="coerce")
        data["涨跌幅"] = pd.to_numeric(data["涨跌幅"], errors="coerce")
        data = data.dropna(subset=["板块名称", "板块代码", "换手率"])
        for item in data.to_dict("records"):
            boards.append(
                {
                    "type": sector_type,
                    "name": str(item["板块名称"]),
                    "code": str(item["板块代码"]),
                    "pct_change": (
                        None if pd.isna(item["涨跌幅"]) else float(item["涨跌幅"])
                    ),
                    "turnover_rate": float(item["换手率"]),
                }
            )

    if not boards:
        raise ValueError("No industry or concept board data with turnover rates")

    boards.sort(
        key=lambda board: (
            board["turnover_rate"],
            board["pct_change"] if board["pct_change"] is not None else float("-inf"),
        ),
        reverse=True,
    )
    return boards[:limit]


def fetch_sector_constituents(sector_type: str, board_code: str) -> list[dict]:
    """Fetch normalized stock codes and names for one AkShare board."""
    if sector_type == "industry":
        frame = _call_eastmoney(
            lambda: ak.stock_board_industry_cons_em(symbol=board_code)
        )
    elif sector_type == "concept":
        frame = _call_eastmoney(
            lambda: ak.stock_board_concept_cons_em(symbol=board_code)
        )
    else:
        raise ValueError(f"Unsupported sector type: {sector_type}")

    if frame is None or frame.empty:
        return []
    required = {"代码", "名称"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{sector_type} constituent response missing columns: {sorted(missing)}"
        )

    constituents = []
    for item in frame[["代码", "名称"]].dropna(subset=["代码"]).to_dict("records"):
        symbol = str(item["代码"]).strip()
        if symbol.endswith(".0"):
            symbol = symbol[:-2]
        if not symbol.isdigit():
            continue
        constituents.append(
            {
                "symbol": symbol.zfill(6),
                "name": None if pd.isna(item["名称"]) else str(item["名称"]),
            }
        )

    return list({item["symbol"]: item for item in constituents}.values())
