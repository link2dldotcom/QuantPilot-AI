from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import logging
import pandas as pd
from app.data_provider import (
    EastmoneyCircuitOpenError,
    IntradayDataUnavailableError,
    fetch_daily_bars,
    fetch_intraday_bars,
    fetch_industry_fund_flow,
    fetch_market_index_bars,
    PROVIDER_LABELS,
    fetch_board_stocks,
    fetch_industry_boards,
    fetch_stock_name_with_fallback,
    fetch_supplemental_factors,
    fetch_us_index_bars,
    latest_completed_daily_end_date,
)
from app.indicators import add_indicators
from app.scoring import coverage_group as scoring_coverage_group
from app.scoring import score_latest
from app.models import Stock
from app.market_filter import BENCHMARK_INDEX_CODE
from app.repository import (
    get_stocks,
    save_bars,
    save_supplemental_factors,
    load_bars,
    load_market_index_bars,
    save_scan,
    save_market_index_bars,
    add_scored_stocks_to_management,
)
from app.config import settings
from app.data_provider import CHINA_TIMEZONE
from app.mtf_strategy import evaluate_ashare_mtf
from app.backtest import (
    ENTRY_SCORE,
    EXIT_SCORE,
    backtest_bars,
    recommend_backtest_conditions,
)
from app.oversold_backtest import backtest_oversold_rebound
from app.boll_kdj_rsi_backtest import backtest_boll_kdj_rsi
from app.long_term_strategy import analyze_long_term
from app.volume_turnover_ma_strategy import analyze_volume_turnover_ma
from app.candlestick_strategy import analyze_candlestick
from app.left_side_strategy import analyze_left_side
from app.right_side_strategy import analyze_right_side
from app.bias_strategy import BIAS_SIGNAL_NAMES, analyze_bias


logger = logging.getLogger(__name__)


def sync_symbol(db, symbol: str, end_date: str | None = None):
    stock = db.get(Stock, symbol)
    name = stock.name if stock else None
    warnings = []
    if not name:
        try:
            name = fetch_stock_name_with_fallback(symbol)
        except Exception as exc:
            warnings.append(f"股票名称获取失败：{exc}")
        if name and stock:
            stock.name = name
            db.commit()

    frame = fetch_daily_bars(symbol, end_date=end_date)
    if frame.empty:
        return {
            "symbol": symbol,
            "name": name,
            "status": "no_data",
            "rows": 0,
            "warnings": warnings,
        }
    data_source_warning = frame.attrs.get("data_source_warning")
    if data_source_warning:
        warnings.append(data_source_warning)
    save_bars(db, symbol, frame)
    supplemental, supplemental_warnings = fetch_supplemental_factors(symbol, bars=frame)
    warnings.extend(supplemental_warnings)
    if not supplemental.empty:
        save_supplemental_factors(db, symbol, supplemental)
    return {
        "symbol": symbol,
        "name": name,
        "status": "partial" if warnings else "ok",
        "rows": len(frame),
        "latest_date": str(frame.iloc[-1]["trade_date"]),
        "data_source": frame.attrs.get("data_source"),
        "supplemental_rows": len(supplemental),
        "warnings": warnings,
    }


def sync_market_index(db, end_date: str | None = None):
    frame = fetch_market_index_bars(
        BENCHMARK_INDEX_CODE,
        end_date=end_date,
    )
    save_market_index_bars(db, BENCHMARK_INDEX_CODE, frame)
    warnings = []
    data_source_warning = frame.attrs.get("data_source_warning")
    if data_source_warning:
        warnings.append(data_source_warning)
    return {
        "index_code": BENCHMARK_INDEX_CODE,
        "status": "partial" if warnings else "ok",
        "latest_date": str(frame.iloc[-1]["trade_date"]),
        "data_source": frame.attrs.get("data_source"),
        "warnings": warnings,
    }


def market_review_report():
    us_index_specs = (
        (".INX", "标普500"),
        (".IXIC", "纳斯达克综合"),
        (".DJI", "道琼斯工业"),
    )
    a_share_index_specs = (
        ("000001", "上证综指"),
        ("399001", "深证成指"),
        ("399006", "创业板指"),
        ("000300", "沪深300"),
    )
    end_date = latest_completed_daily_end_date()
    start_date = (
        datetime.strptime(end_date, "%Y%m%d").date() - timedelta(days=30)
    ).strftime("%Y%m%d")
    errors = []
    a_share_frames = {}

    for code, name in a_share_index_specs:
        try:
            a_share_frames[code] = fetch_market_index_bars(
                code, start_date=start_date, end_date=end_date
            )
        except Exception as exc:
            errors.append(
                {"market": "A股", "symbol": code, "name": name, "message": str(exc)}
            )

    benchmark = a_share_frames.get("000001")
    if benchmark is None or benchmark.empty:
        raise RuntimeError("上证综指行情不可用，无法确定A股复盘日期")
    trade_date = max(benchmark["trade_date"])
    a_share_indices = []
    for code, name in a_share_index_specs:
        frame = a_share_frames.get(code)
        if frame is None:
            continue
        latest = frame.loc[frame["trade_date"] == trade_date]
        if latest.empty:
            errors.append(
                {
                    "market": "A股",
                    "symbol": code,
                    "name": name,
                    "message": f"缺少 {trade_date} 的指数收盘数据",
                }
            )
            continue
        row = latest.iloc[-1]
        a_share_indices.append(
            {
                "symbol": code,
                "name": name,
                "trade_date": trade_date.isoformat(),
                "close": float(row["close"]),
                "pct_change": (
                    None
                    if pd.isna(row["pct_change"])
                    else float(row["pct_change"])
                ),
                "data_source": frame.attrs.get("data_source", "unknown"),
            }
        )

    us_indices = []
    for symbol, name in us_index_specs:
        try:
            frame = fetch_us_index_bars(symbol)
            previous_sessions = frame.loc[frame["trade_date"] < trade_date]
            if previous_sessions.empty:
                raise ValueError(
                    f"没有早于A股交易日 {trade_date} 的美股交易日数据"
                )
            row = previous_sessions.iloc[-1]
            us_indices.append(
                {
                    "symbol": symbol,
                    "name": name,
                    "trade_date": row["trade_date"].isoformat(),
                    "close": float(row["close"]),
                    "pct_change": (
                        None
                        if pd.isna(row["pct_change"])
                        else float(row["pct_change"])
                    ),
                    "data_source": frame.attrs.get("data_source", "unknown"),
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "market": "美股",
                    "symbol": symbol,
                    "name": name,
                    "message": str(exc),
                }
            )

    if not us_indices:
        raise RuntimeError("美股指数行情不可用：" + "；".join(
            item["message"] for item in errors if item["market"] == "美股"
        ))

    us_changes = [
        item["pct_change"]
        for item in us_indices
        if item["pct_change"] is not None
    ]
    us_average_change = (
        sum(us_changes) / len(us_changes) if us_changes else None
    )
    shanghai = next(
        (item for item in a_share_indices if item["symbol"] == "000001"),
        None,
    )
    a_share_change = shanghai["pct_change"] if shanghai else None
    if us_average_change is None or a_share_change is None:
        summary = "指数涨跌数据不完整，暂无法比较隔夜美股与A股表现。"
        relative_change = None
    else:
        relative_change = a_share_change - us_average_change
        if us_average_change > 0 and a_share_change > 0:
            summary = "隔夜美股主要指数整体上涨，上证综指当日也上涨，方向一致。"
        elif us_average_change < 0 and a_share_change < 0:
            summary = "隔夜美股主要指数整体下跌，上证综指当日也下跌，方向一致。"
        elif us_average_change > 0 and a_share_change <= 0:
            summary = "隔夜美股主要指数整体上涨，但上证综指当日未跟涨。"
        elif us_average_change < 0 and a_share_change >= 0:
            summary = "隔夜美股主要指数整体下跌，上证综指当日表现相对抗跌。"
        else:
            summary = "隔夜美股主要指数整体接近平盘，A股方向参考自身指数表现。"

    return {
        "trade_date": trade_date.isoformat(),
        "us_session_date": us_indices[0]["trade_date"],
        "us_average_pct_change": us_average_change,
        "a_share_benchmark_pct_change": a_share_change,
        "relative_change_pct_points": relative_change,
        "summary": summary,
        "us_indices": us_indices,
        "a_share_indices": a_share_indices,
        "errors": errors,
    }


def scan_symbol(db, stock):
    return _score_symbol(db, stock.symbol, stock.name, persist=True)


def score_cached_symbol(db, symbol: str, name: str | None = None):
    return _score_symbol(db, symbol, name, persist=False)


def _score_symbol(db, symbol: str, name: str | None, persist: bool):
    bars = load_bars(db, symbol)
    response, result, latest_date = _score_bars(symbol, name, bars)
    if result is not None and persist:
        save_scan(db, symbol, latest_date, result)
    return response


def score_online_symbol(symbol: str, name: str | None = None):
    bars = fetch_daily_bars(symbol)
    response, _, _ = _score_bars(symbol, name, bars)
    return response


def _score_bars(symbol: str, name: str | None, bars):
    if len(bars) < settings.min_history_days:
        return {
            "symbol": symbol, "name": name, "status": "insufficient_data",
            "rows": len(bars), "required_rows": settings.min_history_days,
        }, None, None
    enriched = add_indicators(bars)
    result = score_latest(enriched)
    latest_date = enriched.iloc[-1]["trade_date"]
    coverage = result.get("coverage_group")
    if coverage is None:
        coverage = scoring_coverage_group(
            float(result.get("available_factors_weight_pct") or 0)
        )
    return {
        "symbol": symbol, "name": name, "status": "ok",
        "trade_date": str(latest_date), "close": result["metrics"]["close"],
        "total_score": result["total_score"], "signal": result["signal"],
        "factor_scores": result["factor_scores"], "metrics": result["metrics"],
        "available_factors_weight_pct": result["available_factors_weight_pct"],
        "coverage_group": coverage,
        "patterns": result["patterns"],
        "explanation": result["explanation"],
    }, result, latest_date


def _industry_rotation_signal(periods: dict) -> str:
    short_term = periods.get("3d", {}).get("pct_change")
    long_term = periods.get("20d", {}).get("pct_change")
    if short_term is None or long_term is None:
        return "数据不足"
    if short_term > 0 and long_term > 0:
        return "多周期偏强"
    if short_term <= 0 and long_term <= 0:
        return "多周期偏弱"
    if short_term > 0:
        return "短期转强"
    return "短期转弱"


def _industry_flow_signal(periods: dict) -> str:
    short_term = periods.get("3d", {}).get("net_inflow_yi")
    long_term = periods.get("20d", {}).get("net_inflow_yi")
    if short_term is None or long_term is None:
        return "数据不足"
    if short_term > 0 and long_term > 0:
        return "持续净流入"
    if short_term <= 0 and long_term <= 0:
        return "多周期净流出"
    if short_term > 0:
        return "短期净流入"
    return "近期净流出"


def _industry_startup_signal(periods: dict) -> dict:
    """Flag industries whose move looks newly started.

    Rule: today's gain ranks in the top 15, today's net inflow is positive,
    and at least one of the 5-day / 20-day gains is still non-positive.
    """
    today = periods.get("1d") or {}
    five = periods.get("5d") or {}
    twenty = periods.get("20d") or {}
    rank = today.get("rank")
    pct_today = today.get("pct_change")
    net_today = today.get("net_inflow_yi")
    pct_five = five.get("pct_change")
    pct_twenty = twenty.get("pct_change")
    if None in (rank, pct_today, net_today, pct_five, pct_twenty):
        return {"startup": False, "startup_detail": "数据不足"}
    strong_today = rank <= 15 and pct_today > 0 and net_today > 0
    prior_weak = pct_five <= 0 or pct_twenty <= 0
    detail = (
        f"今日 {pct_today:+.2f}%（第{int(rank)}名），"
        f"主力净流入 {net_today:+.2f} 亿，"
        f"5日 {pct_five:+.2f}% / 20日 {pct_twenty:+.2f}%"
    )
    return {"startup": strong_today and prior_weak, "startup_detail": detail}


def _industry_persistence(periods: dict) -> dict:
    """评估行业涨跌与资金流在3/5/10/20日周期上的持续性。"""
    horizon_keys = ("3d", "5d", "10d", "20d")
    price_changes = [
        periods.get(key, {}).get("pct_change")
        for key in horizon_keys
    ]
    net_flows = [
        periods.get(key, {}).get("net_inflow_yi")
        for key in horizon_keys
    ]
    if any(value is None for value in price_changes + net_flows):
        return {
            "persistence_score": None,
            "persistence_label": "数据不足",
            "persistence_detail": "至少需要3/5/10/20日涨跌与资金流数据。",
        }

    positive_price = sum(float(value) > 0 for value in price_changes)
    positive_flow = sum(float(value) > 0 for value in net_flows)
    negative_price = sum(float(value) < 0 for value in price_changes)
    negative_flow = sum(float(value) < 0 for value in net_flows)
    score = positive_price + positive_flow - negative_price - negative_flow

    if positive_price >= 3 and positive_flow >= 3:
        label = "强持续"
    elif positive_price >= 2 or positive_flow >= 2:
        label = "有持续"
    elif negative_price >= 3 and negative_flow >= 3:
        label = "持续转弱"
    else:
        label = "信号分歧"
    detail = (
        f"涨跌正周期{positive_price}/4，资金流正周期{positive_flow}/4；"
        f"综合持续分{score:+d}"
    )
    return {
        "persistence_score": score,
        "persistence_label": label,
        "persistence_detail": detail,
    }


def industry_rotation_review():
    period_labels = {
        "1d": "即时",
        "3d": "3日",
        "5d": "5日",
        "10d": "10日",
        "20d": "20日",
    }
    industries = {}
    period_status = {}

    for period, label in period_labels.items():
        try:
            frame = fetch_industry_fund_flow(period)
        except Exception as exc:
            period_status[period] = {
                "label": label,
                "available": False,
                "industry_count": 0,
                "error": str(exc),
            }
            continue

        records = frame.to_dict("records")
        for item in records:
            name = item["industry"]
            industry = industries.setdefault(
                name,
                {
                    "industry": name,
                    "industry_index": item.get("industry_index"),
                    "company_count": item.get("company_count"),
                    "leading_stock": item.get("leading_stock"),
                    "leading_stock_pct_change": item.get(
                        "leading_stock_pct_change"
                    ),
                    "periods": {},
                },
            )
            industry["periods"][period] = {
                "rank": item.get("rank"),
                "pct_change": item.get("pct_change"),
                "inflow_yi": item.get("inflow_yi"),
                "outflow_yi": item.get("outflow_yi"),
                "net_inflow_yi": item.get("net_inflow_yi"),
            }

        period_status[period] = {
            "label": label,
            "available": True,
            "industry_count": len(records),
            "error": None,
        }

    if not industries:
        failures = "；".join(
            f"{period_status[period]['label']}：{period_status[period]['error']}"
            for period in period_labels
        )
        raise RuntimeError(f"所有行业资金流周期均不可用：{failures}")

    results = []
    for industry in industries.values():
        industry["rotation_signal"] = _industry_rotation_signal(
            industry["periods"]
        )
        industry["flow_signal"] = _industry_flow_signal(industry["periods"])
        industry.update(_industry_startup_signal(industry["periods"]))
        industry.update(_industry_persistence(industry["periods"]))
        results.append(industry)

    results.sort(
        key=lambda item: (
            item["periods"].get("1d", {}).get("net_inflow_yi") is not None,
            item["periods"].get("1d", {}).get("net_inflow_yi") or float("-inf"),
        ),
        reverse=True,
    )
    return {
        "as_of_date": datetime.now(CHINA_TIMEZONE).date().isoformat(),
        "data_source": "同花顺行业资金流",
        "flow_unit": "亿元",
        "period_options": [
            {"key": period, "label": label}
            for period, label in period_labels.items()
        ],
        "period_status": period_status,
        "industry_count": len(results),
        "industries": results,
    }


def industry_board_options():
    snapshot = fetch_industry_boards()
    boards = snapshot["boards"]
    return {
        "count": len(boards),
        "data_source": snapshot["data_source_label"],
        "warning": snapshot["warning"],
        "boards": boards,
    }


def board_top_stocks(db, board: str, limit: int = 10):
    board_name = (board or "").strip()
    if not board_name:
        raise ValueError("请选择要筛选的板块")
    candidates = fetch_board_stocks(board_name)
    source_key = candidates[0].get("source") if candidates else None
    data_source = PROVIDER_LABELS.get(source_key, source_key) if source_key else None
    scored = []
    insufficient_history_count = 0
    failures = []

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_stocks = {
            executor.submit(
                score_online_symbol, stock["symbol"], stock["name"]
            ): stock
            for stock in candidates
        }
        for future in as_completed(future_stocks):
            stock = future_stocks[future]
            try:
                result = future.result()
            except Exception as exc:
                failures.append({"symbol": stock["symbol"], "message": str(exc)})
                continue
            if result["status"] != "ok":
                insufficient_history_count += 1
                continue
            result["board"] = board_name
            scored.append(result)

    coverage_rank = {"full": 4, "high": 3, "medium": 2, "low": 1}
    scored.sort(
        key=lambda result: (
            -coverage_rank.get(result.get("coverage_group"), 0),
            -result["total_score"],
            result["symbol"],
        )
    )
    qualified = [result for result in scored if result["total_score"] > 80]
    selected = qualified[:limit]
    if selected:
        add_scored_stocks_to_management(db, selected)
    return {
        "board": board_name,
        "limit": limit,
        "data_source": data_source,
        "minimum_score_exclusive": 80,
        "candidate_count": len(candidates),
        "scored_count": len(scored),
        "qualified_count": len(qualified),
        "insufficient_history_count": insufficient_history_count,
        "error_count": len(failures),
        "failures": failures[:10],
        "managed_stock_count": len(selected),
        "data_scope": f"仅筛选「{board_name}」板块当前在市股票，排除ST及退市标记；每次从行情源获取板块成分股和日线，不读取或更新本地历史行情。入选结果自动加入股票管理列表。评分按覆盖权重直接求和，缺失因子不计分、不归一化；列表按因子覆盖率分组。",
        "stocks": selected,
    }


def scan_universe(db, symbol: str | None = None, score_sort: str = "desc"):
    if score_sort not in {"asc", "desc"}:
        raise ValueError("score_sort must be 'asc' or 'desc'")
    stocks = get_stocks(db, symbol)
    results = [scan_symbol(db, stock) for stock in stocks]
    coverage_rank = {"full": 4, "high": 3, "medium": 2, "low": 1}

    def sort_key(item):
        coverage = coverage_rank.get(item.get("coverage_group"), 0)
        score = item.get("total_score")
        if score is None:
            score_key = -1
        else:
            score_key = score if score_sort == "asc" else -score
        return (
            -coverage,
            score_key,
            item.get("symbol", ""),
        )

    return sorted(results, key=sort_key)


def _analysis_pool_advice(analysis: dict, stock) -> dict:
    """Map a long-term style analysis signal onto the strategy-pool advice shape."""
    signal = analysis["signal"]
    action = {"buy_watch": "buy", "exit": "sell"}.get(signal["action"])
    if action is None:
        action = "hold" if stock.quantity > 0 else "wait"
    return {
        "trade_date": analysis["as_of_date"],
        "close": analysis["indicators"]["close"],
        "action": action,
        "title": signal["title"],
        "detail": signal["detail"],
        "suggested_quantity": (
            analysis["position"]["suggested_quantity"] if action == "buy" else 0
        ),
        "score": signal["total_score"],
    }


def _long_term_pool_advice(db, stock) -> dict:
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    return _analysis_pool_advice(analyze_long_term(bars, symbol=stock.symbol), stock)


def _bias_pool_advice(db, stock) -> dict:
    """Map separate BIAS observations to pool advice without treating them as orders."""
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    analysis = analyze_bias(bars, symbol=stock.symbol)
    signals = analysis["signals"]
    confirmed = [
        BIAS_SIGNAL_NAMES[key]
        for key, signal in signals.items()
        if signal["status"] == "confirmed"
    ]
    watching = [
        BIAS_SIGNAL_NAMES[key]
        for key, signal in signals.items()
        if signal["status"] == "watch"
    ]
    if confirmed:
        title = "BIAS确认信号·待人工风控核验"
        detail = f"已确认：{'、'.join(confirmed)}。"
    elif watching:
        title = "BIAS观察中"
        detail = f"观察信号：{'、'.join(watching)}。"
    else:
        title = "未触发BIAS信号"
        detail = "超跌观察、趋势回踩与底背离条件均未触发。"

    score = analysis["score"]
    risk_checks = analysis["score"]["hard_risk_filters"]
    risk_summary = "；".join(
        f"{item['name']}：{'通过' if item['passed'] is True else '未通过' if item['passed'] is False else '待核验'}"
        for item in risk_checks
    )
    signal_summary = "；".join(
        f"{BIAS_SIGNAL_NAMES[key]}：{signals[key]['status']}"
        for key in BIAS_SIGNAL_NAMES
    )
    detail = (
        f"{detail} {signal_summary}；BIAS评分 {score['total_score']:.1f}/100"
        f"（可用权重 {score['available_weight_pct']:.0f}%）；硬风控：{risk_summary}。"
        "该筛选只做研究提示，风险收益比须人工确认，不产生买卖委托。"
    )
    return {
        "trade_date": analysis["as_of_date"],
        "close": analysis["indicators"]["close"],
        "action": "hold" if stock.quantity > 0 else "wait",
        "title": title,
        "detail": detail,
        "suggested_quantity": 0,
        "score": score["total_score"],
    }


def _candlestick_pool_advice(db, stock) -> dict:
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    return _analysis_pool_advice(analyze_candlestick(bars, symbol=stock.symbol), stock)


def _right_side_pool_advice(db, stock) -> dict:
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    analysis = analyze_right_side(bars, symbol=stock.symbol)
    stage = analysis["state"]["stage"]
    plan = analysis["plan"]
    signal = analysis["signal"]
    if stage == "first_entry_ready":
        action = "buy"
        suggested_quantity = plan["first_quantity"]
    elif stage == "add_ready":
        action = "buy"
        suggested_quantity = plan["add_quantity"]
    else:
        action = "hold" if stock.quantity > 0 else "wait"
        suggested_quantity = 0
    detail = signal["detail"]
    if action == "buy":
        detail = (
            f"{detail} 计划首笔 {plan['first_quantity']} 股（60%）、"
            f"加仓 {plan['add_quantity']} 股（40%）。"
        )
    return {
        "trade_date": analysis["as_of_date"],
        "close": analysis["indicators"]["close"],
        "action": action,
        # 用阶段标签作为依据类别，便于在股票池里按“等待突破 / 等待回踩 / 可建仓”等筛选
        "title": analysis["state"].get("stage_label") or signal["title"],
        "detail": detail,
        "suggested_quantity": suggested_quantity,
        "score": None,
    }


def _left_side_pool_advice(db, stock) -> dict:
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    analysis = analyze_left_side(bars, symbol=stock.symbol)
    state = analysis["state"]
    stage = state["stage"]
    plan = analysis["plan"]
    signal = analysis["signal"]
    quantities = plan["tranche_quantities"]
    detail = signal["detail"]
    if stage == "first_entry_ready":
        action = "buy"
        suggested_quantity = quantities[0]
        detail = (
            f"{detail} 计划首笔 {quantities[0]} 股（30%），"
            f"后续加仓 {quantities[1]} 股（40%）、补仓 {quantities[2]} 股（30%）。"
        )
    elif stage == "add2_ready":
        action = "buy"
        suggested_quantity = quantities[1]
        detail = f"{detail} 计划加仓 {quantities[1]} 股（40%）。"
    elif stage == "add3_ready":
        action = "buy"
        suggested_quantity = quantities[2]
        detail = f"{detail} 计划补仓 {quantities[2]} 股（30%）。"
    elif stage == "exit_ready":
        action = "sell"
        suggested_quantity = 0
    else:
        action = "hold" if stock.quantity > 0 else "wait"
        suggested_quantity = 0
    return {
        "trade_date": analysis["as_of_date"],
        "close": analysis["indicators"]["close"],
        "action": action,
        # 用阶段标签作为依据类别，便于在股票池里按“等待超跌 / 可建首笔 / 可加仓”等筛选
        "title": state.get("stage_label") or signal["title"],
        "detail": detail,
        "suggested_quantity": suggested_quantity,
        "score": None,
    }


LOW_POSITION_SURGE_VOLUME_RATIO = 1.3
LOW_POSITION_SURGE_TURNOVER_RATIO = 1.2
LOW_POSITION_SURGE_MA55_PREMIUM = 0.03
LOW_POSITION_SURGE_MAX_GAIN_FROM_LOW = 0.60
LOW_POSITION_SURGE_BUDGET_PCT = 0.20


def _to_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def _low_position_surge_pool_advice(db, stock) -> dict:
    """低位放量启动：首次放量站上 MA55 且仍处低位的启动日筛选。"""
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    if len(bars) < 60:
        raise ValueError(f"Insufficient history: got {len(bars)} rows; need at least 60")

    data = add_indicators(bars)
    last = data.iloc[-1]
    prev = data.iloc[-2]
    close = float(last["close"])
    ma55 = _to_float(last.get("ma55"))
    prev_close = _to_float(prev.get("close"))
    prev_ma55 = _to_float(prev.get("ma55"))
    volume_multiple = None
    volume_ma20 = _to_float(last.get("volume_ma20"))
    if volume_ma20:
        volume_multiple = float(last["volume"]) / volume_ma20
    turnover_multiple = None
    turnover_ma20 = _to_float(last.get("turnover_ma20"))
    turnover = _to_float(last.get("turnover_rate"))
    if turnover_ma20 and turnover is not None:
        turnover_multiple = turnover / turnover_ma20
    low60 = float(data["low"].tail(60).min())
    premium = None if not ma55 else close / ma55 - 1
    gain_from_low = None if not low60 else close / low60 - 1

    first_cross = (
        ma55 is not None
        and prev_close is not None
        and prev_ma55 is not None
        and close > ma55
        and prev_close <= prev_ma55
    )
    checks = [
        (
            "首次收盘站上 MA55（偏离 ≤3%）",
            first_cross and premium is not None and premium <= LOW_POSITION_SURGE_MA55_PREMIUM,
            f"收盘 {close:.2f} / MA55 {ma55:.2f}（{premium * 100:+.1f}%）" if ma55 else "MA55 数据不足",
        ),
        (
            f"成交量 ≥{LOW_POSITION_SURGE_VOLUME_RATIO:g} 倍 20 日均量",
            volume_multiple is not None and volume_multiple >= LOW_POSITION_SURGE_VOLUME_RATIO,
            f"{volume_multiple:.2f} 倍" if volume_multiple is not None else "成交量为空",
        ),
        (
            f"换手率 ≥{LOW_POSITION_SURGE_TURNOVER_RATIO:g} 倍 20 日均换手",
            turnover_multiple is not None and turnover_multiple >= LOW_POSITION_SURGE_TURNOVER_RATIO,
            f"{turnover_multiple:.2f} 倍" if turnover_multiple is not None else "换手率数据缺失",
        ),
        (
            "距 60 日低点涨幅 ≤60%",
            gain_from_low is not None and gain_from_low <= LOW_POSITION_SURGE_MAX_GAIN_FROM_LOW,
            f"+{gain_from_low * 100:.1f}%" if gain_from_low is not None else "低点数据不足",
        ),
    ]
    passed = all(item[1] for item in checks)
    as_of = pd.Timestamp(last["trade_date"]).date().isoformat()

    if passed:
        budget = 100_000 * LOW_POSITION_SURGE_BUDGET_PCT
        quantity = int(budget / (close * 1.001) / 100) * 100
        detail = (
            "低位首次放量站上 MA55："
            + "；".join(f"{label}（{detail}）" for label, _, detail in checks)
            + f"。计划按 20% 仓位买入约 {quantity} 股。"
        )
        return {
            "trade_date": as_of,
            "close": round(close, 3),
            "action": "buy",
            "title": "低位放量启动",
            "detail": detail,
            "suggested_quantity": quantity,
            "score": None,
        }

    unmet = [f"{label}（{detail}）" for label, ok, detail in checks if not ok]
    return {
        "trade_date": as_of,
        "close": round(close, 3),
        "action": "hold" if stock.quantity > 0 else "wait",
        "title": "未触发低位放量启动",
        "detail": "未满足：" + "；".join(unmet) if unmet else "条件尚未满足",
        "suggested_quantity": 0,
        "score": None,
    }


def _volume_turnover_pool_advice(db, stock) -> dict:
    """量比换手均线：按九阶段口诀把最新日线归类并给出操作建议。"""
    bars = load_bars(db, stock.symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {stock.symbol}; fetch data first")
    analysis = analyze_volume_turnover_ma(
        bars,
        symbol=stock.symbol,
        position_quantity=stock.quantity,
    )
    action = {
        "buy_watch": "buy",
        "sell": "sell",
        "hold": "hold",
        "wait": "wait",
    }[analysis["signal"]["action"]]
    detail = analysis["signal"]["detail"]
    if action == "buy" and analysis["suggested_quantity"] == 0:
        detail += " 当前价高于账户可用资金可买数量，建议先补充资金再执行。"
    title = f"量比换手均线·{analysis['stage_name']}"
    if analysis.get("overheat", {}).get("overheated"):
        title += "（过热过滤）"
    return {
        "trade_date": analysis["as_of_date"],
        "close": round(analysis["close"], 3),
        "action": action,
        "title": title,
        "detail": detail,
        "suggested_quantity": analysis["suggested_quantity"] if action == "buy" else 0,
        "score": None,
    }


def screen_strategy_pool(
    db,
    strategy: str = "oversold_rebound",
    entry_score_threshold: int = ENTRY_SCORE,
    exit_score_threshold: int = EXIT_SCORE,
):
    if strategy not in {
        "score_threshold",
        "oversold_rebound",
        "boll_kdj_rsi",
        "long_term_trend",
        "candlestick_pattern",
        "right_side_pullback",
        "left_side_reversion",
        "low_position_surge",
        "volume_turnover_ma",
        "bias",
    }:
        raise ValueError(f"Unknown strategy: {strategy}")
    if strategy == "score_threshold":
        if not 0 <= entry_score_threshold <= 100:
            raise ValueError("entry_score_threshold must be between 0 and 100")
        if not 0 <= exit_score_threshold <= 100:
            raise ValueError("exit_score_threshold must be between 0 and 100")
        if exit_score_threshold >= entry_score_threshold:
            raise ValueError(
                "exit_score_threshold must be less than entry_score_threshold"
            )

    stocks = get_stocks(db)
    rows = []
    for stock in stocks:
        row = {
            "symbol": stock.symbol,
            "name": stock.name,
            "group": stock.group,
            "position_quantity": stock.quantity,
            "status": "ok",
        }
        try:
            if strategy == "long_term_trend":
                row.update(_long_term_pool_advice(db, stock))
            elif strategy == "bias":
                row.update(_bias_pool_advice(db, stock))
            elif strategy == "candlestick_pattern":
                row.update(_candlestick_pool_advice(db, stock))
            elif strategy == "right_side_pullback":
                row.update(_right_side_pool_advice(db, stock))
            elif strategy == "left_side_reversion":
                row.update(_left_side_pool_advice(db, stock))
            elif strategy == "low_position_surge":
                row.update(_low_position_surge_pool_advice(db, stock))
            elif strategy == "volume_turnover_ma":
                row.update(_volume_turnover_pool_advice(db, stock))
            else:
                result = backtest_symbol(
                    db,
                    stock.symbol,
                    entry_score_threshold=entry_score_threshold,
                    exit_score_threshold=exit_score_threshold,
                    strategy=strategy,
                )
                advice = result.get("today_advice")
                chart_data = result.get("chart_data") or []
                if advice is None or not chart_data:
                    raise ValueError("策略未能生成最新交易日操作参考")
                row.update(
                    {
                        "trade_date": advice["signal_date"],
                        "close": chart_data[-1]["close"],
                        "action": advice["action"],
                        "title": advice["title"],
                        "detail": advice["detail"],
                        "suggested_quantity": advice["suggested_quantity"],
                        "score": advice.get("score"),
                    }
                )
        except ValueError as exc:
            message = str(exc)
            row.update(
                {
                    "status": (
                        "insufficient_data"
                        if "history" in message.lower()
                        or "stored daily bars" in message.lower()
                        or "根日线" in message
                        else "error"
                    ),
                    "message": message,
                }
            )
        except Exception as exc:
            logger.exception("Strategy pool screening failed for %s", stock.symbol)
            row.update({"status": "error", "message": str(exc)})
        rows.append(row)

    action_counts = {
        action: sum(
            1 for row in rows
            if row["status"] == "ok" and row.get("action") == action
        )
        for action in ("buy", "sell", "reduce", "wait", "hold")
    }
    return {
        "strategy": strategy,
        "entry_score_threshold": entry_score_threshold,
        "exit_score_threshold": exit_score_threshold,
        "total_count": len(stocks),
        "screened_count": sum(row["status"] == "ok" for row in rows),
        "unavailable_count": sum(row["status"] != "ok" for row in rows),
        "action_counts": action_counts,
        "stocks": rows,
    }


def backtest_symbol(
    db,
    symbol: str,
    initial_capital: float = 100_000,
    cost_rate: float = 0.001,
    entry_score_threshold: int = ENTRY_SCORE,
    exit_score_threshold: int = EXIT_SCORE,
    strategy: str = "score_threshold",
    include_intraday_advice: bool = False,
):
    bars = load_bars(db, symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {symbol}; fetch data first")
    stock = db.get(Stock, symbol)
    market_index_bars = load_market_index_bars(db, BENCHMARK_INDEX_CODE)
    position_quantity = stock.quantity if stock else 0
    if strategy == "oversold_rebound":
        hourly_bars = None
        hourly_advice_as_of = None
        hourly_advice_warning = None
        if include_intraday_advice:
            hourly_advice_as_of = datetime.now(CHINA_TIMEZONE)
            hourly_start = (
                hourly_advice_as_of - timedelta(days=90)
            ).strftime("%Y-%m-%d 09:30:00")
            try:
                hourly_bars = fetch_intraday_bars(
                    symbol,
                    "60",
                    start_date=hourly_start,
                    end_date=hourly_advice_as_of.strftime("%Y-%m-%d %H:%M:%S"),
                )
                hourly_advice_warning = hourly_bars.attrs.get("data_source_warning")
            except (
                EastmoneyCircuitOpenError,
                IntradayDataUnavailableError,
                ValueError,
            ) as exc:
                hourly_advice_warning = str(exc)
                logger.warning(
                    "60-minute MACD unavailable for %s: %s",
                    symbol,
                    exc,
                )
        result = backtest_oversold_rebound(
            bars,
            initial_capital=initial_capital,
            position_quantity=position_quantity,
            cost_price=stock.cost_price if stock else None,
            market_index_bars=market_index_bars,
            hourly_bars=hourly_bars,
            hourly_advice_as_of=hourly_advice_as_of,
            hourly_advice_warning=hourly_advice_warning,
        )
    elif strategy == "boll_kdj_rsi":
        result = backtest_boll_kdj_rsi(
            bars,
            initial_capital=initial_capital,
            position_quantity=position_quantity,
            cost_price=stock.cost_price if stock else None,
        )
    elif strategy == "score_threshold":
        result = backtest_bars(
            bars,
            initial_capital=initial_capital,
            cost_rate=cost_rate,
            minimum_history_days=settings.min_history_days,
            entry_score_threshold=entry_score_threshold,
            exit_score_threshold=exit_score_threshold,
            position_quantity=position_quantity,
            market_index_bars=market_index_bars,
        )
    else:
        raise ValueError(f"Unknown backtest strategy: {strategy}")
    return {
        "symbol": symbol,
        "stock_name": stock.name if stock else None,
        **result,
    }


def analyze_ashare_mtf_symbol(
    db,
    symbol: str,
    initial_capital: float = 100_000,
):
    """Fetch recent hourly bars on demand and evaluate the latest MTF setup."""
    daily_bars = load_bars(db, symbol)
    if daily_bars.empty:
        raise ValueError(f"No stored daily bars for {symbol}; sync data first")

    now = datetime.now(CHINA_TIMEZONE)
    hourly_start = (now - timedelta(days=180)).strftime("%Y-%m-%d 09:30:00")
    hourly_bars = fetch_intraday_bars(
        symbol,
        "60",
        start_date=hourly_start,
        end_date=now.strftime("%Y-%m-%d %H:%M:%S"),
    )
    stock = db.get(Stock, symbol)
    result = evaluate_ashare_mtf(
        daily_bars,
        hourly_bars,
        load_market_index_bars(db, BENCHMARK_INDEX_CODE),
        now=now,
        position_quantity=stock.quantity if stock else 0,
        initial_capital=initial_capital,
    )
    result.update(
        {
            "symbol": symbol,
            "stock_name": stock.name if stock else None,
            "daily_data_date": str(daily_bars.iloc[-1]["trade_date"]),
            "intraday_data_source": (
                f'{hourly_bars.attrs.get("data_source", "unknown")}'
            ),
        }
    )
    return result


def recommend_backtest_symbol(
    db,
    symbol: str,
    initial_capital: float = 100_000,
    cost_rate: float = 0.001,
):
    bars = load_bars(db, symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {symbol}; fetch data first")
    market_index_bars = load_market_index_bars(db, BENCHMARK_INDEX_CODE)
    recommendation = recommend_backtest_conditions(
        bars,
        initial_capital=initial_capital,
        cost_rate=cost_rate,
        minimum_history_days=settings.min_history_days,
        market_index_bars=market_index_bars,
    )
    result = backtest_bars(
        bars,
        initial_capital=initial_capital,
        cost_rate=cost_rate,
        minimum_history_days=settings.min_history_days,
        entry_score_threshold=recommendation["entry_score_threshold"],
        exit_score_threshold=recommendation["exit_score_threshold"],
        market_index_bars=market_index_bars,
    )
    stock = db.get(Stock, symbol)
    return {
        **recommendation,
        "backtest": {
            "symbol": symbol,
            "stock_name": stock.name if stock else None,
            **result,
        },
    }
