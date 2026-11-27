"""Deterministic portfolio diagnosis with an optional LLM portfolio review.

The deterministic part only reuses existing analysis results (six-factor score,
long-term trend, candlestick patterns, oversold rebound and Boll/KDJ/RSI
strategies). It does not introduce new thresholds or modify any strategy.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.llm_client import chat
from app.repository import get_stocks
from app.stock_agent import ACTION_LABELS, build_stock_context

STRATEGY_LABELS = {
    "oversold_rebound": "量价共振超跌反弹",
    "boll_kdj_rsi": "布林KDJ RSI共振",
}

PORTFOLIO_SYSTEM_PROMPT = (
    "你是一名严谨的A股持仓风险审阅分析师。只能依据用户提供的组合数据与系统策略信号进行分析，"
    "不得编造行情、财务或资金数据；数据缺失时必须明确说明。"
    "请输出四部分：1) 组合整体风险概览；2) 需要优先关注的持仓及原因（引用具体数值与单位）；"
    "3) 每只股票后续应重点跟踪的条件或价位；4) 风险提示。"
    "单位口径：价格与成本为元，数量为股，市值与盈亏为元，比例为%。"
    "请明确区分确定性策略信号与大模型推断，不要给出确定性收益承诺，"
    "结尾注明“仅供研究参考，不构成投资建议”。"
)


def _round(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _text(value: Any, digits: int = 2) -> str:
    number = _round(value, digits)
    return "—" if number is None else f"{number:,.{digits}f}"


def _risk_flags(context: dict[str, Any]) -> list[str]:
    """Collect facts derived from existing signals without adding new thresholds."""
    flags: list[str] = []
    latest = context.get("latest") or {}
    close = latest.get("close")
    long_term = context.get("long_term") or {}
    position = long_term.get("position") or {}
    stop_price = position.get("stop_price")
    if close is not None and stop_price is not None and close <= stop_price:
        flags.append(
            f"收盘 {close:.2f} 元已不高于中长期ATR止损参考价 {stop_price:.2f} 元"
        )

    trends = long_term.get("trends") or {}
    if (
        (trends.get("daily") or {}).get("trend") == "down"
        and (trends.get("weekly") or {}).get("trend") == "down"
    ):
        flags.append("周线与日线趋势同时向下")

    score = context.get("score") or {}
    if score.get("signal") == "avoid":
        flags.append(f"六因子评分信号为回避（总分 {_round(score.get('total_score'), 1)}）")

    for key, label in STRATEGY_LABELS.items():
        advice = (context.get("strategy_advice") or {}).get(key) or {}
        action = advice.get("action")
        if action in ("sell", "reduce"):
            flags.append(
                f"{label}策略提示{ACTION_LABELS.get(action, action)}：{advice.get('title', '')}"
            )
    return flags


def _strategy_summary(context: dict[str, Any]) -> list[dict[str, Any]]:
    summary = []
    for key, label in STRATEGY_LABELS.items():
        advice = (context.get("strategy_advice") or {}).get(key)
        if not advice:
            continue
        action = advice.get("action")
        summary.append(
            {
                "strategy": key,
                "label": label,
                "action": action,
                "action_label": ACTION_LABELS.get(action, action),
                "title": advice.get("title"),
                "signal_date": advice.get("signal_date"),
            }
        )
    return summary


def _diagnose_holding(db: Session, stock) -> dict[str, Any]:
    quantity = int(stock.quantity or 0)
    base = {
        "symbol": stock.symbol,
        "name": stock.name,
        "group": stock.group,
        "quantity": quantity,
        "cost_price": _round(stock.cost_price),
        "data_available": False,
        "as_of_date": None,
        "close": None,
        "market_value": None,
        "pnl": None,
        "pnl_pct": None,
        "total_score": None,
        "score_signal": None,
        "daily_trend": None,
        "weekly_trend": None,
        "stop_price": None,
        "strategy_advice": [],
        "risk_flags": [],
        "warnings": [],
        "message": None,
    }
    try:
        context = build_stock_context(db, stock.symbol)
    except Exception as exc:
        base["message"] = f"诊断不可用：{exc}"
        return base

    latest = context.get("latest") or {}
    close = latest.get("close")
    cost_price = stock.cost_price
    market_value = close * quantity if close is not None else None
    pnl = (
        (close - cost_price) * quantity
        if close is not None and cost_price
        else None
    )
    pnl_pct = (
        (close / cost_price - 1) * 100
        if close is not None and cost_price
        else None
    )
    long_term = context.get("long_term") or {}
    trends = long_term.get("trends") or {}
    position = long_term.get("position") or {}
    score = context.get("score") or {}

    base.update(
        {
            "data_available": True,
            "as_of_date": context.get("as_of_date"),
            "close": _round(close),
            "market_value": _round(market_value),
            "pnl": _round(pnl),
            "pnl_pct": _round(pnl_pct),
            "total_score": _round(score.get("total_score"), 1),
            "score_signal": score.get("signal"),
            "daily_trend": (trends.get("daily") or {}).get("trend"),
            "weekly_trend": (trends.get("weekly") or {}).get("trend"),
            "stop_price": _round(position.get("stop_price")),
            "strategy_advice": _strategy_summary(context),
            "risk_flags": _risk_flags(context),
            "warnings": context.get("warnings") or [],
        }
    )
    return base


def _format_prompt_markdown(result: dict[str, Any]) -> str:
    holdings = sorted(
        (item for item in result["holdings"] if item["data_available"]),
        key=lambda item: item["market_value"] or 0,
        reverse=True,
    )
    lines = [
        "# 持仓组合数据快照（来自系统本地数据）",
        "",
        f"- 数据截止日：{result['as_of_date'] or '—'}",
        f"- 持仓数量：{result['holding_count']} 只（其中 {len(holdings)} 只有可用行情）",
        f"- 总市值：{_text(result['total_market_value'])} 元；"
        f"总成本：{_text(result['total_cost_value'])} 元；"
        f"浮动盈亏：{_text(result['total_pnl'])} 元（{_text(result['total_pnl_pct'])}%）",
        "",
        "## 持仓明细（价格/成本单位：元；数量：股；比例：%）",
        "| 代码 | 名称 | 持仓 | 成本 | 现价 | 浮动盈亏 | 盈亏比例 | 六因子评分/信号 | "
        "日线趋势 | 周线趋势 | ATR止损参考 | 策略提示 | 风险标记 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    shown = holdings[:30]
    for item in shown:
        strategy_text = "；".join(
            f"{advice['label']}：{advice['action_label']}（{advice['title']}）"
            for advice in item["strategy_advice"]
        ) or "—"
        flags_text = "；".join(item["risk_flags"]) or "无"
        lines.append(
            f"| {item['symbol']} | {item['name'] or '—'} | {item['quantity']} | "
            f"{item['cost_price'] if item['cost_price'] is not None else '—'} | "
            f"{item['close']} | {item['pnl'] if item['pnl'] is not None else '—'} | "
            f"{item['pnl_pct'] if item['pnl_pct'] is not None else '—'} | "
            f"{item['total_score']} / {item['score_signal'] or '—'} | "
            f"{item['daily_trend'] or '—'} | {item['weekly_trend'] or '—'} | "
            f"{item['stop_price'] if item['stop_price'] is not None else '—'} | "
            f"{strategy_text} | {flags_text} |"
        )
    if len(holdings) > len(shown):
        lines.append("")
        lines.append(
            f"注：仅列出市值前 {len(shown)} 只，另有 "
            f"{len(holdings) - len(shown)} 只未发送给模型。"
        )
    if result["unavailable_symbols"]:
        lines.append("")
        lines.append(
            "以下持仓因本地行情不足未纳入 AI 解读："
            + "、".join(result["unavailable_symbols"])
        )
    return "\n".join(lines)


def diagnose_portfolio(
    db: Session,
    *,
    include_llm: bool = True,
    question: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Diagnose all enabled holdings using local data and existing strategies."""
    stocks = [stock for stock in get_stocks(db) if (stock.quantity or 0) > 0]
    if not stocks:
        raise ValueError("当前没有持仓股（数量大于0），请先在股票管理中维护持仓")

    holdings = [_diagnose_holding(db, stock) for stock in stocks]
    available = [item for item in holdings if item["data_available"]]

    total_market_value = sum(
        item["market_value"] for item in available if item["market_value"] is not None
    )
    total_cost_value = sum(
        (item["cost_price"] or 0) * item["quantity"]
        for item in available
        if item["cost_price"] is not None
    )
    total_pnl = sum(
        item["pnl"] for item in available if item["pnl"] is not None
    )
    total_pnl_pct = (
        total_pnl / total_cost_value * 100 if total_cost_value > 0 else None
    )

    result: dict[str, Any] = {
        "as_of_date": max(
            (item["as_of_date"] for item in available if item["as_of_date"]),
            default=None,
        ),
        "holding_count": len(holdings),
        "available_count": len(available),
        "unavailable_symbols": [
            item["symbol"] for item in holdings if not item["data_available"]
        ],
        "total_market_value": _round(total_market_value),
        "total_cost_value": _round(total_cost_value),
        "total_pnl": _round(total_pnl),
        "total_pnl_pct": _round(total_pnl_pct),
        "holdings": holdings,
        "ai_summary": None,
        "ai_provider": None,
        "ai_model": None,
        "ai_error": None,
        "data_scope": (
            "仅使用系统本地已同步日线与现有策略结果，不抓取实时行情；"
            "确定性信号与 AI 解读分开呈现，投资决策请以策略条件检查为准"
        ),
    }

    if not include_llm:
        return result
    if not available:
        result["ai_error"] = "没有可用行情数据，未生成 AI 解读"
        return result

    user_message = (
        f"{_format_prompt_markdown(result)}\n\n"
        f"用户关注点："
        f"{question.strip() if question and question.strip() else '请给出组合层面的持仓诊断与优先关注事项。'}"
    )
    try:
        summary = chat(
            [
                {"role": "system", "content": PORTFOLIO_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            provider=provider,
        )
        result["ai_summary"] = summary["content"]
        result["ai_provider"] = summary["provider"]
        result["ai_model"] = summary["model"]
    except Exception as exc:
        result["ai_error"] = f"AI 解读生成失败：{exc}"
    return result
