"""LLM stock analysis agent built on the data already stored in the system."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.bias_strategy import BIAS_SIGNAL_NAMES, analyze_bias
from app.candlestick_strategy import analyze_candlestick
from app.indicators import add_indicators
from app.llm_client import chat
from app.long_term_strategy import analyze_long_term
from app.models import Stock
from app.repository import load_bars
from app.scoring import score_latest
from app.volume_turnover_ma_strategy import analyze_volume_turnover_ma

SCORE_SIGNAL_LABELS = {
    "strong_watch": "强势观察",
    "watch": "观察",
    "wait": "等待",
    "avoid": "回避",
}
TREND_LABELS = {"up": "向上", "down": "向下", "sideways": "震荡"}
DIRECTION_LABELS = {"bullish": "看涨", "bearish": "看跌", "neutral": "中性"}
FACTOR_LABELS = {
    "trend": "趋势",
    "volume_price": "量价",
    "turnover": "换手",
    "momentum": "动量",
    "risk": "风险",
    "chip_concentration": "筹码集中度",
    "main_fund_flow": "主力资金",
}
ACTION_LABELS = {
    "buy": "买入",
    "sell": "卖出",
    "reduce": "减仓",
    "wait": "观望",
    "hold": "持有",
}

SYSTEM_PROMPT = (
    "你是一名严谨的A股投资研究分析师。你只能依据用户提供的系统数据进行分析，"
    "不得编造行情、财务或资金数据；数据缺失时必须明确说明。"
    "输出请包含四部分：1) 结论摘要（趋势、信号、风险）；2) 关键依据；"
    "3) 多空情景与各自的触发条件；4) 风险提示。"
    "“关键依据”必须先给出综合依据总结，覆盖六因子评分、中长期趋势、K线形态、量价关系、"
    "量比换手均线九阶段（阶段名、量比、相对换手、均线排列）、"
    "多周期共振交易及数据提示，引用具体数值与单位；必须单独解读日线量比与换手率，"
    "比较日线量比与此前5个交易日均量、换手率与自身20日均值的相对关系，并结合价格方向；"
    "成交量和换手率不等同于资金净流入，不能单独作为买卖结论。随后再包含三个子段落，分别以"
    "“量价共振超跌反弹策略条件检查：”“布林KDJ RSI共振策略条件检查：”和"
    "“多周期共振交易策略条件检查：”开头，逐条列出每个条件及其【通过】/【未通过】/【未纳入】"
    "状态与数值依据，不得省略、合并或改写条件名。"
    "当BIAS分析可用时，还必须分别解读BIAS6、BIAS12、BIAS24及BIAS综合评分，"
    "将BIAS_OVERSOLD、BIAS_PULLBACK、BIAS_DIVERGENCE作为三类独立信号逐项说明；"
    "明确给出规则动作分类（买入观察、卖出观察、减仓观察或观察）及触发依据；"
    "不得仅凭BIAS或总分给出最终买入结论，风险收益比待核验时必须明确说明。"
    "所有数值必须带单位：价格用元，成交量用手（1手=100股），百分比用%，量比及相对均值用倍。"
    "回答使用纯文本排版，用“一、”“二、”或数字编号分层，不要使用 #、##、表格或代码块。"
    "不要给出确定性收益承诺，结尾注明“仅供研究参考，不构成投资建议”。"
)


def _num(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return round(number, digits)


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    number = _num(value, digits)
    if number is None:
        return "—"
    return f"{number:,.{digits}f}{suffix}"


def _load_strategy_advice(
    db: Session, symbol: str, strategy: str
) -> dict[str, Any]:
    """Reuse the same today-advice used by the strategy pool."""
    # 延迟导入，避免服务层与 Agent 模块在导入期相互依赖。
    from app.services import backtest_symbol

    result = backtest_symbol(db, symbol, strategy=strategy)
    advice = result.get("today_advice")
    if not advice:
        raise ValueError("策略未生成最新交易日操作参考")
    return advice


def _load_mtf_advice(db: Session, symbol: str) -> dict[str, Any]:
    """多周期共振交易（日线 + 60 分钟）需要按需获取分钟行情。"""
    from app.services import analyze_ashare_mtf_symbol

    advice = analyze_ashare_mtf_symbol(db, symbol)
    if not advice.get("checks"):
        raise ValueError("策略未生成条件检查")
    return advice


def _check_status(passed: Any) -> str:
    if passed is None:
        return "未纳入"
    return "通过" if passed else "未通过"


def build_stock_context(db: Session, symbol: str) -> dict[str, Any]:
    """Collect the stock data already stored locally into one analysis context."""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise ValueError("本地没有该股票的日线数据，请先在股票管理中同步行情")
    stock = db.get(Stock, symbol)
    data = add_indicators(bars)
    last = data.iloc[-1]

    warnings: list[str] = []
    latest = {
        "trade_date": str(last["trade_date"]),
        "open": _num(last.get("open")),
        "high": _num(last.get("high")),
        "low": _num(last.get("low")),
        "close": _num(last.get("close")),
        "pct_change": _num(last.get("pct_change")),
        "volume": _num(last.get("volume")),
        "amount": _num(last.get("amount")),
        "ma20": _num(last.get("ma20")),
        "ma55": _num(last.get("ma55")),
        "ma20_slope5": _num(last.get("ma20_slope5")),
        "volume_ratio_5d": _num(last.get("volume_ratio_5d")),
        "volume_ratio_5_20": _num(last.get("volume_ratio_5_20")),
        "return_5d": _num(last.get("return_5d")),
        "return_20d": _num(last.get("return_20d")),
        "atr14": _num(last.get("atr14")),
        "atr_pct": _num(last.get("atr_pct")),
        "drawdown20": _num(last.get("drawdown20")),
        "turnover_rate": _num(last.get("turnover_rate")),
        "turnover_relative": _num(last.get("turnover_relative")),
        "chip_concentration_70": _num(last.get("chip_concentration_70")),
        "main_net_inflow_5d": _num(last.get("main_net_inflow_5d")),
    }

    recent_bars = []
    for item in data.tail(10).to_dict("records"):
        recent_bars.append(
            {
                "trade_date": str(item["trade_date"]),
                "open": _num(item.get("open")),
                "high": _num(item.get("high")),
                "low": _num(item.get("low")),
                "close": _num(item.get("close")),
                "volume": _num(item.get("volume")),
                "pct_change": _num(item.get("pct_change")),
            }
        )

    score = None
    try:
        score = score_latest(data)
    except ValueError as exc:
        warnings.append(f"六因子评分不可用：{exc}")

    long_term = None
    try:
        long_term = analyze_long_term(bars)
    except ValueError as exc:
        warnings.append(f"中长期分析不可用：{exc}")

    candlestick = None
    try:
        candlestick = analyze_candlestick(bars)
    except ValueError as exc:
        warnings.append(f"K线形态分析不可用：{exc}")

    volume_turnover = None
    try:
        volume_turnover = analyze_volume_turnover_ma(
            bars,
            symbol=symbol,
            position_quantity=stock.quantity if stock else 0,
        )
    except ValueError as exc:
        warnings.append(f"量比换手均线分析不可用：{exc}")

    bias = None
    try:
        bias = analyze_bias(bars, symbol=symbol)
    except ValueError as exc:
        warnings.append(f"BIAS乖离率策略不可用：{exc}")

    strategy_advice: dict[str, Any] = {}
    for key, label in (
        ("oversold_rebound", "量价共振超跌反弹"),
        ("boll_kdj_rsi", "布林KDJ RSI共振"),
    ):
        try:
            strategy_advice[key] = _load_strategy_advice(db, symbol, key)
        except Exception as exc:
            warnings.append(f"{label}策略不可用：{exc}")

    # 多周期共振交易依赖按需拉取的 60 分钟行情，获取失败时只记录数据提示。
    try:
        strategy_advice["ashare_mtf"] = _load_mtf_advice(db, symbol)
    except Exception as exc:
        warnings.append(f"多周期共振交易策略不可用：{exc}")

    return {
        "symbol": symbol,
        "name": stock.name if stock else None,
        "group": stock.group if stock else None,
        "quantity": stock.quantity if stock else 0,
        "cost_price": _num(stock.cost_price) if stock else None,
        "as_of_date": latest["trade_date"],
        "bar_count": len(bars),
        "latest": latest,
        "recent_bars": recent_bars,
        "score": score,
        "long_term": long_term,
        "candlestick": candlestick,
        "volume_turnover": volume_turnover,
        "bias": bias,
        "strategy_advice": strategy_advice,
        "warnings": warnings,
    }


def _check_passed(analysis: dict[str, Any], name: str) -> bool:
    for check in analysis.get("checks") or []:
        if check.get("name") == name:
            return bool(check.get("passed"))
    return False


def _format_position(position: dict[str, Any] | None) -> list[str]:
    if not position:
        return ["- 仓位建议：不可用"]
    return [
        f"- 止损价：{_fmt(position.get('stop_price'), 2, ' 元')}",
        f"- ATR14：{_fmt(position.get('atr14'), 2, ' 元')}",
        f"- 建议数量：{_fmt(position.get('suggested_quantity'), 0, ' 股')}",
        f"- 建议仓位：{_fmt(position.get('position_pct'), 1, '%')}"
        f"（市值 {_fmt(position.get('position_value'), 2, ' 元')}）",
    ]


def _format_strategy_advice(
    lines: list[str], title: str, advice: dict[str, Any] | None
) -> None:
    lines += ["", f"## {title}"]
    if not advice:
        lines.append("- 策略信号不可用。")
        return
    lines.append(
        f"- 信号日期：{advice.get('signal_date', '—')}"
        f"（{advice.get('execution', '下一交易日开盘')}执行）"
    )
    lines.append(
        f"- 操作建议：{ACTION_LABELS.get(advice.get('action'), advice.get('action'))}"
        f" · {advice.get('title', '')}"
    )
    lines.append(f"- 说明：{advice.get('detail', '—')}")
    lines.append(
        f"- 当前持仓：{_fmt(advice.get('position_quantity'), 0, ' 股')}；"
        f"参考操作数量：{_fmt(advice.get('suggested_quantity'), 0, ' 股')}"
    )
    checks = advice.get("checks") or []
    if checks:
        lines.append("- 条件检查：")
        for check in checks:
            lines.append(
                f"  - {check.get('name', '')}【{_check_status(check.get('passed'))}】"
                f"{check.get('description', '')}"
            )


def format_context_markdown(context: dict[str, Any]) -> str:
    """Render the context as Markdown with explicit units for the LLM."""
    latest = context["latest"]
    lines = [
        "# 个股数据快照（来自系统本地数据）",
        "",
        "## 数据口径",
        "- 价格与成本：元；成交量：手（1手=100股）；成交额：元；涨跌幅、收益率、回撤、ATR占价比：%。",
        "- 数据来自系统已同步的本地日线，不是实时行情；缺失因子不计分、不归一化，并按覆盖率分组比较。",
        "",
        "## 基本信息",
        f"- 证券代码：{context['symbol']}",
        f"- 证券名称：{context['name'] or '未知'}",
        f"- 分组：{context['group'] or '未分组'}",
        f"- 数据截止日：{context['as_of_date']}（共 {context['bar_count']} 根日线）",
    ]
    if context["quantity"]:
        lines.append(f"- 当前持仓：{_fmt(context['quantity'], 0, ' 股')}")
    if context["cost_price"] is not None:
        lines.append(f"- 持仓成本：{_fmt(context['cost_price'], 2, ' 元')}")

    lines += [
        "",
        "## 最新行情",
        "| 项目 | 数值 |",
        "| --- | --- |",
        f"| 收盘价 | {_fmt(latest['close'], 2, ' 元')} |",
        f"| 当日涨跌幅 | {_fmt(latest['pct_change'], 2, '%')} |",
        f"| 成交量 | {_fmt(latest['volume'], 0, ' 手')} |",
        f"| 成交额 | {_fmt(latest['amount'], 0, ' 元')} |",
        f"| MA20 / MA55 | {_fmt(latest['ma20'], 2, ' 元')} / {_fmt(latest['ma55'], 2, ' 元')} |",
        f"| MA20近5日斜率 | {_fmt(latest['ma20_slope5'], 2, '%')} |",
        f"| 近5日 / 近20日收益 | {_fmt(latest['return_5d'], 2, '%')} / {_fmt(latest['return_20d'], 2, '%')} |",
        f"| 日线量比近似值（当日成交量/此前5日均量） | {_fmt(latest['volume_ratio_5d'], 2, ' 倍')} |",
        f"| 5日/20日均量比 | {_fmt(latest['volume_ratio_5_20'], 2, ' 倍')} |",
        f"| ATR14 / ATR占价比 | {_fmt(latest['atr14'], 2, ' 元')} / {_fmt(latest['atr_pct'], 2, '%')} |",
        f"| 20日最大回撤 | {_fmt(latest['drawdown20'], 2, '%')} |",
        f"| 换手率 / 相对20日均值 | {_fmt(latest['turnover_rate'], 2, '%')} / {_fmt(latest['turnover_relative'], 2, ' 倍')} |",
        f"| 70%筹码集中度 / 近5日主力净流入 | {_fmt(latest['chip_concentration_70'], 4)} / {_fmt(latest['main_net_inflow_5d'], 2, ' 元')} |",
    ]

    lines += [
        "",
        "## 量比与换手率口诀分析",
        "- 本地只有日线数据；此处量比为当日成交量除以此前5个交易日平均成交量的日线近似值，不是盘中同一时点的分钟量比。",
        "- 量比高于1表示相对前5日均量放大，低于1表示缩量；量增配合上涨可视为参与度增强，量增下跌需留意抛压，缩量本身不等于吸筹。",
        "- 换手率表示成交量相对流通股本的比例；结合相对20日均值观察。相对换手抬升且价格走强，说明交易参与增加；放大而价格走弱，需警惕分歧或抛压。",
        "- 组合判断口诀：先看价格方向，再看量能和换手是否同向确认；两项指标不能证明资金净流入，也不能脱离趋势、位置和策略条件独立给出买卖结论。",
    ]

    lines += ["", "## 量比 + 换手率 + 均线（九阶段口诀）"]
    volume_turnover = context.get("volume_turnover")
    if volume_turnover:
        signal = volume_turnover["signal"]
        metrics = volume_turnover["metrics"]
        alignment = "多头排列" if _check_passed(volume_turnover, "均线多头排列") else (
            "空头排列" if _check_passed(volume_turnover, "均线空头排列") else "均线未成多头/空头排列"
        )
        breakout = "是" if _check_passed(volume_turnover, "突破前20日高点") else "否"
        position_pct = metrics.get("position_from_low")
        premium_pct = metrics.get("premium_ma20")
        lines += [
            f"- 阶段判定：{volume_turnover['stage_name']}（{volume_turnover['stage_mnemonic']}）",
            f"- 操作建议：{ACTION_LABELS.get(signal['action'], signal['action'])} · {signal['title']}",
            f"- 量比（当日成交量/此前5日均量）：{_fmt(metrics.get('volume_ratio'), 2, ' 倍')}；"
            f"换手率 {_fmt(metrics.get('turnover_rate'), 2, '%')}"
            f"（相对20日均换手 {_fmt(metrics.get('turnover_relative'), 2, ' 倍')}）",
            f"- 均线：MA5 {_fmt(metrics.get('ma5'), 2, ' 元')} / MA10 {_fmt(metrics.get('ma10'), 2, ' 元')}"
            f" / MA20 {_fmt(metrics.get('ma20'), 2, ' 元')} / MA55 {_fmt(metrics.get('ma55'), 2, ' 元')}；"
            f"{alignment}",
            f"- 位置：距60日低点 {_fmt(None if position_pct is None else position_pct * 100, 1, '%')}；"
            f"相对MA20乖离 {_fmt(None if premium_pct is None else premium_pct * 100, 1, '%')}；"
            f"突破前20日高点：{breakout}",
        ]
        if volume_turnover.get("suggested_quantity"):
            lines.append(
                f"- 参考买入数量（20%仓位）：{_fmt(volume_turnover['suggested_quantity'], 0, ' 股')}"
            )
        lines.append(f"- 说明：{signal['detail']}")
        lines.append(
            "- 口诀提示：上涨看量增、回调看量缩；突破看换手、趋势看均线；"
            "低位放量看启动、高位放量防风险。"
        )
    else:
        lines.append("- 量比换手均线分析不可用（需要至少 60 根日线）。")

    score = context.get("score")
    lines += ["", "## 六因子评分（0-100分）"]
    if score:
        factors = "；".join(
            f"{FACTOR_LABELS.get(name, name)} {_fmt(value, 1, ' 分')}"
            for name, value in score["factor_scores"].items()
        )
        lines += [
            f"- 总分：{_fmt(score['total_score'], 1, ' 分')}"
            f"（信号：{SCORE_SIGNAL_LABELS.get(score['signal'], score['signal'])}；"
            f"可用因子权重 {_fmt(score['available_factors_weight_pct'], 1, '%')}）",
            f"- 分项：{factors}",
        ]
        for explanation in score.get("explanation", []):
            lines.append(f"- 规则说明：{explanation}")
    else:
        lines.append("- 六因子评分不可用。")

    lines += ["", "## 中长期趋势（月线 / 周线 / 日线）"]
    long_term = context.get("long_term")
    if long_term:
        for key in ("monthly", "weekly", "daily"):
            trend = long_term["trends"].get(key, {})
            lines.append(
                f"- {trend.get('timeframe', key)}："
                f"{TREND_LABELS.get(trend.get('trend'), trend.get('trend'))}；"
                f"收盘 {_fmt(trend.get('close'), 2, ' 元')}；"
                f"快线 {_fmt(trend.get('ma_fast'), 2, ' 元')}；慢线 {_fmt(trend.get('ma_slow'), 2, ' 元')}"
            )
        lines.append(
            f"- 综合评分：{_fmt(long_term['total_score'], 1, ' 分')}；"
            f"信号：{long_term['signal']['title']}（{long_term['signal']['detail']}）"
        )
        if long_term["patterns"]:
            pattern_text = "；".join(
                f"{item['name']}（{DIRECTION_LABELS.get(item['direction'], item['direction'])}，"
                f"确认日 {item['confirmed_at']}）"
                for item in long_term["patterns"][:8]
            )
            lines.append(f"- 已确认形态：{pattern_text}")
        else:
            lines.append("- 已确认形态：无")
        lines += _format_position(long_term.get("position"))
    else:
        lines.append("- 中长期分析不可用（需要至少 260 根日线）。")

    lines += ["", "## K线形态与口诀"]
    candlestick = context.get("candlestick")
    if candlestick:
        lines.append(
            f"- 综合评分：{_fmt(candlestick['total_score'], 1, ' 分')}；"
            f"信号：{candlestick['signal']['title']}（{candlestick['signal']['detail']}）"
        )
        patterns = sorted(
            candlestick.get("patterns", []),
            key=lambda item: item.get("strength", 0),
            reverse=True,
        )
        if patterns:
            for item in patterns[:6]:
                lines.append(
                    f"- {item['name']}：{DIRECTION_LABELS.get(item['direction'], item['direction'])}，"
                    f"强度 {_fmt(item.get('strength'), 0)}，确认日 {item['confirmed_at']}，"
                    f"口径：{item.get('detail', '—')}"
                )
        else:
            lines.append("- 当前无有效K线形态。")
    else:
        lines.append("- K线形态分析不可用（需要至少 120 根日线）。")

    lines += ["", "## BIAS乖离率策略"]
    bias = context.get("bias")
    if bias:
        indicators = bias["indicators"]
        score = bias["score"]
        lines += [
            f"- 数据截止：{bias['as_of_date']}；BIAS6 {_fmt(indicators.get('bias6'), 2, '%')}；"
            f"BIAS12 {_fmt(indicators.get('bias12'), 2, '%')}；"
            f"BIAS24 {_fmt(indicators.get('bias24'), 2, '%')}",
            f"- 条件触发后的规则动作分类：{bias['summary'].get('action_label', '观察')}；"
            "买入观察须核验风险收益比，卖出观察须结合实际持仓和交易计划。",
            f"- 收盘 / MA5 / MA20：{_fmt(indicators.get('close'), 2, ' 元')} / "
            f"{_fmt(indicators.get('ma5'), 2, ' 元')} / {_fmt(indicators.get('ma20'), 2, ' 元')}；"
            f"MA20五日斜率 {_fmt(indicators.get('ma20_slope_pct'), 2, '%')}",
            f"- 综合评分：{_fmt(score.get('total_score'), 1, ' 分')}（{score.get('grade', '未分档')}；"
            f"可用权重 {_fmt(score.get('available_weight_pct'), 0, '%')}）；"
            "该评分不能替代硬性风控与风险收益比核验。",
        ]
        for key, label in BIAS_SIGNAL_NAMES.items():
            signal = bias["signals"].get(key) or {}
            status = {
                "confirmed": "已确认",
                "watch": "观察中",
                "inactive": "未触发",
            }.get(signal.get("status"), "不可用")
            lines.append(
                f"- {key}（{label}）【{status}】"
                f"动作分类：{signal.get('action_label', '观察')}；"
                f"{signal.get('reason', '—')}"
            )
            for check in signal.get("checks") or []:
                lines.append(
                    f"  - {check.get('name', '')}【{_check_status(check.get('passed'))}】"
                    f"{check.get('detail', '')}"
                )
            evidence = signal.get("evidence") or {}
            first_low = evidence.get("first_low")
            second_low = evidence.get("second_low")
            if first_low and second_low:
                lines.append(
                    f"  - 已确认波段低点：{first_low['trade_date']} "
                    f"{_fmt(first_low.get('price'), 3, ' 元')} / "
                    f"BIAS {_fmt(first_low.get('bias'), 2, '%')}；"
                    f"{second_low['trade_date']} {_fmt(second_low.get('price'), 3, ' 元')} / "
                    f"BIAS {_fmt(second_low.get('bias'), 2, '%')}；"
                    f"确认日 {second_low.get('confirmed_at', '—')}"
                )
        for risk in score.get("hard_risk_filters") or []:
            lines.append(
                f"- 硬性风控：{risk.get('name', '')}【{_check_status(risk.get('passed'))}】"
                f"{risk.get('detail', '')}"
            )
        for exit_signal in bias.get("exit_signals") or []:
            lines.append(
                f"- 出场条件 {exit_signal.get('name', '')}"
                f"【{'已触发' if exit_signal.get('triggered') else '未触发'}】"
                f"动作分类：{exit_signal.get('action_label', '观察')}；"
                f"{exit_signal.get('detail', '')}"
            )
        lines.append(
            "- BIAS是价格偏离度指标；三类信号分别解读，不得混为单一买入结论。"
            "风险收益比未核验时不得声称信号已满足最终买入条件；若无持仓，卖出分类仅作风险观察。"
        )
    else:
        lines.append("- BIAS乖离率分析不可用；请结合数据提示说明原因。")

    strategy_advice = context.get("strategy_advice") or {}
    _format_strategy_advice(
        lines,
        "量价共振超跌反弹策略（既存日线信号）",
        strategy_advice.get("oversold_rebound"),
    )
    _format_strategy_advice(
        lines,
        "布林KDJ RSI共振策略（既存日线信号）",
        strategy_advice.get("boll_kdj_rsi"),
    )
    _format_strategy_advice(
        lines,
        "多周期共振交易策略（日线 + 60分钟）",
        strategy_advice.get("ashare_mtf"),
    )
    mtf_advice = strategy_advice.get("ashare_mtf")
    if mtf_advice:
        timeframes = mtf_advice.get("timeframes") or {}
        lines.append(
            f"- 样本范围：日线 {_fmt(timeframes.get('daily_bars'), 0, ' 根')}；"
            f"60分钟 {_fmt(timeframes.get('hourly_bars'), 0, ' 根')}"
        )
        if mtf_advice.get("data_warning"):
            lines.append(f"- 数据边界：{mtf_advice['data_warning']}")

    lines += [
        "",
        "## 最近10个交易日（价格单位：元；成交量单位：手；涨跌幅单位：%）",
        "| 日期 | 开盘 | 最高 | 最低 | 收盘 | 成交量 | 涨跌幅 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in context["recent_bars"]:
        lines.append(
            f"| {item['trade_date']} | {_fmt(item['open'])} | {_fmt(item['high'])} | "
            f"{_fmt(item['low'])} | {_fmt(item['close'])} | {_fmt(item['volume'], 0)} | "
            f"{_fmt(item['pct_change'])} |"
        )

    if context["warnings"]:
        lines += ["", "## 数据提示"]
        lines += [f"- {warning}" for warning in context["warnings"]]

    return "\n".join(lines)


def _format_required_checks(context: dict[str, Any]) -> str:
    """Anchor the LLM output to the exact strategy checks and their status."""
    sections = []
    for key, label in (
        ("oversold_rebound", "量价共振超跌反弹"),
        ("boll_kdj_rsi", "布林KDJ RSI共振"),
        ("ashare_mtf", "多周期共振交易"),
    ):
        advice = (context.get("strategy_advice") or {}).get(key) or {}
        checks = advice.get("checks") or []
        if not checks:
            continue
        lines = [
            f"【{label}策略条件检查】必须逐条输出以下 {len(checks)} 项，不得省略或合并："
        ]
        for check in checks:
            passed = check.get("passed")
            status = "未纳入" if passed is None else ("通过" if passed else "未通过")
            lines.append(f"- {check.get('name', '')}：【{status}】")
        sections.append("\n".join(lines))
    bias = context.get("bias")
    if bias:
        lines = [
            "【BIAS乖离率策略条件检查】必须逐类保留信号状态，并逐条列出各项检查："
        ]
        for key, label in BIAS_SIGNAL_NAMES.items():
            signal = bias["signals"].get(key) or {}
            status = {
                "confirmed": "已确认",
                "watch": "观察中",
                "inactive": "未触发",
            }.get(signal.get("status"), "不可用")
            lines.append(
                f"- {key}（{label}）【{status}】"
                f"动作分类：{signal.get('action_label', '观察')}"
            )
            for check in signal.get("checks") or []:
                lines.append(
                    f"  - {check.get('name', '')}：【{_check_status(check.get('passed'))}】"
                )
        for exit_signal in bias.get("exit_signals") or []:
            lines.append(
                f"- 出场条件 {exit_signal.get('name', '')}"
                f"【{'已触发' if exit_signal.get('triggered') else '未触发'}】"
                f"动作分类：{exit_signal.get('action_label', '观察')}"
            )
        sections.append("\n".join(lines))
    if not sections:
        return ""
    return (
        "\n\n输出要求：以下条件检查是“关键依据”的补充明细，不能替代对六因子评分、"
        "中长期趋势、K线形态等综合依据的总结。请先在“关键依据”开头保留综合总结，"
        "再完整包含以下子段落，逐条保留条件名与状态，并补充快照中的数值依据：\n"
        + "\n\n".join(sections)
    )


def analyze_stock_with_llm(
    db: Session,
    symbol: str,
    *,
    question: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Build the data context, ask the LLM, and return the answer with metadata."""
    context = build_stock_context(db, symbol)
    context_markdown = format_context_markdown(context)
    user_message = (
        f"以下是系统内的股票数据：\n\n{context_markdown}\n\n"
        f"用户问题：{question.strip() if question and question.strip() else '请综合评估这只股票的当前状态，并给出观察要点与风险提示。'}"
        f"{_format_required_checks(context)}"
    )
    result = chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        provider=provider,
    )
    return {
        **result,
        "symbol": symbol,
        "name": context["name"],
        "as_of_date": context["as_of_date"],
        "warnings": context["warnings"],
        "context_markdown": context_markdown,
    }
