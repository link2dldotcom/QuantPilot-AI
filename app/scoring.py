import pandas as pd


WEIGHTS = {
    "trend": 25.0,
    "volume_price": 20.0,
    "turnover": 10.0,
    "momentum": 15.0,
    "risk": 10.0,
    "chip_concentration": 10.0,
    "main_fund_flow": 10.0,
}

COVERAGE_GROUPS = (
    (100.0, "full"),
    (80.0, "high"),
    (60.0, "medium"),
    (0.0, "low"),
)


def coverage_group(available_weight: float) -> str:
    for minimum, name in COVERAGE_GROUPS:
        if available_weight >= minimum:
            return name
    return "low"


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def identify_patterns(row: pd.Series) -> list[str]:
    """Identify heuristic daily-bar patterns; these do not reveal investor intent."""
    required = (
        "close",
        "ma20",
        "volume_ratio_5_20",
        "return_5d",
        "return_20d",
        "high_20d_prev",
        "price_range_20d_pct",
    )
    if any(pd.isna(row.get(key)) for key in required):
        return []

    close = float(row["close"])
    ma20 = float(row["ma20"])
    volume_ratio = float(row["volume_ratio_5_20"])
    return_5d = float(row["return_5d"])
    return_20d = float(row["return_20d"])
    previous_high = float(row["high_20d_prev"])
    range_20d = float(row["price_range_20d_pct"])

    patterns = []
    if (
        range_20d <= 15
        and volume_ratio >= 1.2
        and -1 <= return_5d <= 3
        and close <= previous_high
    ):
        patterns.append("疑似吸筹")
    if volume_ratio >= 1.5 and return_5d <= -2:
        patterns.append("放量出货")
    if (
        return_20d >= 3
        and return_5d <= -1
        and volume_ratio < 0.8
        and close >= ma20
    ):
        patterns.append("缩量回调")
    if close > previous_high and volume_ratio >= 1.2:
        patterns.append("突破确认")
    return patterns


def score_latest(df: pd.DataFrame) -> dict:
    """Transparent V1 rule-based scoring. Requires a sufficiently long history."""
    if df.empty:
        raise ValueError("No market data")
    row = df.iloc[-1]
    required = ["ma20", "ma55", "volume_ratio_5_20", "return_5d", "return_20d", "atr_pct", "drawdown20"]
    missing = [key for key in required if pd.isna(row.get(key))]
    if missing:
        raise ValueError(f"Insufficient history/data for factors: {missing}")

    explanations: list[str] = []

    # Trend: MA structure + MA20 slope
    trend = 0.0
    if row["close"] > row["ma20"]:
        trend += 12
        explanations.append("收盘价位于MA20上方")
    else:
        explanations.append("收盘价位于MA20下方")
    if row["ma20"] > row["ma55"]:
        trend += 12
        explanations.append("MA20高于MA55")
    else:
        explanations.append("MA20未高于MA55")
    slope = float(row.get("ma20_slope5", 0) or 0)
    # MA slope is a momentum component; do not add it again to trend score.

    # Volume-price: volume expansion is only positive when price action confirms it
    vr = float(row["volume_ratio_5_20"])
    ret5 = float(row["return_5d"])
    if vr >= 1.5 and ret5 > 0:
        vp = 25
        explanations.append("近5日均量明显高于20日均量且价格上涨")
    elif vr >= 1.2 and ret5 > 0:
        vp = 20
        explanations.append("温和放量并伴随正收益")
    elif vr < 0.8 and ret5 >= -2:
        vp = 17
        explanations.append("成交量收缩，近期价格相对稳定")
    elif vr >= 1.5 and ret5 < 0:
        vp = 3
        explanations.append("放量伴随下跌，存在抛压风险")
    else:
        vp = 10
        explanations.append("量价关系暂不明确")

    # Turnover: score relative activity, not raw turnover alone
    tr = row.get("turnover_relative")
    turnover = None
    if pd.notna(tr):
        tr = float(tr)
        if 1.0 <= tr <= 1.8 and ret5 >= 0:
            turnover = 15
            explanations.append("换手活跃度提升且价格表现为正")
        elif tr > 2.0 and ret5 < 0:
            turnover = 2
            explanations.append("换手显著放大且价格下跌，警惕筹码松动")
        elif 0.7 <= tr <= 1.3:
            turnover = 10
        else:
            turnover = 6
    else:
        explanations.append("缺少换手率数据，本次不计入换手因子")

    # Momentum
    r20 = float(row["return_20d"])
    momentum = _clip(10 + ret5 * 1.0 + r20 * 0.35, 0, 20)

    # Risk: penalize high ATR and deep drawdown
    atr_pct = float(row["atr_pct"])
    dd = abs(min(float(row["drawdown20"]), 0))
    risk = _clip(10 - max(0, atr_pct - 3) * 1.5 - max(0, dd - 8) * 0.35, 0, 10)

    factor_scores = {
        "trend": trend * WEIGHTS["trend"] / 30,
        "volume_price": vp * WEIGHTS["volume_price"] / 25,
        "momentum": momentum * WEIGHTS["momentum"] / 20,
        "risk": risk,
    }
    if turnover is not None:
        factor_scores["turnover"] = turnover * WEIGHTS["turnover"] / 15

    chip_change = row.get("chip_concentration_change_5d")
    if chip_change is not None and pd.notna(chip_change):
        chip_change = float(chip_change)
        factor_scores["chip_concentration"] = _clip(
            5 - chip_change * 500, 0, WEIGHTS["chip_concentration"]
        )
        explanations.append(
            f"近5日70%筹码集中度变化{chip_change * 100:+.2f}个百分点"
        )
    else:
        chip_change = None
        explanations.append("缺少近5日70%筹码集中度变化，本次不计入该因子")

    flow_ratio = row.get("main_net_inflow_ratio_5d")
    if flow_ratio is not None and pd.notna(flow_ratio):
        flow_ratio = float(flow_ratio)
        factor_scores["main_fund_flow"] = _clip(
            5 + flow_ratio * 250, 0, WEIGHTS["main_fund_flow"]
        )
        explanations.append(
            f"近5日主力净流入占成交额{flow_ratio * 100:+.2f}%"
        )
    else:
        flow_ratio = None
        explanations.append("缺少近5日主力资金数据，本次不计入该因子")

    available_weight = sum(WEIGHTS[name] for name in factor_scores)
    raw_factor_scores = {
        name: round(value, 2)
        for name, value in factor_scores.items()
    }
    total = round(sum(raw_factor_scores.values()), 2)
    patterns = identify_patterns(row)
    if patterns:
        explanations.append(
            "形态提示（技术面规则推断，不代表资金身份）：" + "、".join(patterns)
        )

    if total >= 80:
        signal = "strong_watch"
    elif total >= 65:
        signal = "watch"
    elif total >= 50:
        signal = "wait"
    else:
        signal = "avoid"

    factor_details = {
        "trend": (
            f"收盘价{float(row['close']):.3f}与MA20 {float(row['ma20']):.3f}比较；"
            f"MA20 {float(row['ma20']):.3f}与MA55 {float(row['ma55']):.3f}比较；"
            f"MA20近5日斜率{slope:+.2f}%"
        ),
        "volume_price": (
            f"5日/20日均量比{vr:.2f}；近5日涨跌{ret5:+.2f}%"
        ),
        "turnover": (
            "换手率数据缺失，本次未计入该因子"
            if pd.isna(tr)
            else f"当日换手率相对20日均值{float(tr):.2f}倍"
        ),
        "momentum": f"近5日涨跌{ret5:+.2f}%；近20日涨跌{r20:+.2f}%",
        "risk": f"ATR占收盘价{atr_pct:.2f}%；20日回撤{float(row['drawdown20']):+.2f}%",
        "chip_concentration": (
            "近5日筹码集中度数据缺失，本次未计入该因子"
            if chip_change is None
            else f"近5日70%筹码集中度变化{chip_change * 100:+.2f}个百分点"
        ),
        "main_fund_flow": (
            "近5日主力资金数据缺失，本次未计入该因子"
            if flow_ratio is None
            else f"近5日主力净流入占成交额{flow_ratio * 100:+.2f}%"
        ),
    }

    return {
        "total_score": total,
        "factor_scores": raw_factor_scores,
        "factor_details": factor_details,
        "available_factors_weight_pct": round(available_weight, 2),
        "coverage_group": coverage_group(available_weight),
        "signal": signal,
        "patterns": patterns,
        "explanation": explanations,
        "metrics": {
            "close": round(float(row["close"]), 3),
            "ma20": round(float(row["ma20"]), 3),
            "ma55": round(float(row["ma55"]), 3),
            "volume_ratio_5_20": round(vr, 3),
            "turnover_relative": None if pd.isna(tr) else round(float(tr), 3),
            "return_5d": round(ret5, 3),
            "return_20d": round(r20, 3),
            "atr_pct": round(atr_pct, 3),
            "drawdown20": round(float(row["drawdown20"]), 3),
            "chip_concentration_70_change_5d_pct_points": (
                None if chip_change is None else round(chip_change * 100, 4)
            ),
            "main_net_inflow_5d": (
                None
                if pd.isna(row.get("main_net_inflow_5d"))
                else round(float(row["main_net_inflow_5d"]), 2)
            ),
            "main_net_inflow_ratio_5d_pct": (
                None if flow_ratio is None else round(flow_ratio * 100, 4)
            ),
        },
    }
