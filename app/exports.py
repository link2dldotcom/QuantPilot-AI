import re
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from app.schemas import BacktestOut, IndustryRotationReviewOut


def create_backtest_filename(result: BacktestOut) -> str:
    stock_name = re.sub(
        r'[\\/:*?"<>|\x00-\x1f]',
        "_",
        result.stock_name or "",
    ).strip(" .")
    if not stock_name:
        stock_name = "未知股票"
    return (
        f"backtest-{result.symbol}-{stock_name}-"
        f"{result.start_date}-{result.end_date}.xlsx"
    )


def create_backtest_workbook(result: BacktestOut) -> BytesIO:
    workbook = Workbook()
    summary = workbook.active
    summary.title = "回测汇总"
    summary.append(["指标", "数值"])
    summary_rows = [
        ("股票代码", result.symbol),
        ("股票名称", _safe_excel_text(result.stock_name or "未知股票")),
        ("买入条件", result.entry_rule),
        ("卖出条件", result.exit_rule),
        ("成交方式", "信号次日开盘"),
        ("初始资金", result.initial_capital),
        ("期末权益", result.ending_equity),
        ("总收益金额", result.ending_equity - result.initial_capital),
        ("总收益率 (%)", result.total_return_pct),
        ("年化收益率 (%)", result.annualized_return_pct),
        ("最大回撤 (%)", result.max_drawdown_pct),
        ("胜率 (%)", result.win_rate_pct),
        ("盈亏比", result.profit_loss_ratio),
        ("夏普比率", result.sharpe_ratio),
        ("交易笔数", result.trade_count),
        ("盈利笔数", result.winning_trades),
        ("亏损笔数", result.losing_trades),
        ("单边成本 (%)", result.cost_per_side_pct),
        ("佣金率 (%)", result.commission_rate_pct),
        ("印花税率 (%)", result.stamp_tax_rate_pct),
        ("滑点率 (%)", result.slippage_rate_pct),
        ("回测开始日期", result.start_date),
        ("回测结束日期", result.end_date),
    ]
    for row in summary_rows:
        summary.append(row)
    summary.freeze_panes = "A2"
    summary.column_dimensions["A"].width = 24
    summary.column_dimensions["B"].width = 32

    trades = workbook.create_sheet("逐笔交易")
    trades.append(
        ["开仓日", "平仓日", "买入价", "卖出价", "收益金额", "收益率 (%)", "离场原因"]
    )
    exit_reason_labels = {
        "end_of_period": "期末清算",
        "stop_loss": "破位止损",
        "upper_band": "触及上轨",
        "j_overbought": "KDJ超买",
        "mid_rejection": "中轨未站稳",
        "mid_target_small_position": "中轨止盈",
        "mid_target_partial": "中轨减仓",
        "score_below_exit_threshold": "评分离场",
    }
    for trade in result.trades:
        reason = exit_reason_labels.get(trade.exit_reason, trade.exit_reason)
        trades.append(
            [
                trade.entry_date,
                trade.exit_date,
                trade.entry_price,
                trade.exit_price,
                trade.pnl,
                trade.return_pct,
                reason,
            ]
        )
    trades.freeze_panes = "A2"
    trades.auto_filter.ref = trades.dimensions
    for column, width in zip("ABCDEFG", (14, 14, 14, 14, 16, 15, 16)):
        trades.column_dimensions[column].width = width

    header_fill = PatternFill(fill_type="solid", fgColor="24364B")
    header_font = Font(color="FFFFFF", bold=True)
    for sheet in (summary, trades):
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font

    for row in range(2, summary.max_row + 1):
        label = summary.cell(row, 1).value
        value_cell = summary.cell(row, 2)
        if label in {"初始资金", "期末权益", "总收益金额"}:
            value_cell.number_format = '"¥"#,##0.00;[Red]-"¥"#,##0.00'
        elif label in {
            "总收益率 (%)",
            "年化收益率 (%)",
            "最大回撤 (%)",
            "胜率 (%)",
            "单边成本 (%)",
            "佣金率 (%)",
            "印花税率 (%)",
            "滑点率 (%)",
        }:
            value_cell.number_format = '0.00"%"'
    for row in range(2, trades.max_row + 1):
        trades.cell(row, 3).number_format = "0.0000"
        trades.cell(row, 4).number_format = "0.0000"
        trades.cell(row, 5).number_format = '"¥"#,##0.00;[Red]-"¥"#,##0.00'
        trades.cell(row, 6).number_format = '0.00"%"'

    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return output


def create_industry_rotation_filename(result: IndustryRotationReviewOut) -> str:
    return f"industry-rotation-{result.as_of_date.isoformat()}.xlsx"


def create_industry_rotation_workbook(
    result: IndustryRotationReviewOut,
) -> BytesIO:
    workbook = Workbook()
    summary = workbook.active
    summary.title = "复盘汇总"
    summary.append(["项目", "内容"])
    summary.append(["查询日期", result.as_of_date.isoformat()])
    summary.append(["数据来源", _safe_excel_text(result.data_source)])
    summary.append(["资金单位", _safe_excel_text(result.flow_unit)])
    summary.append(["行业数量", result.industry_count])
    summary.append(["周期", "数据状态", "行业数量", "错误信息"])
    for option in result.period_options:
        status = result.period_status[option.key]
        summary.append(
            [
                _safe_excel_text(option.label),
                "可用" if status.available else "不可用",
                status.industry_count,
                _safe_excel_text(status.error or ""),
            ]
        )
    summary.freeze_panes = "A2"
    summary.column_dimensions["A"].width = 20
    summary.column_dimensions["B"].width = 28
    summary.column_dimensions["C"].width = 16
    summary.column_dimensions["D"].width = 60

    industries = workbook.create_sheet("行业轮动")
    headers = ["行业", "行业指数", "成分股数", "领涨股", "领涨股涨幅 (%)"]
    for option in result.period_options:
        headers.extend(
            [
                f"{option.label}排名",
                f"{option.label}涨跌幅 (%)",
                f"{option.label}流入（亿元）",
                f"{option.label}流出（亿元）",
                f"{option.label}净流入（亿元）",
            ]
        )
    headers.extend([
        "轮动状态（3/20日）",
        "资金状态（3/20日）",
        "持续性评分",
        "持续性状态",
        "持续性说明",
    ])
    industries.append(headers)

    for industry in result.industries:
        row: list[str | int | float | None] = [
            _safe_excel_text(industry.industry),
            industry.industry_index,
            industry.company_count,
            _safe_excel_text(industry.leading_stock or ""),
            industry.leading_stock_pct_change,
        ]
        for option in result.period_options:
            metrics = industry.periods.get(option.key)
            row.extend(
                [
                    metrics.rank if metrics else None,
                    metrics.pct_change if metrics else None,
                    metrics.inflow_yi if metrics else None,
                    metrics.outflow_yi if metrics else None,
                    metrics.net_inflow_yi if metrics else None,
                ]
            )
        row.extend(
            [
                _safe_excel_text(industry.rotation_signal),
                _safe_excel_text(industry.flow_signal),
                industry.persistence_score,
                _safe_excel_text(industry.persistence_label),
                _safe_excel_text(industry.persistence_detail),
            ]
        )
        industries.append(row)

    industries.freeze_panes = "A2"
    industries.auto_filter.ref = industries.dimensions
    for column in range(1, len(headers) + 1):
        industries.column_dimensions[
            industries.cell(row=1, column=column).column_letter
        ].width = 18
    industries.column_dimensions["A"].width = 22
    industries.column_dimensions["D"].width = 18
    rotation_signal_col = industries.cell(row=1, column=len(headers) - 1).column_letter
    flow_signal_col = industries.cell(row=1, column=len(headers)).column_letter
    industries.column_dimensions[rotation_signal_col].width = 24
    industries.column_dimensions[flow_signal_col].width = 24

    header_fill = PatternFill(fill_type="solid", fgColor="24364B")
    header_font = Font(color="FFFFFF", bold=True)
    for sheet, header_rows in ((summary, (1, 6)), (industries, (1,))):
        for header_row in header_rows:
            for cell in sheet[header_row]:
                cell.fill = header_fill
                cell.font = header_font

    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return output


def _safe_excel_text(value: str) -> str:
    return f"'{value}" if value.startswith(("=", "+", "-", "@")) else value
