import re
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from app.schemas import BacktestOut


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


def _safe_excel_text(value: str) -> str:
    return f"'{value}" if value.startswith(("=", "+", "-", "@")) else value
