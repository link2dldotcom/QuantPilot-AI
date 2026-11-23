import argparse
from app.db import init_db, SessionLocal
from app.backtest import ENTRY_SCORE, EXIT_SCORE
from app.data_provider import latest_completed_daily_end_date
from app.market_filter import BENCHMARK_INDEX_CODE
from app.repository import upsert_stock, get_stocks
from app.services import (
    backtest_symbol,
    scan_universe,
    sync_market_index,
    sync_symbol,
)


def main():
    parser = argparse.ArgumentParser(description="QuantPilot AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="Add/update a stock")
    add.add_argument("symbol")
    add.add_argument("--name")
    add.add_argument("--group", choices=["watchlist", "holding"], default="watchlist")
    add.add_argument("--quantity", type=int, default=0)
    add.add_argument("--cost", type=float)

    sub.add_parser("list", help="List enabled stocks")

    fetch = sub.add_parser("fetch", help="Fetch daily bars")
    fetch.add_argument("--symbol")

    scan = sub.add_parser("scan", help="Run factor scoring")
    scan.add_argument("--symbol")

    backtest = sub.add_parser("backtest", help="Backtest a configured strategy")
    backtest.add_argument("--symbol", required=True)
    backtest.add_argument(
        "--strategy",
        choices=["score_threshold", "oversold_rebound", "boll_kdj_rsi"],
        default="score_threshold",
    )
    backtest.add_argument("--initial-capital", type=float, default=100_000)
    backtest.add_argument("--cost-rate", type=float, default=0.001)
    backtest.add_argument("--entry-score-threshold", type=int, default=ENTRY_SCORE)
    backtest.add_argument("--exit-score-threshold", type=int, default=EXIT_SCORE)

    args = parser.parse_args()
    init_db()

    with SessionLocal() as db:
        if args.command == "add":
            stock = upsert_stock(db, args.symbol, args.name, args.group, args.quantity, args.cost)
            print(f"Saved: {stock.symbol} {stock.name or ''} [{stock.group}]")
        elif args.command == "list":
            for stock in get_stocks(db):
                print(f"{stock.symbol}\t{stock.name or ''}\t{stock.group}\tqty={stock.quantity}\tcost={stock.cost_price}")
        elif args.command == "fetch":
            stocks = get_stocks(db, args.symbol)
            if not stocks:
                print("No enabled stocks found. Add a stock first.")
            end_date = latest_completed_daily_end_date()
            for stock in stocks:
                try:
                    print(sync_symbol(db, stock.symbol, end_date=end_date))
                except Exception as exc:
                    print({"symbol": stock.symbol, "status": "error", "message": str(exc)})
            if stocks:
                try:
                    print(sync_market_index(db, end_date=end_date))
                except Exception as exc:
                    print({
                        "index_code": BENCHMARK_INDEX_CODE,
                        "status": "error",
                        "message": str(exc),
                    })
        elif args.command == "scan":
            for result in scan_universe(db, args.symbol):
                print(result)
        elif args.command == "backtest":
            print(
                backtest_symbol(
                    db,
                    args.symbol,
                    initial_capital=args.initial_capital,
                    cost_rate=args.cost_rate,
                    entry_score_threshold=args.entry_score_threshold,
                    exit_score_threshold=args.exit_score_threshold,
                    strategy=args.strategy,
                )
            )


if __name__ == "__main__":
    main()
