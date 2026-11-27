export type PortfolioTrend = 'up' | 'down' | 'sideways'

export type PortfolioStrategyAdvice = {
  strategy: string
  label: string
  action: string
  action_label: string
  title: string | null
  signal_date: string | null
}

export type PortfolioHolding = {
  symbol: string
  name: string | null
  group: string
  quantity: number
  cost_price: number | null
  data_available: boolean
  as_of_date: string | null
  close: number | null
  market_value: number | null
  pnl: number | null
  pnl_pct: number | null
  total_score: number | null
  score_signal: string | null
  daily_trend: PortfolioTrend | null
  weekly_trend: PortfolioTrend | null
  stop_price: number | null
  strategy_advice: PortfolioStrategyAdvice[]
  risk_flags: string[]
  warnings: string[]
  message: string | null
}

export type PortfolioDiagnosisResult = {
  as_of_date: string | null
  holding_count: number
  available_count: number
  unavailable_symbols: string[]
  total_market_value: number | null
  total_cost_value: number | null
  total_pnl: number | null
  total_pnl_pct: number | null
  holdings: PortfolioHolding[]
  ai_summary: string | null
  ai_provider: string | null
  ai_model: string | null
  ai_error: string | null
  data_scope: string
}
