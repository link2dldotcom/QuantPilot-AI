export type BiasPeriod = 6 | 12 | 24
export type BiasSignalKey = 'BIAS_OVERSOLD' | 'BIAS_PULLBACK' | 'BIAS_DIVERGENCE'

export type BiasSignalCheck = {
  name: string
  passed: boolean
  detail: string
}

export type BiasSignal = {
  status: 'confirmed' | 'watch' | 'inactive'
  action: 'buy' | 'watch'
  action_label: string
  title: string
  reason: string
  checks: BiasSignalCheck[]
  evidence: Record<string, unknown>
}

export type BiasFactor = {
  name: string
  points: number
  max_points: number
  available: boolean
}

export type BiasAnalysis = {
  strategy: string
  symbol: string | null
  stock_name?: string | null
  as_of_date: string
  bar_count: number
  selected_bias_period: BiasPeriod
  indicators: {
    close: number | null
    ma5: number | null
    ma20: number | null
    ma20_slope_pct: number | null
    bias6: number | null
    bias12: number | null
    bias24: number | null
    selected_bias: number | null
    volume: number | null
    volume_ratio: number | null
    turnover_rate: number | null
  }
  signals: Record<BiasSignalKey, BiasSignal>
  exit_signals: {
    key: string
    name: string
    triggered: boolean
    action: 'sell' | 'reduce' | 'watch'
    action_label: string
    detail: string
  }[]
  summary: {
    status: 'confirmed' | 'watch' | 'inactive'
    action: 'buy' | 'sell' | 'reduce' | 'watch'
    action_label: string
    confirmed_signals: BiasSignalKey[]
    watch_signals: BiasSignalKey[]
    title: string
    detail: string
  }
  score: {
    total_score: number
    grade: string
    available_weight_pct: number
    factors: BiasFactor[]
    hard_risk_filters: { name: string; passed: boolean | null; detail: string }[]
    signal_confirmation_count: number
  }
  chart: {
    trade_date: string
    close: number | null
    ma5: number | null
    ma20: number | null
    bias6: number | null
    bias12: number | null
    bias24: number | null
  }[]
  assumptions: {
    oversold_bias6_threshold: number
    oversold_bias12_threshold: number
    pullback_bias6_range: number[]
    divergence_confirmation_bars: number
    ma20_break_confirmation_closes: number
    note: string
  }
}

export type BiasBacktestParams = {
  symbol: string
  signalType: BiasSignalKey
  biasPeriod: BiasPeriod
  initialCapital: number
  stopLossPct: number
  exitRule: 'bias_target' | 'ma20_break'
  exitBiasThreshold: number
  costRate: number
}

export type BiasBacktestTrade = {
  entry_date: string
  exit_date: string
  entry_price: number
  exit_price: number
  quantity: number
  pnl: number
  return_pct: number
  exit_reason: string
}

export type BiasBacktest = {
  strategy: string
  symbol: string | null
  signal_type: BiasSignalKey
  bias_period: BiasPeriod
  exit_rule: 'bias_target' | 'ma20_break'
  exit_bias_threshold: number | null
  initial_capital: number
  ending_equity: number
  total_return_pct: number
  annualized_return_pct: number
  max_drawdown_pct: number
  win_rate_pct: number | null
  profit_factor: number | null
  trade_count: number
  stop_loss_pct: number
  cost_rate_per_side: number
  open_position: {
    entry_date: string
    avg_price: number
    quantity: number
    last_price: number | null
    unrealised_pnl: number
  } | null
  trades: BiasBacktestTrade[]
  signal_log: { trade_date: string; action: string; price: number | null; detail: string }[]
  equity_curve: { trade_date: string; equity: number }[]
  execution: string
  assumptions: Record<string, string>
}
