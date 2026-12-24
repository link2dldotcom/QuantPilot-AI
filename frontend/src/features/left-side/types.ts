export type LeftSideIndicatorSet = {
  close: number | null
  ma20: number | null
  ma60: number | null
  boll_mid: number | null
  boll_up: number | null
  boll_dn: number | null
  bias20: number | null
  rsi6: number | null
  rsi14: number | null
  kdj_k: number | null
  kdj_d: number | null
  kdj_j: number | null
  macd_dif: number | null
  macd_dea: number | null
  macd_bar: number | null
  volume: number | null
  volume_ma10: number | null
}

export type LeftSideState = {
  stage: string
  stage_label: string
  tranche_count: number
  price_1: number | null
  price_2: number | null
  avg_cost: number | null
  hold_days: number
  first_tp_done: boolean
  note: string
}

export type LeftSideCheckItem = {
  label: string
  passed: boolean | null
  detail: string
}

export type LeftSideCheckStage = {
  stage: string
  tone: 'breakout' | 'pullback' | 'entry' | 'exit'
  items: LeftSideCheckItem[]
}

export type LeftSideSignal = {
  action: 'buy_first' | 'buy_add2' | 'buy_add3' | 'sell' | 'wait' | 'hold'
  title: string
  detail: string
}

export type LeftSidePlan = {
  position_pct: number
  planned_amount: number
  tranche_ratios: number[]
  tranche_amounts: number[]
  tranche_quantities: number[]
  reference_price: number
  price_1: number | null
  price_2_trigger: number | null
  price_3_trigger: number | null
  first_tp_price: number | null
  second_tp_price: number | null
  stop_price: number | null
  max_loss_pct: number
  max_hold_days: number
  execution: string
}

export type LeftSideChartPoint = {
  trade_date: string
  close: number
  ma20: number | null
  ma60: number | null
  boll_up: number | null
  boll_dn: number | null
}

export type LeftSideChartMarker = {
  trade_date: string
  kind: 'entry' | 'add' | 'final' | 'exit'
  label: string
}

export type LeftSideChart = {
  points: LeftSideChartPoint[]
  markers: LeftSideChartMarker[]
}

export type LeftSideAnalysis = {
  strategy: string
  symbol: string | null
  stock_name?: string | null
  as_of_date: string
  bar_count: number
  indicators: LeftSideIndicatorSet
  state: LeftSideState
  checks: LeftSideCheckStage[]
  signal: LeftSideSignal
  plan: LeftSidePlan
  chart: LeftSideChart
}

export type LeftSideTrade = {
  entry_date: string
  exit_date: string
  entry_price: number
  exit_price: number
  quantity: number
  pnl: number
  return_pct: number
  exit_reason: string
  tranches: number
}

export type LeftSideOpenPosition = {
  entry_date: string
  avg_price: number | null
  quantity: number
  last_price: number | null
  unrealised_pnl: number
  tranches: number
}

export type LeftSideEquityPoint = {
  trade_date: string
  equity: number
}

export type LeftSideSignalLogEntry = {
  trade_date: string
  action: string
  price: number | null
  detail: string
}

export type LeftSideBacktest = {
  strategy: string
  symbol: string | null
  initial_capital: number
  ending_equity: number
  total_return_pct: number
  annualized_return_pct: number
  max_drawdown_pct: number
  win_rate_pct: number | null
  profit_factor: number | null
  trade_count: number
  avg_hold_days: number | null
  bias_threshold: number
  rsi_oversold: number
  add_drop_pct: number
  final_drop_pct: number
  max_loss_pct: number
  max_hold_days: number
  position_pct: number
  cost_rate: number
  execution: string
  open_position: LeftSideOpenPosition | null
  trades: LeftSideTrade[]
  signal_log: LeftSideSignalLogEntry[]
  equity_curve: LeftSideEquityPoint[]
}

export type LeftSideParams = {
  initialCapital: number
  biasThreshold: number
  rsiOversold: number
  addDropPct: number
  finalDropPct: number
  maxLossPct: number
  maxHoldDays: number
  positionPct: number
  entryMode?: 'combined' | 'boll' | 'bias'
}
