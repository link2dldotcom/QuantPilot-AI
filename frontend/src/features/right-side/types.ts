export type RightSideIndicatorSet = {
  close: number | null
  ma5: number | null
  ma10: number | null
  ma20: number | null
  boll_mid: number | null
  boll_up: number | null
  boll_dn: number | null
  macd_dif: number | null
  macd_dea: number | null
  macd_bar: number | null
  volume: number | null
  volume_ma5: number | null
  volume_ratio: number | null
  turnover_rate: number | null
}

export type RightSideBreakout = {
  trade_date: string
  open: number | null
  close: number | null
  high: number | null
  ma20: number | null
  volume: number | null
  volume_ma5: number | null
  volume_expand_ratio: number | null
  volume_threshold: number
  macd_dif: number | null
  macd_dea: number | null
  macd_bar: number | null
}

export type RightSidePullback = {
  trade_date: string
  open: number | null
  low: number | null
  close: number | null
  ma20: number | null
  zone_low: number | null
  zone_high: number | null
  volume: number | null
  t0_volume: number | null
  volume_ratio_to_t0: number | null
  hold_ma20: boolean
  volume_shrunk: boolean
  stop_fall: string | null
  day_offset: number
}

export type RightSideState = {
  stage: string
  stage_label: string
  breakout: RightSideBreakout | null
  pullback: RightSidePullback | null
  days_since_breakout: number | null
  note: string
}

export type RightSideCheckItem = {
  label: string
  passed: boolean | null
  detail: string
}

export type RightSideCheckStage = {
  stage: string
  tone: 'breakout' | 'pullback' | 'entry'
  items: RightSideCheckItem[]
}

export type RightSideSignal = {
  action: 'buy_first' | 'buy_add' | 'wait' | 'hold'
  title: string
  detail: string
}

export type RightSidePlan = {
  position_pct: number
  planned_amount: number
  first_tranche_pct: number
  add_tranche_pct: number
  first_quantity: number
  first_amount: number
  add_quantity: number
  add_amount: number
  reference_price: number
  stop_loss_pct: number
  stop_price: number | null
  breakeven_trigger_price: number | null
  breakeven_stop_price: number | null
  max_hold_reference_days: number
  execution: string
}

export type RightSideChartPoint = {
  trade_date: string
  close: number
  ma5: number | null
  ma20: number | null
  boll_up: number | null
  boll_dn: number | null
  volume: number | null
}

export type RightSideChartMarker = {
  trade_date: string
  kind: 'breakout' | 'pullback' | 'trigger'
  label: string
}

export type RightSideChart = {
  points: RightSideChartPoint[]
  markers: RightSideChartMarker[]
}

export type RightSideAnalysis = {
  strategy: string
  symbol: string | null
  stock_name?: string | null
  as_of_date: string
  bar_count: number
  indicators: RightSideIndicatorSet
  state: RightSideState
  checks: RightSideCheckStage[]
  signal: RightSideSignal
  plan: RightSidePlan
  chart: RightSideChart
}

export type RightSideTrade = {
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

export type RightSideOpenPosition = {
  entry_date: string
  avg_price: number | null
  quantity: number
  last_price: number | null
  unrealised_pnl: number
  tranches: number
}

export type RightSideEquityPoint = {
  trade_date: string
  equity: number
}

export type RightSideSignalLogEntry = {
  trade_date: string
  action: string
  price: number | null
  detail: string
}

export type RightSideBacktest = {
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
  stop_loss_pct: number
  vol_expand_ratio: number
  vol_shrink_ratio: number
  position_pct: number
  cost_rate: number
  max_hold_reference_days: number
  execution: string
  open_position: RightSideOpenPosition | null
  trades: RightSideTrade[]
  signal_log: RightSideSignalLogEntry[]
  equity_curve: RightSideEquityPoint[]
}

export type RightSideParams = {
  initialCapital: number
  stopLossPct: number
  volExpandRatio: number
  volShrinkRatio: number
  positionPct: number
}

export type VolumePullbackCandidate = {
  code: string
  stock_name: string | null
  status: 'buyable' | 'watch'
  start_date: string
  start_return_pct: number
  start_volume_ratio: number
  signal_date: string
  close: number
  turnover_rate: number
  volume_ratio: number
  pullback_pct: number
  strength: number
}

export type VolumePullbackExcludedStock = {
  code: string
  name: string | null
  reason: string
}

export type VolumePullbackScreenResult = {
  data_source: string
  as_of_date: string
  stock_pool_count: number
  scanned_count: number
  candidate_count: number
  buyable_count: number
  watch_count: number
  excluded_stocks: VolumePullbackExcludedStock[]
  candidates: VolumePullbackCandidate[]
}
