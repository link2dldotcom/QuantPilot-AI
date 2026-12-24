import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from 'react'
import './App.css'
import { request } from './services/api'
import { PortfolioDiagnosisView } from './features/portfolio-diagnosis/PortfolioDiagnosisView'
import { BiasStrategyView } from './features/bias-strategy/BiasStrategyView'
import { RightSideView } from './features/right-side/RightSideView'
import { LeftSideView } from './features/left-side/LeftSideView'

type View = 'overview' | 'scan' | 'strategy-pool' | 'industry-rotation' | 'market-review' | 'board-stocks' | 'backtest' | 'long-term' | 'bias-strategy' | 'right-side' | 'left-side' | 'stock-agent' | 'portfolio-diagnosis' | 'stocks'
const DAILY_STRATEGIES = ['score_threshold', 'oversold_rebound', 'boll_kdj_rsi', 'long_term_trend', 'candlestick_pattern', 'right_side_pullback', 'left_side_reversion', 'low_position_surge', 'volume_turnover_ma', 'bias'] as const
type DailyStrategy = (typeof DAILY_STRATEGIES)[number]
type BacktestStrategy = 'score_threshold' | 'oversold_rebound' | 'boll_kdj_rsi' | 'ashare_mtf'
const MAX_BATCH_SYNC = 20
const STRATEGY_LABELS: Record<DailyStrategy, string> = {
  score_threshold: '多因子评分策略',
  oversold_rebound: '量价共振超跌反弹',
  boll_kdj_rsi: '布林KDJ RSI共振',
  long_term_trend: '长期趋势六因子',
  candlestick_pattern: 'K线形态口诀',
  right_side_pullback: '右侧突破缩量回踩',
  left_side_reversion: '左侧超跌金字塔',
  low_position_surge: '低位放量启动',
  volume_turnover_ma: '量比换手均线',
  bias: 'BIAS 乖离率策略',
}

type BusyAction = 'refresh' | 'scan' | 'sync' | 'sync-batch' | 'strategy-pool' | 'industry-rotation' | 'industry-rotation-export' | 'market-review' | 'board-stocks' | 'backtest' | 'backtest-recommend' | 'backtest-export' | 'overview-analysis' | 'save-stock' | 'delete-stock' | null

type Stock = {
  symbol: string
  name: string | null
  group: string
  quantity: number
  cost_price: number | null
  enabled: boolean
}

type ScanResult = {
  symbol: string
  name: string | null
  status: string
  trade_date?: string
  close?: number
  total_score?: number
  signal?: string
  factor_scores?: Record<string, number | null>
  available_factors_weight_pct?: number
  coverage_group?: 'full' | 'high' | 'medium' | 'low'
  metrics?: Record<string, number | null>
  patterns?: string[]
  explanation?: string[]
  rows?: number
  required_rows?: number
}

type BacktestTrade = {
  entry_date: string
  exit_date: string
  entry_price: number
  exit_price: number
  pnl: number
  return_pct: number
  exit_reason: string
}

type BacktestChartPoint = {
  trade_date: string
  close: number
  mb: number | null
  ub: number | null
  lb: number | null
  buy: boolean
  sell: boolean
  buy_price: number | null
  sell_price: number | null
}

type LongTermTrend = {
  timeframe: string
  trend: 'up' | 'down' | 'sideways'
  available: boolean
  as_of: string | null
  close: number | null
  ma_fast: number | null
  ma_slow: number | null
  slope_pct: number | null
}

type LongTermPivot = {
  kind: 'high' | 'low'
  pivot_date: string
  confirmed_at: string
  price: number
}

type StrategyPattern = {
  name: string
  direction: 'bullish' | 'bearish' | 'neutral'
  confirmed_at: string
  active: boolean
  neckline: number | null
  detail: string
  points?: { trade_date: string; price: number }[]
  kind?: 'candle' | 'price'
  mnemonic?: string
  strength?: number
  trade_date?: string
}

type LongTermSignal = {
  action: 'buy_watch' | 'hold' | 'exit'
  title: string
  detail: string
  total_score: number
  up_timeframes: number
  bullish_patterns: string[]
  bearish_patterns: string[]
}

type LongTermPosition = {
  capital: number
  close: number
  atr14: number
  stop_price: number
  risk_per_share: number
  risk_budget: number
  risk_pct: number
  atr_multiple: number
  max_position_pct: number
  suggested_quantity: number
  position_value: number
  position_pct: number
}

type LongTermChartPoint = {
  trade_date: string
  close: number
  open?: number
  high?: number
  low?: number
  volume?: number
}

type StrategyAnalysis = {
  strategy: string
  symbol: string | null
  stock_name?: string | null
  instrument_type?: 'stock' | 'index'
  instrument_name?: string | null
  data_source?: string | null
  data_source_warning?: string | null
  as_of_date: string
  bar_count: number
  indicators: Record<string, number | null>
  trends: Record<'monthly' | 'weekly' | 'daily', LongTermTrend>
  pivots?: LongTermPivot[]
  patterns: StrategyPattern[]
  chart: LongTermChartPoint[]
  factor_scores: Record<string, number>
  total_score: number
  signal: LongTermSignal
  position: LongTermPosition
}

type LongTermBacktestTrade = {
  entry_date: string
  exit_date: string
  entry_price: number
  exit_price: number
  quantity: number
  pnl: number
  return_pct: number
  exit_reason: string
}

type LongTermBacktest = {
  strategy: string
  symbol: string | null
  instrument_type?: 'stock' | 'index'
  instrument_name?: string | null
  data_source?: string | null
  data_source_warning?: string | null
  initial_capital: number
  ending_equity: number
  total_return_pct: number
  annualized_return_pct: number
  max_drawdown_pct: number
  win_rate_pct: number | null
  profit_factor: number | null
  trade_count: number
  entry_score: number
  exit_score: number
  execution: string
  trades: LongTermBacktestTrade[]
}

type IndexOption = {
  code: string
  name: string
}

type IndexOptionList = {
  indices: IndexOption[]
}

type StockAgentStatus = {
  default_provider: string
  ollama: {
    base_url: string
    model: string
    available: boolean
    models?: string[]
    error?: string
  }
  glm: {
    base_url: string
    model: string
    configured: boolean
  }
}

type StockAgentResult = {
  provider: string
  provider_label: string
  model: string
  content: string
  symbol: string
  name: string | null
  as_of_date: string
  warnings: string[]
  context_markdown: string
}

type AdviceCheck = {
  name: string
  passed: boolean | null
  description: string
}

type TodayAdvice = {
  action: string
  title: string
  detail: string
  checks: AdviceCheck[]
  signal_date: string
  position_quantity: number
  suggested_quantity: number
  score?: number | null
  entry_threshold?: number | null
  exit_threshold?: number | null
  execution: string
}

type MtfAdvice = {
  symbol: string
  stock_name: string | null
  strategy: 'ashare_mtf'
  signal_date: string
  close: number
  action: string
  title: string
  detail: string
  chart_setup: boolean
  checks: AdviceCheck[]
  position_quantity: number
  suggested_quantity: number
  execution: string
  daily_data_date: string
  intraday_data_source: string
  timeframes: {
    daily_bars: number
    hourly_bars: number
  }
  data_warning: string
}

type BacktestResult = {
  symbol: string
  stock_name?: string | null
  strategy: string
  entry_rule: string
  exit_rule: string
  execution: string
  initial_capital: number
  ending_equity: number
  total_return_pct: number
  annualized_return_pct: number
  max_drawdown_pct: number
  win_rate_pct: number | null
  profit_loss_ratio: number | null
  sharpe_ratio?: number | null
  trade_count: number
  winning_trades: number
  losing_trades: number
  cost_per_side_pct: number
  commission_rate_pct?: number | null
  stamp_tax_rate_pct?: number | null
  slippage_rate_pct?: number | null
  fundamental_filter_applied?: boolean | null
  start_date: string
  end_date: string
  trades: BacktestTrade[]
  chart_data?: BacktestChartPoint[] | null
  today_advice?: TodayAdvice | null
}

type BacktestRecommendation = {
  entry_score_threshold: number
  exit_score_threshold: number
  tested_combinations: number
  estimated_total_return_pct: number
  backtest: BacktestResult
}

type StrategyPoolStock = {
  symbol: string
  name: string | null
  group: string
  position_quantity: number
  status: string
  trade_date?: string
  close?: number
  action?: string
  title?: string
  detail?: string
  suggested_quantity?: number
  score?: number | null
  message?: string
}

type StrategyPoolResult = {
  strategy: DailyStrategy
  entry_score_threshold: number
  exit_score_threshold: number
  total_count: number
  screened_count: number
  unavailable_count: number
  action_counts: Record<string, number>
  stocks: StrategyPoolStock[]
}

type StrategyCompareEntry = {
  status: string
  action: string | null
  title: string | null
  trade_date?: string | null
  close?: number | null
  message?: string | null
}

type StrategyCompareStock = {
  symbol: string
  name: string | null
  group: string
  entries: Record<string, StrategyCompareEntry | null>
}

type StrategyCompareResult = {
  strategies: string[]
  totals: Record<string, { total_count: number; screened_count: number; unavailable_count: number; action_counts: Record<string, number> }>
  stock_count: number
  stocks: StrategyCompareStock[]
}

type SyncResult = {
  symbol: string
  name?: string | null
  status: string
  rows?: number
  supplemental_rows?: number
  latest_date?: string
  requested_end_date?: string | null
  data_source?: string
  market_index_sync?: {
    index_code: string
    status: string
    latest_date?: string
    data_source?: string
    message?: string
  }
  warnings?: string[]
  message?: string
}

type RotationPeriod = '1d' | '3d' | '5d' | '10d' | '20d'

type IndustryFlowMetrics = {
  rank: number | null
  pct_change: number | null
  inflow_yi: number | null
  outflow_yi: number | null
  net_inflow_yi: number | null
}

type IndustryRotation = {
  industry: string
  industry_index: number | null
  company_count: number | null
  leading_stock: string | null
  leading_stock_pct_change: number | null
  periods: Partial<Record<RotationPeriod, IndustryFlowMetrics>>
  rotation_signal: string
  flow_signal: string
  startup?: boolean
  startup_detail?: string
  persistence_score?: number | null
  persistence_label?: string
  persistence_detail?: string
}

type IndustryRotationResult = {
  as_of_date: string
  data_source: string
  flow_unit: string
  period_options: { key: RotationPeriod; label: string }[]
  period_status: Record<RotationPeriod, {
    label: string
    available: boolean
    industry_count: number
    error: string | null
  }>
  industry_count: number
  industries: IndustryRotation[]
}

type MarketIndexPerformance = {
  symbol: string
  name: string
  trade_date: string
  close: number
  pct_change: number | null
  data_source: string
}

type MarketReviewResult = {
  trade_date: string
  us_session_date: string
  us_average_pct_change: number | null
  a_share_benchmark_pct_change: number | null
  relative_change_pct_points: number | null
  summary: string
  us_indices: MarketIndexPerformance[]
  a_share_indices: MarketIndexPerformance[]
  errors: { market: string; symbol: string; name: string; message: string }[]
}

type BoardRankStock = {
  board: string
  symbol: string
  name: string | null
  trade_date: string
  close: number
  total_score: number
  signal: string
  available_factors_weight_pct: number
  patterns: string[]
}

type BoardOption = {
  name: string
  code: string | null
}

type BoardOptionList = {
  count: number
  data_source?: string | null
  warning?: string | null
  boards: BoardOption[]
}

type BoardRankingResult = {
  board?: string | null
  data_source?: string | null
  limit: number
  minimum_score_exclusive: number
  candidate_count: number
  scored_count: number
  qualified_count: number
  insufficient_history_count: number
  error_count: number
  managed_stock_count: number
  failures: { symbol: string; message: string }[]
  data_scope: string
  stocks: BoardRankStock[]
}

const boardRankingStorageKey = 'quantpilot-ai.board-ranking-result'
const boardSelectionStorageKey = 'quantpilot-ai.board-selection'
const industryRotationStorageKey = 'quantpilot-ai.industry-rotation-result'
const marketReviewStorageKey = 'quantpilot-ai.market-review-result'
const strategyPoolStorageKey = 'quantpilot-ai.strategy-pool-result'
const overviewAnalysisStorageKey = 'quantpilot-ai.overview-analysis-result'
const overviewMtfAdviceStorageKey = 'quantpilot-ai.overview-mtf-advice'
const overviewStrategyStorageKey = 'quantpilot-ai.overview-strategy'
const longTermAnalysisStorageKey = 'quantpilot-ai.long-term-analysis'
const longTermBacktestStorageKey = 'quantpilot-ai.long-term-backtest'
const longTermIndexStorageKey = 'quantpilot-ai.long-term-index-code'
const candlestickAnalysisStorageKey = 'quantpilot-ai.candlestick-analysis'
const candlestickBacktestStorageKey = 'quantpilot-ai.candlestick-backtest'
const stockAgentStorageKey = 'quantpilot-ai.stock-agent-result'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isStockAgentResult(value: unknown): value is StockAgentResult {
  return isRecord(value)
    && typeof value.content === 'string'
    && typeof value.symbol === 'string'
    && typeof value.provider === 'string'
}

function isNullableNumber(value: unknown): value is number | null {
  return value === null || typeof value === 'number'
}

function isRotationPeriod(value: unknown): value is RotationPeriod {
  return value === '1d' || value === '3d' || value === '5d' || value === '10d' || value === '20d'
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string')
}

function isIndustryFlowMetrics(value: unknown): value is IndustryFlowMetrics {
  if (!isRecord(value)) return false
  return isNullableNumber(value.rank)
    && isNullableNumber(value.pct_change)
    && isNullableNumber(value.inflow_yi)
    && isNullableNumber(value.outflow_yi)
    && isNullableNumber(value.net_inflow_yi)
}

function isIndustryRotation(value: unknown): value is IndustryRotation {
  if (!isRecord(value) || !isRecord(value.periods)) return false
  return typeof value.industry === 'string'
    && isNullableNumber(value.industry_index)
    && isNullableNumber(value.company_count)
    && (typeof value.leading_stock === 'string' || value.leading_stock === null)
    && isNullableNumber(value.leading_stock_pct_change)
    && Object.entries(value.periods).every(([period, metrics]) => (
      isRotationPeriod(period) && isIndustryFlowMetrics(metrics)
    ))
    && typeof value.rotation_signal === 'string'
    && typeof value.flow_signal === 'string'
}

function isIndustryRotationResult(value: unknown): value is IndustryRotationResult {
  if (!isRecord(value) || !isRecord(value.period_status)) return false
  const periodStatus = value.period_status
  return typeof value.as_of_date === 'string'
    && typeof value.data_source === 'string'
    && typeof value.flow_unit === 'string'
    && Array.isArray(value.period_options)
    && value.period_options.every((option) => (
      isRecord(option) && isRotationPeriod(option.key) && typeof option.label === 'string'
    ))
    && (['1d', '3d', '5d', '10d', '20d'] as const).every((period) => {
      const status = periodStatus[period]
      return isRecord(status)
        && typeof status.label === 'string'
        && typeof status.available === 'boolean'
        && typeof status.industry_count === 'number'
        && (typeof status.error === 'string' || status.error === null)
    })
    && typeof value.industry_count === 'number'
    && Array.isArray(value.industries)
    && value.industries.every(isIndustryRotation)
}

function isMarketIndexPerformance(value: unknown): value is MarketIndexPerformance {
  if (!isRecord(value)) return false
  return typeof value.symbol === 'string'
    && typeof value.name === 'string'
    && typeof value.trade_date === 'string'
    && typeof value.close === 'number'
    && isNullableNumber(value.pct_change)
    && typeof value.data_source === 'string'
}

function isMarketReviewResult(value: unknown): value is MarketReviewResult {
  if (!isRecord(value)) return false
  return typeof value.trade_date === 'string'
    && typeof value.us_session_date === 'string'
    && isNullableNumber(value.us_average_pct_change)
    && isNullableNumber(value.a_share_benchmark_pct_change)
    && isNullableNumber(value.relative_change_pct_points)
    && typeof value.summary === 'string'
    && Array.isArray(value.us_indices)
    && value.us_indices.every(isMarketIndexPerformance)
    && Array.isArray(value.a_share_indices)
    && value.a_share_indices.every(isMarketIndexPerformance)
    && Array.isArray(value.errors)
    && value.errors.every((error) => (
      isRecord(error)
      && typeof error.market === 'string'
      && typeof error.symbol === 'string'
      && typeof error.name === 'string'
      && typeof error.message === 'string'
    ))
}

function isStrategyPoolStock(value: unknown): value is StrategyPoolStock {
  if (!isRecord(value)) return false
  return typeof value.symbol === 'string'
    && (typeof value.name === 'string' || value.name === null)
    && typeof value.group === 'string'
    && typeof value.position_quantity === 'number'
    && typeof value.status === 'string'
    && (typeof value.trade_date === 'string' || value.trade_date === undefined)
    && (isNullableNumber(value.close) || value.close === undefined)
    && (typeof value.action === 'string' || value.action === undefined)
    && (typeof value.title === 'string' || value.title === undefined)
    && (typeof value.detail === 'string' || value.detail === undefined)
    && (isNullableNumber(value.suggested_quantity) || value.suggested_quantity === undefined)
    && (isNullableNumber(value.score) || value.score === undefined)
    && (typeof value.message === 'string' || value.message === undefined)
}

function isStrategyPoolResult(value: unknown): value is StrategyPoolResult {
  if (!isRecord(value) || !isRecord(value.action_counts)) return false
  return DAILY_STRATEGIES.includes(value.strategy as DailyStrategy)
    && typeof value.entry_score_threshold === 'number'
    && typeof value.exit_score_threshold === 'number'
    && typeof value.total_count === 'number'
    && typeof value.screened_count === 'number'
    && typeof value.unavailable_count === 'number'
    && Array.isArray(value.stocks)
    && value.stocks.every(isStrategyPoolStock)
    && Object.values(value.action_counts).every((count) => typeof count === 'number')
}

function isBacktestResult(value: unknown): value is BacktestResult {
  if (!isRecord(value)) return false
  return typeof value.symbol === 'string'
    && typeof value.strategy === 'string'
    && typeof value.initial_capital === 'number'
    && typeof value.ending_equity === 'number'
    && typeof value.total_return_pct === 'number'
    && typeof value.annualized_return_pct === 'number'
    && typeof value.max_drawdown_pct === 'number'
    && (typeof value.win_rate_pct === 'number' || value.win_rate_pct === null)
    && (typeof value.profit_loss_ratio === 'number' || value.profit_loss_ratio === null)
    && typeof value.trade_count === 'number'
    && typeof value.winning_trades === 'number'
    && typeof value.losing_trades === 'number'
    && typeof value.cost_per_side_pct === 'number'
    && typeof value.start_date === 'string'
    && typeof value.end_date === 'string'
    && Array.isArray(value.trades)
}

function isMtfAdvice(value: unknown): value is MtfAdvice {
  if (!isRecord(value) || !isRecord(value.timeframes)) return false
  return typeof value.symbol === 'string'
    && value.strategy === 'ashare_mtf'
    && typeof value.signal_date === 'string'
    && typeof value.close === 'number'
    && typeof value.action === 'string'
    && typeof value.title === 'string'
    && typeof value.detail === 'string'
    && typeof value.chart_setup === 'boolean'
    && Array.isArray(value.checks)
    && typeof value.position_quantity === 'number'
    && typeof value.suggested_quantity === 'number'
    && typeof value.execution === 'string'
    && typeof value.daily_data_date === 'string'
    && typeof value.intraday_data_source === 'string'
    && typeof value.timeframes.daily_bars === 'number'
    && typeof value.timeframes.hourly_bars === 'number'
    && typeof value.data_warning === 'string'
}

function isBoardRankStock(value: unknown): value is BoardRankStock {
  if (!isRecord(value)) return false
  return typeof value.board === 'string'
    && typeof value.symbol === 'string'
    && (typeof value.name === 'string' || value.name === null)
    && typeof value.trade_date === 'string'
    && typeof value.close === 'number'
    && typeof value.total_score === 'number'
    && typeof value.signal === 'string'
    && typeof value.available_factors_weight_pct === 'number'
    && isStringArray(value.patterns)
}

function isBoardRankingResult(value: unknown): value is BoardRankingResult {
  if (!isRecord(value)) return false
  return typeof value.limit === 'number'
    && typeof value.minimum_score_exclusive === 'number'
    && typeof value.candidate_count === 'number'
    && typeof value.scored_count === 'number'
    && typeof value.qualified_count === 'number'
    && typeof value.insufficient_history_count === 'number'
    && typeof value.error_count === 'number'
    && typeof value.managed_stock_count === 'number'
    && typeof value.data_scope === 'string'
    && Array.isArray(value.failures)
    && value.failures.every((failure) => (
      isRecord(failure)
      && typeof failure.symbol === 'string'
      && typeof failure.message === 'string'
    ))
    && Array.isArray(value.stocks)
    && value.stocks.every(isBoardRankStock)
}

function isStrategyAnalysis(value: unknown): value is StrategyAnalysis {
  if (!isRecord(value)) return false
  const signal = value.signal
  const position = value.position
  const chart = value.chart
  return typeof value.as_of_date === 'string'
    && typeof value.total_score === 'number'
    && isRecord(value.indicators)
    && isRecord(value.trends)
    && isRecord(value.factor_scores)
    && isRecord(signal) && typeof signal.title === 'string' && typeof signal.action === 'string'
    && isRecord(position) && typeof position.suggested_quantity === 'number'
    && Array.isArray(value.patterns)
    && Array.isArray(chart)
    && chart.every((point) => isRecord(point) && typeof point.trade_date === 'string' && typeof point.close === 'number')
}

function isLongTermBacktest(value: unknown): value is LongTermBacktest {
  if (!isRecord(value)) return false
  return typeof value.total_return_pct === 'number'
    && typeof value.ending_equity === 'number'
    && typeof value.trade_count === 'number'
    && Array.isArray(value.trades)
}

function loadLongTermResult<T>(key: string, isResult: (value: unknown) => value is T): T | null {
  const stored = loadStoredResult<{ symbol: string; result: T }>(
    key,
    'long-term result',
    (value): value is { symbol: string; result: T } => isRecord(value)
      && typeof value.symbol === 'string'
      && isResult(value.result),
  )
  return stored?.result ?? null
}

function saveLongTermResult<T>(key: string, symbol: string, result: T): boolean {
  return saveStoredResult(key, 'long-term result', { symbol, result })
}

function loadBoardRankingResult(): BoardRankingResult | null {
  let stored: string | null
  try {
    stored = window.localStorage.getItem(boardRankingStorageKey)
  } catch (error) {
    console.error('Unable to read the saved high-score ranking result.', error)
    return null
  }
  if (!stored) return null

  let parsed: unknown
  try {
    parsed = JSON.parse(stored)
  } catch (error) {
    console.error('Unable to parse the saved high-score ranking result.', error)
    return null
  }
  if (!isBoardRankingResult(parsed)) {
    console.error('The saved high-score ranking result has an unexpected shape.')
    return null
  }
  return parsed
}

function saveBoardRankingResult(result: BoardRankingResult): boolean {
  try {
    window.localStorage.setItem(boardRankingStorageKey, JSON.stringify(result))
    return true
  } catch (error) {
    console.error('Unable to save the high-score ranking result.', error)
    return false
  }
}

function loadStoredResult<T>(key: string, label: string, isResult: (value: unknown) => value is T): T | null {
  let stored: string | null
  try {
    stored = window.localStorage.getItem(key)
  } catch (error) {
    console.error(`Unable to read the saved ${label}.`, error)
    return null
  }
  if (!stored) return null

  let parsed: unknown
  try {
    parsed = JSON.parse(stored)
  } catch (error) {
    console.error(`Unable to parse the saved ${label}.`, error)
    return null
  }
  if (!isResult(parsed)) {
    console.error(`The saved ${label} has an unexpected shape.`)
    return null
  }
  return parsed
}

function saveStoredResult<T>(key: string, label: string, result: T): boolean {
  try {
    window.localStorage.setItem(key, JSON.stringify(result))
    return true
  } catch (error) {
    console.error(`Unable to save the ${label}.`, error)
    return false
  }
}

const pageDate = new Intl.DateTimeFormat('zh-CN', {
  year: 'numeric',
  month: 'long',
  day: 'numeric',
}).format(new Date())

function closedDailyEndDateKey(): string {
  const parts = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  }).formatToParts(new Date())
  const value = (type: string) => parts.find((part) => part.type === type)?.value ?? ''
  const cutoff = new Date(Date.UTC(Number(value('year')), Number(value('month')) - 1, Number(value('day'))))
  const hour = Number(value('hour'))
  const minute = Number(value('minute'))
  if (hour < 15 || (hour === 15 && minute < 5)) cutoff.setUTCDate(cutoff.getUTCDate() - 1)
  const pad = (part: number) => String(part).padStart(2, '0')
  return `${cutoff.getUTCFullYear()}${pad(cutoff.getUTCMonth() + 1)}${pad(cutoff.getUTCDate())}`
}

const factorLabels: Record<string, string> = {
  trend: '趋势',
  volume_price: '量价',
  turnover: '换手率',
  momentum: '动量',
  risk: '风险',
  chip_concentration: '筹码集中度',
  main_fund_flow: '主力资金',
}

const signalLabels: Record<string, string> = {
  strong_watch: '强势候选',
  watch: '重点观察',
  wait: '等待确认',
  avoid: '暂不考虑',
}

const agentStatusPattern = /(【未通过】|【通过】|【未纳入】|(?<=：)(?:未通过|通过|未纳入)|(?<=:)(?:未通过|通过|未纳入))/g

function renderAgentAnswer(content: string): ReactNode[] {
  return content.split(agentStatusPattern).map((part, index) => {
    if (part.includes('未通过')) {
      return (
        <span key={index} className="agent-status fail">
          {part}
        </span>
      )
    }
    if (part.includes('通过')) {
      return (
        <span key={index} className="agent-status pass">
          {part}
        </span>
      )
    }
    if (part.includes('未纳入')) {
      return (
        <span key={index} className="agent-status muted">
          {part}
        </span>
      )
    }
    return part
  })
}

function describeResultSymbol(symbol: string | null, ...nameCandidates: (string | null | undefined)[]): string {
  if (!symbol) return ''
  const name = nameCandidates.find((candidate) => candidate)
  return name ? `${name}（${symbol}）` : `结果标的 ${symbol}`
}

function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return value.toLocaleString('zh-CN', { maximumFractionDigits: digits })
}

function formatMoney(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `¥${value.toLocaleString('zh-CN', { maximumFractionDigits: 2 })}`
}

function dataSourceLabel(source: string | null | undefined): string {
  const labels: Record<string, string> = {
    tushare: 'Tushare',
    eastmoney: '东方财富',
    tencent: '腾讯备用源',
    baostock: 'BaoStock备用源',
    joinquant: '聚宽备用源',
  }
  return source ? labels[source] ?? source : '未知数据源'
}

function signalLabel(signal: string | undefined): string {
  return signal ? signalLabels[signal] ?? signal : '—'
}

function adviceActionLabel(action: string | undefined): string {
  const labels: Record<string, string> = {
    buy: '买入',
    sell: '卖出',
    reduce: '减仓',
    wait: '观望',
    hold: '持有',
  }
  return action ? labels[action] ?? action : '—'
}

function SymbolPicker({ stocks, value, onChange }: { stocks: Stock[]; value: string; onChange: (symbol: string) => void }) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const current = stocks.find((stock) => stock.symbol === value)
  const label = current ? `${current.symbol} ${current.name ?? ''}`.trim() : value
  const keyword = query.trim().toLowerCase()
  const matches = (keyword
    ? stocks.filter((stock) => stock.symbol.includes(keyword) || (stock.name ?? '').toLowerCase().includes(keyword))
    : stocks
  ).slice(0, 60)

  const commit = (symbol: string) => {
    onChange(symbol)
    setQuery('')
    setOpen(false)
    setActive(0)
    inputRef.current?.blur()
  }

  return (
    <div className="symbol-picker symbol-combobox">
      <span>当前标的</span>
      <input
        ref={inputRef}
        value={open ? query : label}
        placeholder={stocks.length === 0 ? '暂无股票' : '输入代码或名称'}
        aria-label="搜索并选择当前股票"
        role="combobox"
        aria-expanded={open}
        aria-controls="symbol-options"
        autoComplete="off"
        onChange={(event) => {
          setQuery(event.target.value)
          setOpen(true)
          setActive(0)
        }}
        onFocus={() => {
          setOpen(true)
          setQuery('')
        }}
        onKeyDown={(event) => {
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault()
            if (!open) {
              setOpen(true)
              return
            }
            if (matches.length === 0) return
            const step = event.key === 'ArrowDown' ? 1 : -1
            setActive((index) => (index + step + matches.length) % matches.length)
          } else if (event.key === 'Enter') {
            if (open && matches[active]) {
              event.preventDefault()
              commit(matches[active].symbol)
            }
          } else if (event.key === 'Escape') {
            setOpen(false)
            setQuery('')
            inputRef.current?.blur()
          }
        }}
        onBlur={(event) => {
          if (!event.currentTarget.parentElement?.contains(event.relatedTarget as Node | null)) {
            setOpen(false)
            setQuery('')
          }
        }}
      />
      {open && (
        <ul className="symbol-options" id="symbol-options" role="listbox">
          {matches.length === 0 && <li className="symbol-option-empty">未找到匹配的股票</li>}
          {matches.map((stock, index) => (
            <li key={stock.symbol}>
              <button
                type="button"
                role="option"
                aria-selected={stock.symbol === value}
                className={`symbol-option${index === active ? ' active' : ''}${stock.symbol === value ? ' selected' : ''}`}
                onMouseDown={(event) => event.preventDefault()}
                onMouseEnter={() => setActive(index)}
                onClick={() => commit(stock.symbol)}
              >
                <span className="symbol-option-code">{stock.symbol}</span>
                <span className="symbol-option-name">{stock.name ?? ''}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function Icon({ name }: { name: string }) {
  const paths: Record<string, string> = {
    grid: 'M3 3h7v7H3z M14 3h7v7h-7z M14 14h7v7h-7z M3 14h7v7H3z',
    scan: 'M4 7V4h3 M17 4h3v3 M20 17v3h-3 M7 20H4v-3 M7 12h10 M12 7v10',
    chart: 'M4 19V5 M4 19h17 M8 15l3-4 3 2 5-7',
    ai: 'M12 3l1.6 4.9 4.9 1.6-4.9 1.6L12 16l-1.6-4.9L5.5 9.5l4.9-1.6z M18.5 15l.7 2.1 2.1.7-2.1.7-.7 2.1-.7-2.1-2.1-.7 2.1-.7z',
    stocks: 'M4 20V8l8-5 8 5v12z M9 20v-6h6v6 M8 9h.01 M16 9h.01',
    refresh: 'M20 7v5h-5 M4 17v-5h5 M5.5 9A7 7 0 0 1 18 6l2 2 M4 16l2 2a7 7 0 0 0 12.5-3',
    sync: 'M12 3v3 M12 18v3 M3 12h3 M18 12h3 M5.64 5.64l2.12 2.12 M16.24 16.24l2.12 2.12 M18.36 5.64l-2.12 2.12 M7.76 16.24l-2.12 2.12 M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8',
    plus: 'M12 5v14 M5 12h14',
    arrow: 'M5 12h14 M13 6l6 6-6 6',
    download: 'M12 3v12 M7 10l5 5 5-5 M5 21h14',
  }
  return (
    <svg className="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={paths[name] ?? paths.grid} />
    </svg>
  )
}

function App() {
  const [view, setView] = useState<View>('overview')
  const [stocks, setStocks] = useState<Stock[]>([])
  const [scanResults, setScanResults] = useState<ScanResult[]>([])
  const [strategyPoolResult, setStrategyPoolResult] = useState<StrategyPoolResult | null>(
    () => loadStoredResult(strategyPoolStorageKey, 'strategy pool result', isStrategyPoolResult),
  )
  const [poolStrategy, setPoolStrategy] = useState<DailyStrategy>(
    () => strategyPoolResult?.strategy ?? 'oversold_rebound',
  )
  const [poolEntryScoreThreshold, setPoolEntryScoreThreshold] = useState(
    () => String(strategyPoolResult?.entry_score_threshold ?? 65),
  )
  const [poolExitScoreThreshold, setPoolExitScoreThreshold] = useState(
    () => String(strategyPoolResult?.exit_score_threshold ?? 50),
  )
  const [industryRotationResult, setIndustryRotationResult] = useState<IndustryRotationResult | null>(
    () => loadStoredResult(industryRotationStorageKey, 'industry rotation result', isIndustryRotationResult),
  )
  const [marketReviewResult, setMarketReviewResult] = useState<MarketReviewResult | null>(
    () => loadStoredResult(marketReviewStorageKey, 'market review result', isMarketReviewResult),
  )
  const [boardRankingResult, setBoardRankingResult] = useState<BoardRankingResult | null>(loadBoardRankingResult)
  const closedDailySyncs = useRef(new Map<string, { window: string; result: SyncResult }>())
  const [selectedSymbol, setSelectedSymbol] = useState('')
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [busy, setBusy] = useState<BusyAction>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [syncResults, setSyncResults] = useState<SyncResult[]>([])
  const [backtestResult, setBacktestResult] = useState<BacktestResult | null>(null)
  const [mtfAdvice, setMtfAdvice] = useState<MtfAdvice | null>(null)
  const [overviewAnalysis, setOverviewAnalysis] = useState<BacktestResult | null>(
    () => loadStoredResult(overviewAnalysisStorageKey, 'overview analysis result', isBacktestResult),
  )
  const [overviewMtfAdvice, setOverviewMtfAdvice] = useState<MtfAdvice | null>(
    () => loadStoredResult(overviewMtfAdviceStorageKey, 'overview MTF advice', isMtfAdvice),
  )
  const [overviewStrategy, setOverviewStrategy] = useState<BacktestStrategy>(() => {
    try {
      const stored = window.localStorage.getItem(overviewStrategyStorageKey)
      if (stored === 'oversold_rebound' || stored === 'score_threshold' || stored === 'boll_kdj_rsi' || stored === 'ashare_mtf') return stored
    } catch (error) {
      console.error('Unable to read the saved overview analysis strategy.', error)
    }
    return 'oversold_rebound'
  })
  const [initialCapital, setInitialCapital] = useState('100000')
  const [costRate, setCostRate] = useState('0.001')
  const [backtestStrategy, setBacktestStrategy] = useState<BacktestStrategy>('score_threshold')
  const [entryScoreThreshold, setEntryScoreThreshold] = useState('65')
  const [exitScoreThreshold, setExitScoreThreshold] = useState('50')
  const [newSymbol, setNewSymbol] = useState('')
  const [newName, setNewName] = useState('')
  const [nameBusy, setNameBusy] = useState(false)
  const [newGroup, setNewGroup] = useState('watchlist')
  const [newQuantity, setNewQuantity] = useState('0')
  const [newCostPrice, setNewCostPrice] = useState('')
  const [editingSymbol, setEditingSymbol] = useState<string | null>(null)
  const [stockScoreSort, setStockScoreSort] = useState<'asc' | 'desc' | null>(null)
  const [stockGroupFilter, setStockGroupFilter] = useState<'all' | 'holding' | 'watchlist'>('all')

  const selectedStock = stocks.find((stock) => stock.symbol === selectedSymbol)
  const stockNameMap = useMemo(
    () => Object.fromEntries(stocks.map((stock) => [stock.symbol, stock.name])) as Record<string, string | null>,
    [stocks],
  )
  const selectedScan = scanResults.find((result) => result.symbol === selectedSymbol)
  const recentReturn = selectedScan?.metrics?.return_5d
  const successfulScans = scanResults.filter((result) => result.status === 'ok')
  const topScan = useMemo(
    () => [...successfulScans].sort((a, b) => (b.total_score ?? -1) - (a.total_score ?? -1))[0],
    [successfulScans],
  )
  const filteredStocks = useMemo(
    () => stockGroupFilter === 'all' ? stocks : stocks.filter((stock) => (stock.group ?? 'watchlist') === stockGroupFilter),
    [stocks, stockGroupFilter],
  )
  const sortedStocks = useMemo(() => {
    if (!stockScoreSort) return filteredStocks

    return [...filteredStocks].sort((a, b) => {
      const aResult = scanResults.find((result) => result.symbol === a.symbol)
      const bResult = scanResults.find((result) => result.symbol === b.symbol)
      const aScore = aResult?.status === 'ok' && typeof aResult.total_score === 'number' ? aResult.total_score : null
      const bScore = bResult?.status === 'ok' && typeof bResult.total_score === 'number' ? bResult.total_score : null
      const coverageRank: Record<string, number> = { full: 4, high: 3, medium: 2, low: 1 }
      const aCoverage = coverageRank[aResult?.coverage_group ?? ''] ?? 0
      const bCoverage = coverageRank[bResult?.coverage_group ?? ''] ?? 0
      if (aCoverage !== bCoverage) return bCoverage - aCoverage

      if (aScore === null && bScore === null) return a.symbol.localeCompare(b.symbol, 'zh-CN')
      if (aScore === null) return 1
      if (bScore === null) return -1
      return stockScoreSort === 'desc' ? bScore - aScore : aScore - bScore
    })
  }, [filteredStocks, scanResults, stockScoreSort])

  async function loadScanResults(symbol?: string) {
    const path = symbol
      ? `/api/scan?${new URLSearchParams({ symbol })}`
      : '/api/scan'
    const results = await request<ScanResult[]>(path)
    if (!symbol) {
      setScanResults(results)
      return
    }

    setScanResults((current) => {
      const bySymbol = new Map(current.map((result) => [result.symbol, result]))
      results.forEach((result) => bySymbol.set(result.symbol, result))
      return [...bySymbol.values()].sort(
        (left, right) => {
          const coverageRank: Record<string, number> = { full: 4, high: 3, medium: 2, low: 1 }
          const coverageDiff =
            (coverageRank[right.coverage_group ?? ''] ?? 0)
            - (coverageRank[left.coverage_group ?? ''] ?? 0)
          return coverageDiff !== 0
            ? coverageDiff
            : (right.total_score ?? -1) - (left.total_score ?? -1)
        },
      )
    })
  }

  useEffect(() => {
    let active = true
    async function loadInitialData() {
      let stocksLoaded = false
      try {
        const items = await request<Stock[]>('/api/stocks')
        if (!active) return
        setStocks(items)
        if (items.length > 0) setSelectedSymbol((current) => current || items[0].symbol)
        stocksLoaded = true
      } catch (cause) {
        if (!active) return
        setError(cause instanceof Error ? cause.message : '无法读取股票列表')
      }

      try {
        const results = await request<ScanResult[]>('/api/scan')
        if (!active) return
        setScanResults(results)
      } catch (cause) {
        if (!active) return
        if (stocksLoaded) {
          setError(cause instanceof Error ? cause.message : '无法读取扫描结果')
        }
      }

      try {
        await request<{ status: string }>('/health')
        if (active) setApiOnline(true)
      } catch {
        if (active) setApiOnline(false)
      }
    }

    void loadInitialData()
    return () => { active = false }
  }, [])

  async function runScan() {
    setBusy('scan')
    setError('')
    setNotice('')
    try {
      await loadScanResults()
      setNotice('扫描结果已更新')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '扫描失败')
    } finally {
      setBusy(null)
    }
  }

  async function runStrategyPool() {
    if (stocks.length === 0) {
      setError('当前没有启用的管理股票，请先添加股票')
      return
    }
    const entryThreshold = Number(poolEntryScoreThreshold)
    const exitThreshold = Number(poolExitScoreThreshold)
    if (poolStrategy === 'score_threshold') {
      if (!poolEntryScoreThreshold.trim() || !Number.isInteger(entryThreshold) || entryThreshold < 0 || entryThreshold > 100) {
        setError('买入评分阈值必须是0到100之间的整数')
        return
      }
      if (!poolExitScoreThreshold.trim() || !Number.isInteger(exitThreshold) || exitThreshold < 0 || exitThreshold > 100) {
        setError('卖出评分阈值必须是0到100之间的整数')
        return
      }
      if (exitThreshold >= entryThreshold) {
        setError('卖出评分阈值必须低于买入评分阈值')
        return
      }
    }

    setBusy('strategy-pool')
    setError('')
    setNotice('')
    try {
      const params = new URLSearchParams({
        strategy: poolStrategy,
        entry_score_threshold: String(entryThreshold),
        exit_score_threshold: String(exitThreshold),
      })
      const result = await request<StrategyPoolResult>(`/api/strategy-pool?${params}`)
      setStrategyPoolResult(result)
      if (!saveStoredResult(strategyPoolStorageKey, 'strategy pool result', result)) {
        setError('筛选结果已显示，但未能保存到本地；刷新页面后可能无法恢复')
      }
      const counts = result.action_counts
      setNotice(
        `股票池筛选完成：共 ${result.total_count} 只，有效分析 ${result.screened_count} 只；`
        + `买入 ${counts.buy ?? 0}、卖出 ${counts.sell ?? 0}、减仓 ${counts.reduce ?? 0}、`
        + `观望/持有 ${(counts.wait ?? 0) + (counts.hold ?? 0)}`
        + (result.unavailable_count > 0 ? `，${result.unavailable_count} 只数据不足或分析失败` : ''),
      )
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '股票池策略筛选失败')
    } finally {
      setBusy(null)
    }
  }

  async function runIndustryRotationReview() {
    setBusy('industry-rotation')
    setError('')
    setNotice('')
    try {
      const result = await request<IndustryRotationResult>('/api/industry-rotation-review')
      setIndustryRotationResult(result)
      const availablePeriods = Object.values(result.period_status).filter((period) => period.available).length
      setNotice(`行业轮动复盘完成：${result.industry_count} 个行业，${availablePeriods}/${result.period_options.length} 个周期有数据`)
      if (!saveStoredResult(industryRotationStorageKey, 'industry rotation result', result)) {
        setError('复盘结果已显示，但未能保存到本地；刷新页面后可能无法恢复')
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '行业轮动复盘失败')
    } finally {
      setBusy(null)
    }
  }

  async function exportIndustryRotationReview() {
    if (!industryRotationResult) return
    setBusy('industry-rotation-export')
    setError('')
    setNotice('')
    try {
      const response = await fetch('/api/industry-rotation-review/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(industryRotationResult),
      })
      if (!response.ok) {
        const data: unknown = await response.json().catch(() => null)
        const body = typeof data === 'object' && data !== null ? data as Record<string, unknown> : null
        const detail = body?.detail
        const message = typeof detail === 'string'
          ? detail
          : detail
            ? JSON.stringify(detail)
            : `导出失败（HTTP ${response.status}）`
        throw new Error(message)
      }

      const fileUrl = URL.createObjectURL(await response.blob())
      const link = document.createElement('a')
      link.href = fileUrl
      link.download = `industry-rotation-${industryRotationResult.as_of_date}.xlsx`
      document.body.append(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(fileUrl), 1000)
      setNotice('行业轮动数据已导出为 Excel')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '行业轮动数据导出失败')
    } finally {
      setBusy(null)
    }
  }

  async function runMarketReview() {
    setBusy('market-review')
    setError('')
    setNotice('')
    try {
      const result = await request<MarketReviewResult>('/api/market-review')
      setMarketReviewResult(result)
      setNotice(`大盘复盘完成：A股交易日 ${result.trade_date}，匹配美股交易日 ${result.us_session_date}`)
      if (!saveStoredResult(marketReviewStorageKey, 'market review result', result)) {
        setError('复盘结果已显示，但未能保存到本地；刷新页面后可能无法恢复')
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '大盘复盘失败')
    } finally {
      setBusy(null)
    }
  }

  async function runBoardRanking(board: string) {
    setBusy('board-stocks')
    setError('')
    setNotice('')
    try {
      const result = await request<BoardRankingResult>(`/api/board-top-stocks?board=${encodeURIComponent(board)}`)
      setBoardRankingResult(result)
      const saved = saveBoardRankingResult(result)
      const managedStocks = await request<Stock[]>('/api/stocks')
      setStocks(managedStocks)
      setNotice(`「${result.board ?? board}」筛选完成，找到 ${result.qualified_count} 只评分大于${result.minimum_score_exclusive}的股票，已将展示的 ${result.managed_stock_count} 只加入股票管理列表${result.error_count > 0 ? `，${result.error_count} 只行情获取失败` : ''}`)
      if (!saved) setError('筛选结果已显示，但未能保存到本地；刷新页面后可能无法恢复')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '板块筛选失败')
    } finally {
      setBusy(null)
    }
  }

  async function syncData() {
    if (!selectedSymbol) {
      setError('请先选择要同步的股票')
      return
    }
    setBusy('sync')
    setError('')
    setNotice('')
    try {
      const syncWindow = closedDailyEndDateKey()
      const results = await request<SyncResult[]>(
        `/api/data/sync?${new URLSearchParams({
          symbol: selectedSymbol,
          closed_daily_bars_only: 'true',
        })}`,
        { method: 'POST' },
      )
      applySyncResults(results, syncWindow)
      const partialCount = results.filter((result) =>
        result.status === 'partial'
        || result.status === 'error'
        || result.market_index_sync?.status === 'error',
      ).length
      setNotice(partialCount > 0 ? `同步完成，${partialCount} 只股票有补充数据警告` : `同步完成，共 ${results.length} 只股票`)
      await loadScanResults(selectedSymbol)
      setApiOnline(true)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '数据同步失败')
    } finally {
      setBusy(null)
    }
  }

  function applySyncResults(results: SyncResult[], syncWindow: string) {
    setSyncResults(results)
    for (const result of results) {
      if (
        result.status !== 'error'
        && result.status !== 'no_data'
        && result.market_index_sync?.status !== 'error'
        && result.latest_date
      ) {
        closedDailySyncs.current.set(result.symbol, {
          window: result.requested_end_date ?? syncWindow,
          result,
        })
      }
    }
    setStocks((current) => current.map((stock) => {
      const result = results.find((item) => item.symbol === stock.symbol)
      return !stock.name && result?.name ? { ...stock, name: result.name } : stock
    }))
  }

  async function syncBatch(symbols: string[]): Promise<boolean> {
    if (symbols.length === 0) {
      setError('请先勾选要同步的股票')
      return false
    }
    if (symbols.length > MAX_BATCH_SYNC) {
      setError(`一次最多同步 ${MAX_BATCH_SYNC} 只股票`)
      return false
    }
    setBusy('sync-batch')
    setError('')
    setNotice(`批量同步 0/${symbols.length}`)
    const syncWindow = closedDailyEndDateKey()
    const collected: SyncResult[] = []
    try {
      for (let index = 0; index < symbols.length; index += 1) {
        const symbol = symbols[index]
        setNotice(`批量同步 ${index + 1}/${symbols.length}：${symbol}`)
        try {
          // 逐只复用「同步当前股」的同一个接口，行为与单独点击完全一致
          const results = await request<SyncResult[]>(
            `/api/data/sync?${new URLSearchParams({
              symbol,
              closed_daily_bars_only: 'true',
            })}`,
            { method: 'POST' },
          )
          collected.push(...results)
        } catch (cause) {
          collected.push({
            symbol,
            status: 'error',
            message: cause instanceof Error ? cause.message : '同步失败',
          })
        }
        applySyncResults([...collected], syncWindow)
      }
      const failedCount = collected.filter((result) => result.status === 'error' || result.status === 'no_data').length
      const warningCount = collected.filter((result) =>
        result.status === 'partial'
        || result.status === 'error'
        || result.market_index_sync?.status === 'error',
      ).length
      setNotice(
        warningCount > 0
          ? `批量同步完成，共 ${collected.length} 只股票，${warningCount} 只有补充数据警告${failedCount > 0 ? `（${failedCount} 只失败）` : ''}`
          : `批量同步完成，共 ${collected.length} 只股票`,
      )
      // 批量同步涉及多只股票，需整体刷新扫描结果，否则只有当前选中股会更新
      await loadScanResults()
      setApiOnline(true)
      return true
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '批量同步失败')
      return false
    } finally {
      setBusy(null)
    }
  }

  async function runBacktest() {
    if (!selectedSymbol) {
      setError('请先选择或添加一只股票')
      return
    }
    if (backtestStrategy === 'score_threshold') {
      const entryThreshold = Number(entryScoreThreshold)
      const exitThreshold = Number(exitScoreThreshold)
      if (!entryScoreThreshold.trim() || !Number.isInteger(entryThreshold) || entryThreshold < 0 || entryThreshold > 100) {
        setError('买入评分阈值必须是0到100之间的整数')
        return
      }
      if (!exitScoreThreshold.trim() || !Number.isInteger(exitThreshold) || exitThreshold < 0 || exitThreshold > 100) {
        setError('卖出评分阈值必须是0到100之间的整数')
        return
      }
      if (exitThreshold >= entryThreshold) {
        setError('卖出评分阈值必须低于买入评分阈值')
        return
      }
    }
    setBusy('backtest')
    setError('')
    setNotice('')
    setBacktestResult(null)
    setMtfAdvice(null)
    try {
      if (backtestStrategy === 'ashare_mtf') {
        const params = new URLSearchParams({
          symbol: selectedSymbol,
          initial_capital: initialCapital,
        })
        const result = await request<MtfAdvice>(`/api/strategy/ashare-mtf?${params}`)
        setMtfAdvice(result)
        setNotice(
          `多周期分析完成：${result.title}；分钟线为按需获取，板块及公告风险仍需人工核验。`,
        )
        return
      }
      const params = new URLSearchParams({
        symbol: selectedSymbol,
        strategy: backtestStrategy,
        initial_capital: initialCapital,
        cost_rate: costRate,
        entry_score_threshold: entryScoreThreshold,
        exit_score_threshold: exitScoreThreshold,
      })
      setBacktestResult(await request<BacktestResult>(`/api/backtest?${params}`))
      setNotice('回测完成')
    } catch (cause) {
      setBacktestResult(null)
      setMtfAdvice(null)
      setError(cause instanceof Error ? cause.message : '回测失败')
    } finally {
      setBusy(null)
    }
  }

  async function analyzeOverviewStrategy() {
    if (!selectedSymbol) {
      setError('请先选择或添加一只股票')
      return
    }
    setBusy('overview-analysis')
    setError('')
    setNotice('')
    try {
      const syncWindow = closedDailyEndDateKey()
      let syncResult = closedDailySyncs.current.get(selectedSymbol)?.window === syncWindow
        ? closedDailySyncs.current.get(selectedSymbol)?.result
        : undefined
      if (!syncResult) {
        const syncParams = new URLSearchParams({
          symbol: selectedSymbol,
          closed_daily_bars_only: 'true',
        })
        const syncResults = await request<SyncResult[]>(`/api/data/sync?${syncParams}`, { method: 'POST' })
        syncResult = syncResults.find((item) => item.symbol === selectedSymbol)
        if (!syncResult || syncResult.status === 'error' || syncResult.status === 'no_data' || !syncResult.latest_date) {
          throw new Error(syncResult?.message ?? '未能获取最新已收盘日线，无法生成今日操作参考')
        }
        if (syncResult.market_index_sync?.status !== 'error') {
          closedDailySyncs.current.set(selectedSymbol, {
            window: syncResult.requested_end_date ?? syncWindow,
            result: syncResult,
          })
        }
        setSyncResults(syncResults)
      }
      if (!syncResult.latest_date) {
        throw new Error('同步结果缺少最新行情日期，无法生成今日操作参考')
      }

      if (overviewStrategy === 'ashare_mtf') {
        const params = new URLSearchParams({
          symbol: selectedSymbol,
          initial_capital: initialCapital,
        })
        const result = await request<MtfAdvice>(`/api/strategy/ashare-mtf?${params}`)
        setOverviewMtfAdvice(result)
        if (!saveStoredResult(overviewMtfAdviceStorageKey, 'overview MTF advice', result)) {
          setError('分析结果已显示，但未能保存到本地；刷新页面后可能无法恢复')
        }
        const sourceLabel = dataSourceLabel(syncResult.data_source)
        setNotice(
          `分析完成：日线已更新至${syncResult.latest_date}（${sourceLabel}）；${result.title}。`
          + '板块及公告风险仍需人工核验。',
        )
        return
      }

      const params = new URLSearchParams({
        symbol: selectedSymbol,
        strategy: overviewStrategy,
        initial_capital: initialCapital,
        cost_rate: costRate,
        entry_score_threshold: entryScoreThreshold,
        exit_score_threshold: exitScoreThreshold,
      })
      const result = await request<BacktestResult>(`/api/backtest?${params}`)
      setOverviewAnalysis(result)
      if (!saveStoredResult(overviewAnalysisStorageKey, 'overview analysis result', result)) {
        setError('分析结果已显示，但未能保存到本地；刷新页面后可能无法恢复')
      }
      const signalCount = result.chart_data?.filter((point) => point.buy || point.sell).length ?? 0
      const adviceTitle = result.today_advice?.title
      const sourceLabel = dataSourceLabel(syncResult.data_source)
      const indexWarning = syncResult.market_index_sync?.status === 'error'
        ? '；上证综指数据不可用，已暂停新买入'
        : ''
      setNotice(`分析完成：行情已更新至${syncResult.latest_date}（${sourceLabel}），${selectedSymbol} 找到 ${signalCount} 个实际成交买卖点${adviceTitle ? `；今日策略参考：${adviceTitle}` : ''}${indexWarning}`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '策略分析失败')
    } finally {
      setBusy(null)
    }
  }

  async function recommendBacktestConditions() {
    if (!selectedSymbol) {
      setError('请先选择或添加一只股票')
      return
    }
    setBusy('backtest-recommend')
    setError('')
    setNotice('')
    try {
      const params = new URLSearchParams({
        symbol: selectedSymbol,
        initial_capital: initialCapital,
        cost_rate: costRate,
      })
      const recommendation = await request<BacktestRecommendation>(`/api/backtest/recommend?${params}`)
      setEntryScoreThreshold(String(recommendation.entry_score_threshold))
      setExitScoreThreshold(String(recommendation.exit_score_threshold))
      setBacktestResult(recommendation.backtest)
      const totalProfit = recommendation.backtest.ending_equity - recommendation.backtest.initial_capital
      const profitLabel = `${totalProfit >= 0 ? '+' : '-'}${formatMoney(Math.abs(totalProfit))}`
      setNotice(`未进行历史区间最优阈值搜索，已应用保守固定条件：买入总分≥${recommendation.entry_score_threshold}、卖出总分<${recommendation.exit_score_threshold}，当前区间回测总收益${profitLabel}（${formatNumber(recommendation.backtest.total_return_pct)}%）。请用独立样本外或Walk-forward验证，不代表未来收益。`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '回测条件推荐失败')
    } finally {
      setBusy(null)
    }
  }

  async function exportBacktest() {
    if (!backtestResult) return
    setBusy('backtest-export')
    setError('')
    setNotice('')
    try {
      const response = await fetch('/api/backtest/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(backtestResult),
      })
      if (!response.ok) {
        const data: unknown = await response.json().catch(() => null)
        const body = typeof data === 'object' && data !== null ? data as Record<string, unknown> : null
        const detail = body?.detail
        const message = typeof detail === 'string'
          ? detail
          : detail
            ? JSON.stringify(detail)
            : `导出失败（HTTP ${response.status}）`
        throw new Error(message)
      }

      const fileUrl = URL.createObjectURL(await response.blob())
      const link = document.createElement('a')
      link.href = fileUrl
      const stockName = (backtestResult.stock_name ?? '')
        .replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_')
        .trim()
        .replace(/[. ]+$/g, '') || '未知股票'
      link.download = `backtest-${backtestResult.symbol}-${stockName}-${backtestResult.start_date}-${backtestResult.end_date}.xlsx`
      document.body.append(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(fileUrl), 1000)
      setNotice('回测结果已导出为 Excel')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '回测结果导出失败')
    } finally {
      setBusy(null)
    }
  }

  function resetStockForm() {
    setEditingSymbol(null)
    setNewSymbol('')
    setNewName('')
    setNewGroup('watchlist')
    setNewQuantity('0')
    setNewCostPrice('')
  }

  function editStock(stock: Stock) {
    setEditingSymbol(stock.symbol)
    setNewSymbol(stock.symbol)
    setNewName(stock.name ?? '')
    setNewGroup(stock.group)
    setNewQuantity(String(stock.quantity))
    setNewCostPrice(stock.cost_price === null ? '' : String(stock.cost_price))
    setError('')
    setNotice('')
  }

  async function fetchStockName() {
    const symbol = editingSymbol ?? newSymbol
    if (!/^\d{6}$/.test(symbol)) {
      setError('请先输入6位股票代码')
      return
    }
    setNameBusy(true)
    setError('')
    try {
      const result = await request<{ symbol: string; name: string }>(`/api/stocks/name?symbol=${symbol}`)
      setNewName(result.name)
      setNotice(`已获取 ${result.symbol} 的股票名称：${result.name}`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '获取股票名称失败')
    } finally {
      setNameBusy(false)
    }
  }

  async function saveStock(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const symbol = editingSymbol ?? newSymbol
    const quantity = Number(newQuantity)
    const costPrice = newCostPrice.trim() ? Number(newCostPrice) : null
    if (!/^\d{6}$/.test(symbol)) {
      setError('请输入6位股票代码')
      return
    }
    if (!Number.isInteger(quantity) || quantity < 0) {
      setError('持仓数量必须是非负整数')
      return
    }
    if (costPrice !== null && (!Number.isFinite(costPrice) || costPrice <= 0)) {
      setError('成本价必须大于0')
      return
    }
    const isEditing = editingSymbol !== null
    setBusy('save-stock')
    setError('')
    setNotice('')
    try {
      const stock = await request<Stock>('/api/stocks', {
        method: 'POST',
        body: JSON.stringify({
          symbol,
          name: newName.trim() || null,
          group: newGroup,
          quantity,
          cost_price: costPrice,
        }),
      })
      setStocks((current) => [...current.filter((item) => item.symbol !== stock.symbol), stock].sort((a, b) => a.symbol.localeCompare(b.symbol)))
      setSelectedSymbol(stock.symbol)
      setScanResults((current) => current.map((item) => item.symbol === stock.symbol ? { ...item, name: stock.name } : item))
      resetStockForm()
      setNotice(isEditing ? `${stock.symbol} 信息已更新` : `${stock.symbol} 已加入股票列表；同步行情后即可扫描和回测`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : isEditing ? '保存股票修改失败' : '添加股票失败')
    } finally {
      setBusy(null)
    }
  }

  async function deleteStock(stock: Stock) {
    const confirmed = window.confirm(`确定删除 ${stock.symbol} ${stock.name ?? ''}？它将从当前列表移除，但本地历史行情会保留。`)
    if (!confirmed) return

    setBusy('delete-stock')
    setError('')
    setNotice('')
    try {
      await request<{ status: string; symbol: string }>(`/api/stocks/${encodeURIComponent(stock.symbol)}`, {
        method: 'DELETE',
      })
      const remainingStocks = stocks.filter((item) => item.symbol !== stock.symbol)
      setStocks(remainingStocks)
      setScanResults((current) => current.filter((item) => item.symbol !== stock.symbol))
      if (selectedSymbol === stock.symbol) {
        setSelectedSymbol(remainingStocks[0]?.symbol ?? '')
        setBacktestResult(null)
      }
      if (editingSymbol === stock.symbol) resetStockForm()
      setNotice(`${stock.symbol} 已从列表删除；历史行情数据已保留`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '删除股票失败')
    } finally {
      setBusy(null)
    }
  }

  async function refreshPage() {
    setBusy('refresh')
    setError('')
    setNotice('')
    try {
      const items = await request<Stock[]>('/api/stocks')
      setStocks(items)
      if (items.length > 0 && !items.some((stock) => stock.symbol === selectedSymbol)) {
        setSelectedSymbol(items[0].symbol)
      }
      await loadScanResults()
      await request('/health')
      setApiOnline(true)
      setNotice(`已刷新 ${items.length} 只自选股`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '刷新失败')
      setApiOnline(false)
    } finally {
      setBusy(null)
    }
  }

  const navItems: { id: View; label: string; icon: string }[] = [
    { id: 'overview', label: '总览', icon: 'grid' },
    { id: 'scan', label: '策略扫描', icon: 'scan' },
    { id: 'strategy-pool', label: '股票池筛选', icon: 'chart' },
    { id: 'industry-rotation', label: '行业轮动', icon: 'chart' },
    { id: 'market-review', label: '大盘复盘', icon: 'chart' },
    { id: 'board-stocks', label: '板块选股', icon: 'scan' },
    { id: 'backtest', label: '历史回测', icon: 'chart' },
    { id: 'long-term', label: '中长期K线策略', icon: 'chart' },
    { id: 'bias-strategy', label: '乖离率策略', icon: 'chart' },
    { id: 'right-side', label: '右侧交易', icon: 'chart' },
    { id: 'left-side', label: '左侧交易', icon: 'chart' },
    { id: 'stock-agent', label: 'AI 个股分析', icon: 'ai' },
    { id: 'portfolio-diagnosis', label: '持仓诊断', icon: 'chart' },
    { id: 'stocks', label: '股票管理', icon: 'stocks' },
  ]

  const pageTitles: Record<View, { eyebrow: string; title: string; description: string }> = {
    overview: { eyebrow: '研究工作台', title: '量化研究总览', description: '观察策略信号、评分结构与最近执行结果。' },
    scan: { eyebrow: '信号发现', title: '策略扫描', description: '按当前规则查看自选股评分、形态提示和因子贡献。' },
    'strategy-pool': { eyebrow: '策略筛选', title: '管理股票池策略筛选', description: '将买卖策略应用于当前管理的股票，依据本地已缓存日线查看操作信号。' },
    'industry-rotation': { eyebrow: '行业复盘', title: '行业板块轮动与资金流向', description: '对照即时及 3/5/10/20 日行业涨跌和净流向，观察行业强弱与资金变化。' },
    'market-review': { eyebrow: '跨市场观察', title: 'A股大盘复盘报告', description: '对照前一美股交易时段与最新完成的A股交易日，查看主要指数表现和方向关系。' },
    'board-stocks': { eyebrow: '板块选股', title: '行业板块高分股', description: '选择行业板块，排除ST和退市股票，在线筛选评分大于80的前10只，并自动加入股票管理列表。' },
    backtest: { eyebrow: '策略验证', title: '历史回测', description: '在已有日线数据上评估策略表现与逐笔交易。' },
    'long-term': { eyebrow: '中长期研究 · 形态研究', title: '中长期趋势 · K线形态口诀', description: '一页两套研究：月/周/日趋势与已确认 Pivot 的六因子评分，以及单/双/三根K线组合与经典形态口诀；两套结果各自独立保存，随时切换查看。' },
    'bias-strategy': { eyebrow: '乖离率研究', title: 'BIAS 乖离率策略', description: '分别分析负乖离超跌、上涨趋势回踩与底背离信号，展示BIAS综合评分和明确标注假设的单标的日线回测。' },
    'right-side': { eyebrow: '右侧交易', title: '右侧突破后缩量回踩策略', description: '先确认放量上穿 MA20 的右侧突破，再跟踪 1~5 日缩量回踩与止跌K线，按 60% + 40% 分批建仓，配合硬止损、保本与跌破 MA20 趋势止盈。' },
    'left-side': { eyebrow: '左侧交易', title: '左侧超跌共振与金字塔建仓策略', description: '在超跌共振（跌破布林下轨或 BIAS ≤ -8%、RSI6 与 J 双超卖、量能萎缩）时分 30% / 40% / 30% 金字塔建仓，反弹触及 MA20 减半、上轨或盈利 15% 清仓，并用 8% 硬止损与时间止损保底。' },
    'stock-agent': { eyebrow: '智能研究', title: 'AI 个股分析 Agent', description: '结合本地行情、BIAS乖离率三类信号与综合评分、量比与换手率解读、六因子评分、中长期与K线形态结果，以及多周期共振交易（日线 + 60分钟）条件检查，由智谱 GLM-4-Flash（免费）归纳。' },
    'portfolio-diagnosis': { eyebrow: '持仓风控', title: '持仓股诊断', description: '汇总全部持仓的评分、趋势、形态与既存策略信号，可选生成 AI 组合解读。' },
    stocks: { eyebrow: '标的管理', title: '股票列表', description: '管理扫描范围，并为标的同步历史行情数据。' },
  }

  const title = pageTitles[view]

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">Q</div>
          <div>
            <div className="brand-name">QuantPilot</div>
            <div className="brand-caption">RESEARCH TERMINAL</div>
          </div>
        </div>

        <div className="nav-caption">工作区</div>
        <nav className="main-nav" aria-label="主导航">
          {navItems.map((item) => (
            <button key={item.id} aria-label={item.label} className={`nav-item ${view === item.id ? 'active' : ''}`} onClick={() => setView(item.id)}>
              <Icon name={item.icon} />
              <span>{item.label}</span>
              {item.id === 'stocks' && <span className="nav-count">{stocks.length}</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-card-top">
              <span className={`status-dot ${apiOnline ? 'online' : apiOnline === false ? 'offline' : ''}`} />
              <span>后端 API</span>
              <strong>{apiOnline === null ? '检查中' : apiOnline ? '已连接' : '未连接'}</strong>
            </div>
            <p>{apiOnline ? 'FastAPI 服务运行正常' : apiOnline === false ? '请启动后端服务' : '正在连接本地服务'}</p>
          </div>
          <div className="sidebar-footer">
            <span className="footer-dot" />
            <span>仅用于研究，不构成投资建议</span>
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumbs"><span>QUANTPILOT</span><span className="crumb-separator">/</span><strong>{title.eyebrow}</strong></div>
          <div className="topbar-actions">
            <SymbolPicker stocks={stocks} value={selectedSymbol} onChange={setSelectedSymbol} />
            <button className="icon-button" onClick={() => void refreshPage()} title="刷新数据" aria-label="刷新数据" disabled={busy !== null}><Icon name="refresh" /></button>
            <button className="button button-primary button-small" onClick={() => void syncData()} disabled={busy !== null || stocks.length === 0 || !selectedSymbol}>
              <Icon name="sync" />{busy === 'sync' ? '同步中…' : '同步当前股'}
            </button>
          </div>
        </header>

        <main className="content">
          <section className="page-heading">
            <div>
              <div className="eyebrow">{title.eyebrow}</div>
              <h1>{title.title}</h1>
              <p>{title.description}</p>
            </div>
            <div className="heading-date">
              <span className="live-dot" />
              <span>本地研究环境</span>
              <span className="heading-divider" />
              <span>{pageDate}</span>
            </div>
          </section>

          {error && <div className="notice notice-error" role="alert"><strong>操作未完成</strong><span>{error}</span><button onClick={() => setError('')} aria-label="关闭错误">×</button></div>}
          {notice && <div className="notice notice-success" role="status"><strong>已完成</strong><span>{notice}</span><button onClick={() => setNotice('')} aria-label="关闭提示">×</button></div>}

          {view === 'overview' && (
            <>
              <section className="hero-panel">
                <div className="hero-copy">
                  <div className="hero-kicker"><span className="sparkle">✦</span> RULE-BASED MARKET RESEARCH</div>
                  <h2>把策略结果，<br /><span>看得更清楚。</span></h2>
                  <p>从因子评分到交易回测，在一个工作台里检查每条信号的依据与表现。</p>
                  <div className="hero-actions">
                    <button className="button button-light" onClick={() => setView('scan')}><Icon name="scan" />查看策略扫描<Icon name="arrow" /></button>
                    <button className="button button-ghost" onClick={() => setView('backtest')}>运行历史回测</button>
                  </div>
                </div>
                <div className="hero-visual" aria-hidden="true">
                  <div className="orbit orbit-one" /><div className="orbit orbit-two" />
                  <div className="hero-orb"><span>QP</span><i /></div>
                  <div className="floating-chip chip-one"><span className="chip-line green" />近5日涨跌 <b>{recentReturn === undefined || recentReturn === null ? '待扫描' : `${recentReturn > 0 ? '+' : ''}${formatNumber(recentReturn)}%`}</b></div>
                  <div className="floating-chip chip-two"><span className="chip-line violet" />评分覆盖 <b>{selectedScan?.available_factors_weight_pct === undefined ? '待扫描' : `${formatNumber(selectedScan.available_factors_weight_pct, 0)}%`}</b></div>
                  <div className="sparkline"><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /></div>
                </div>
                <div className="hero-index">01 <span>/ 04</span></div>
              </section>

              <section className="stats-grid">
                <StatCard label="自选标的" value={String(stocks.length).padStart(2, '0')} detail="已纳入研究列表" icon="stocks" tone="blue" />
                <StatCard label="有效扫描" value={String(successfulScans.length).padStart(2, '0')} detail="满足最低历史数据要求" icon="scan" tone="green" />
                <StatCard label="当前最高评分" value={topScan ? formatNumber(topScan.total_score) : '—'} detail={topScan ? `${topScan.symbol} · ${topScan.name ?? '未命名'}` : '运行扫描后显示'} icon="chart" tone="violet" />
                <StatCard label="接口状态" value={apiOnline ? '在线' : apiOnline === false ? '离线' : '…'} detail={apiOnline ? '后端连接正常' : '检查 FastAPI 服务'} icon="sync" tone={apiOnline ? 'green' : 'amber'} />
              </section>

              <OverviewStrategyAnalysis
                symbol={selectedSymbol}
                stockName={selectedStock?.name ?? null}
                strategy={overviewStrategy}
                result={overviewAnalysis?.symbol === selectedSymbol && overviewAnalysis.strategy === overviewStrategy ? overviewAnalysis : null}
                mtfAdvice={overviewMtfAdvice?.symbol === selectedSymbol && overviewStrategy === 'ashare_mtf' ? overviewMtfAdvice : null}
                busy={busy === 'overview-analysis'}
                disabled={busy !== null || !selectedSymbol}
                onStrategyChange={(strategy) => {
                  setOverviewStrategy(strategy)
                  try {
                    window.localStorage.setItem(overviewStrategyStorageKey, strategy)
                  } catch (error) {
                    console.error('Unable to save the overview analysis strategy.', error)
                  }
                  setOverviewAnalysis(null)
                  setOverviewMtfAdvice(null)
                }}
                onAnalyze={() => void analyzeOverviewStrategy()}
              />

              <section className="content-grid">
                <ScanTable results={scanResults} selectedSymbol={selectedSymbol} onSelect={setSelectedSymbol} onViewAll={() => setView('scan')} limit={20} onBatchSync={syncBatch} batchBusy={busy === 'sync-batch'} />
                <FactorPanel result={selectedScan} stock={selectedStock} />
              </section>
              <SyncSummary results={syncResults} />
            </>
          )}

          {view === 'scan' && (
            <>
              <section className="toolbar-panel">
                <div className="toolbar-intro"><span className="toolbar-icon"><Icon name="scan" /></span><div><strong>规则评分扫描</strong><p>组合趋势、量价、筹码与资金流等因子。</p></div></div>
                <button className="button button-primary" onClick={() => void runScan()} disabled={busy !== null}><Icon name="refresh" />{busy === 'scan' ? '扫描中…' : '刷新扫描'}</button>
              </section>
              <section className="content-grid scan-layout">
                <ScanTable results={scanResults} selectedSymbol={selectedSymbol} onSelect={setSelectedSymbol} onViewAll={() => undefined} expanded onBatchSync={syncBatch} batchBusy={busy === 'sync-batch'} />
                <FactorPanel result={selectedScan} stock={selectedStock} />
              </section>
              <SyncSummary results={syncResults} />
            </>
          )}

          {view === 'strategy-pool' && (
            <StrategyPoolView
              result={strategyPoolResult}
              strategy={poolStrategy}
              entryScoreThreshold={poolEntryScoreThreshold}
              exitScoreThreshold={poolExitScoreThreshold}
              managedStockCount={stocks.length}
              busy={busy === 'strategy-pool'}
              onStrategyChange={(strategy) => {
                setPoolStrategy(strategy)
              }}
              onEntryScoreThresholdChange={setPoolEntryScoreThreshold}
              onExitScoreThresholdChange={setPoolExitScoreThreshold}
              onRun={() => void runStrategyPool()}
              onSelectStock={setSelectedSymbol}
            />
          )}

          {view === 'industry-rotation' && (
            <IndustryRotationReview
              result={industryRotationResult}
              busy={busy === 'industry-rotation'}
              exportBusy={busy === 'industry-rotation-export'}
              onRun={() => void runIndustryRotationReview()}
              onExport={() => void exportIndustryRotationReview()}
            />
          )}

          {view === 'market-review' && (
            <MarketReviewView
              result={marketReviewResult}
              busy={busy === 'market-review'}
              onRun={() => void runMarketReview()}
            />
          )}

          {view === 'board-stocks' && (
            <BoardStocksRanking
              result={boardRankingResult}
              busy={busy === 'board-stocks'}
              onRun={(board) => void runBoardRanking(board)}
            />
          )}

          {view === 'backtest' && (
            <BacktestView
              result={backtestResult}
              mtfAdvice={mtfAdvice}
              symbol={selectedSymbol}
              strategy={backtestStrategy}
              capital={initialCapital}
              costRate={costRate}
              entryScoreThreshold={entryScoreThreshold}
              exitScoreThreshold={exitScoreThreshold}
              busy={busy === 'backtest'}
              recommendationBusy={busy === 'backtest-recommend'}
              exportBusy={busy === 'backtest-export'}
              onCapitalChange={setInitialCapital}
              onStrategyChange={(strategy) => {
                setBacktestStrategy(strategy)
                setBacktestResult(null)
                setMtfAdvice(null)
              }}
              onCostRateChange={setCostRate}
              onEntryScoreThresholdChange={setEntryScoreThreshold}
              onExitScoreThresholdChange={setExitScoreThreshold}
              onRecommend={recommendBacktestConditions}
              onExport={exportBacktest}
              onRun={() => void runBacktest()}
            />
          )}

          {view === 'long-term' && (
            <LongTermView symbol={selectedSymbol} stockName={selectedStock?.name ?? null} stockNames={stockNameMap} />
          )}

          {view === 'bias-strategy' && (
            <BiasStrategyView key={selectedSymbol} symbol={selectedSymbol} stockName={selectedStock?.name ?? null} />
          )}

          {view === 'right-side' && (
            <RightSideView symbol={selectedSymbol} stockName={selectedStock?.name ?? null} />
          )}

          {view === 'left-side' && (
            <LeftSideView symbol={selectedSymbol} stockName={selectedStock?.name ?? null} />
          )}

          {view === 'stock-agent' && (
            <StockAgentView symbol={selectedSymbol} stockName={selectedStock?.name ?? null} />
          )}

          {view === 'portfolio-diagnosis' && <PortfolioDiagnosisView />}

          {view === 'stocks' && (
            <section className="content-grid stock-layout">
              <div className="panel stock-panel">
                <PanelHeading
                  title="自选标的"
                  subtitle={stockGroupFilter === 'all' ? `${stocks.length} 只股票 · 可用于扫描与回测` : `筛选出 ${sortedStocks.length} / ${stocks.length} 只 · 可用于扫描与回测`}
                  action={(
                    <div className="stock-group-tabs" role="tablist" aria-label="按分组筛选">
                      <button type="button" className={stockGroupFilter === 'all' ? 'selected' : ''} onClick={() => setStockGroupFilter('all')}>全部</button>
                      <button type="button" className={stockGroupFilter === 'holding' ? 'selected' : ''} onClick={() => setStockGroupFilter('holding')}>持仓股</button>
                      <button type="button" className={stockGroupFilter === 'watchlist' ? 'selected' : ''} onClick={() => setStockGroupFilter('watchlist')}>自选股</button>
                    </div>
                  )}
                />
                <div className="table-scroll">
                  <table className="data-table stock-table">
                    <thead><tr>
                      <th>代码 / 名称</th>
                      <th aria-sort={stockScoreSort === 'asc' ? 'ascending' : stockScoreSort === 'desc' ? 'descending' : 'none'}>
                        <button
                          className="score-sort-button"
                          type="button"
                          onClick={() => setStockScoreSort((current) => current === 'desc' ? 'asc' : 'desc')}
                        >
                          评分
                          <span aria-hidden="true">{stockScoreSort === 'asc' ? '↑' : stockScoreSort === 'desc' ? '↓' : '↕'}</span>
                        </button>
                      </th>
                      <th>分组</th><th>覆盖率</th><th>持仓数量</th><th>成本价</th><th>操作</th>
                    </tr></thead>
                    <tbody>
                      {sortedStocks.map((stock) => {
                        const stockScan = scanResults.find((result) => result.symbol === stock.symbol)
                        return (
                          <tr key={stock.symbol} className={stock.symbol === selectedSymbol ? 'row-selected' : ''}>
                            <td><button className="stock-link" onClick={() => setSelectedSymbol(stock.symbol)}><strong>{stock.symbol}</strong><span>{stock.name ?? '—'}</span></button></td>
                            <td>{stockScan?.status === 'ok' && typeof stockScan.total_score === 'number' ? <ScoreBadge score={stockScan.total_score} /> : <span className="stock-score-empty">—</span>}</td>
                            <td><span className="group-pill">{stock.group === 'holding' ? '持仓' : '自选'}</span></td>
                            <td>{stockScan?.status === 'ok' ? <span className={`coverage ${stockScan.available_factors_weight_pct === 100 ? 'full' : ''}`}>{stockScan.available_factors_weight_pct === undefined ? '—' : `${formatNumber(stockScan.available_factors_weight_pct, 0)}%`}</span> : <span className="muted">—</span>}</td>
                            <td>{formatNumber(stock.quantity, 0)}</td>
                            <td>{formatMoney(stock.cost_price)}</td>
                            <td>
                              <div className="stock-actions">
                                <button className="text-button" onClick={() => editStock(stock)} disabled={busy !== null}>编辑</button>
                                <button className="text-button text-button-danger" onClick={() => void deleteStock(stock)} disabled={busy !== null}>删除</button>
                              </div>
                            </td>
                          </tr>
                        )
                      })}
                      {stocks.length === 0 && <tr><td colSpan={6}><EmptyState title="还没有股票" detail="添加标的后即可同步行情、扫描和回测。" /></td></tr>}
                      {stocks.length > 0 && sortedStocks.length === 0 && <tr><td colSpan={6}><EmptyState title="没有符合分组筛选的股票" detail="切换到全部或其它分组查看。" /></td></tr>}
                    </tbody>
                  </table>
                </div>
              </div>
              <div className="panel add-stock-panel">
                <PanelHeading
                  title={editingSymbol ? '编辑股票' : '添加股票'}
                  subtitle={editingSymbol ? '修改名称、分组和持仓信息' : '输入6位A股代码加入研究列表'}
                  action={editingSymbol && <button className="button button-ghost button-small" type="button" onClick={resetStockForm}>取消编辑</button>}
                />
                <form className="stock-form" onSubmit={(event) => void saveStock(event)}>
                  <label>股票代码<input value={newSymbol} onChange={(event) => setNewSymbol(event.target.value.replace(/\D/g, '').slice(0, 6))} inputMode="numeric" placeholder="例如 300043" readOnly={editingSymbol !== null} /></label>
                  <label>股票名称 <span className="optional">选填</span>
                    <span className="stock-name-row">
                      <input value={newName} onChange={(event) => setNewName(event.target.value)} placeholder={editingSymbol ? '留空保持当前名称' : '例如 星辉娱乐'} />
                      <button
                        className="button button-ghost button-small"
                        type="button"
                        onClick={() => void fetchStockName()}
                        disabled={nameBusy || (editingSymbol ?? newSymbol).length !== 6}
                        title="按股票代码获取名称"
                      >
                        {nameBusy ? '获取中…' : '获取名称'}
                      </button>
                    </span>
                  </label>
                  <label>分组<select value={newGroup} onChange={(event) => setNewGroup(event.target.value)}><option value="watchlist">自选股</option><option value="holding">持仓股</option></select></label>
                  <label>持仓数量<input type="number" min="0" step="1" value={newQuantity} onChange={(event) => setNewQuantity(event.target.value)} /></label>
                  <label>成本价 <span className="optional">选填</span><input type="number" min="0.0001" step="0.01" value={newCostPrice} onChange={(event) => setNewCostPrice(event.target.value)} placeholder="例如 20.40" /></label>
                  <button className="button button-primary button-full" type="submit" disabled={busy !== null}>
                    <Icon name={editingSymbol ? 'refresh' : 'plus'} />
                    {busy === 'save-stock' ? '保存中…' : editingSymbol ? '保存修改' : '加入研究列表'}
                  </button>
                  <p className="form-hint">{editingSymbol ? '股票代码不可修改；名称留空时保持当前值。删除只会从当前列表移除股票，历史行情保留。' : '添加后还需同步日线数据，扫描和回测才有可用结果。'}</p>
                </form>
              </div>
            </section>
          )}

          <footer className="page-footer"><span>QuantPilot AI · 研究与决策辅助工具，不构成投资建议</span><span>数据来自第三方接口，使用前请核验</span></footer>
        </main>
      </div>
    </div>
  )
}

function IndustryRotationReview({ result, busy, exportBusy, onRun, onExport }: {
  result: IndustryRotationResult | null
  busy: boolean
  exportBusy: boolean
  onRun: () => void
  onExport: () => void
}) {
  const [period, setPeriod] = useState<RotationPeriod>('3d')
  const [sortBy, setSortBy] = useState<'net_inflow_yi' | 'pct_change'>('net_inflow_yi')
  const [sortDirection, setSortDirection] = useState<'desc' | 'asc'>('desc')
  const [flowFilter, setFlowFilter] = useState('all')
  const [rotationFilter, setRotationFilter] = useState('all')
  const [keyword, setKeyword] = useState('')
  const [startupOnly, setStartupOnly] = useState(false)
  const periodStatus = result?.period_status[period]
  const flowOptions = useMemo(() => {
    if (!result) return []
    const present = new Set(result.industries.map((industry) => industry.flow_signal))
    return ['持续净流入', '短期净流入', '近期净流出', '多周期净流出', '数据不足'].filter((signal) => present.has(signal))
  }, [result])
  const rotationOptions = useMemo(() => {
    if (!result) return []
    const present = new Set(result.industries.map((industry) => industry.rotation_signal))
    return ['多周期偏强', '短期转强', '短期转弱', '多周期偏弱', '数据不足'].filter((signal) => present.has(signal))
  }, [result])
  const activeFlowFilter = flowFilter === 'all' || flowOptions.includes(flowFilter) ? flowFilter : 'all'
  const activeRotationFilter = rotationFilter === 'all' || rotationOptions.includes(rotationFilter) ? rotationFilter : 'all'
  const normalizedKeyword = keyword.trim().toLowerCase()
  const rows = useMemo(() => {
    if (!result) return []
    const filtered = result.industries.filter((industry) => (
      (!normalizedKeyword || industry.industry.toLowerCase().includes(normalizedKeyword))
      && (!startupOnly || industry.startup)
      && (activeFlowFilter === 'all' || industry.flow_signal === activeFlowFilter)
      && (activeRotationFilter === 'all' || industry.rotation_signal === activeRotationFilter)
    ))
    return [...filtered].sort((left, right) => {
      const leftValue = left.periods[period]?.[sortBy]
      const rightValue = right.periods[period]?.[sortBy]
      if (leftValue === null || leftValue === undefined) {
        return rightValue === null || rightValue === undefined ? left.industry.localeCompare(right.industry) : 1
      }
      if (rightValue === null || rightValue === undefined) return -1
      const diff = sortDirection === 'desc' ? rightValue - leftValue : leftValue - rightValue
      return diff || left.industry.localeCompare(right.industry)
    })
  }, [result, period, sortBy, sortDirection, activeFlowFilter, activeRotationFilter, normalizedKeyword, startupOnly])
  function toggleSort(key: 'net_inflow_yi' | 'pct_change') {
    if (sortBy === key) {
      setSortDirection(sortDirection === 'desc' ? 'asc' : 'desc')
      return
    }
    setSortBy(key)
    setSortDirection('desc')
  }
  function sortArrow(key: 'net_inflow_yi' | 'pct_change') {
    if (sortBy !== key) return ''
    return sortDirection === 'desc' ? ' ↓' : ' ↑'
  }
  const selectedMetrics = (result?.industries ?? []).map((industry) => industry.periods[period]).filter((metrics) => metrics !== undefined)
  const positiveFlowCount = selectedMetrics.filter((metrics) => (metrics.net_inflow_yi ?? 0) > 0).length
  const risingIndustryCount = selectedMetrics.filter((metrics) => (metrics.pct_change ?? 0) > 0).length
  const sustainedFlowCount = result?.industries.filter((industry) => industry.flow_signal === '持续净流入').length ?? 0
  const unavailablePeriods = result?.period_options.filter((option) => !result.period_status[option.key].available) ?? []
  const watchSectors = useMemo(() => {
    if (!result) return []
    return result.industries
      .filter((industry) => (
        (industry.periods['3d']?.pct_change ?? 0) > 0
        && (industry.periods['3d']?.net_inflow_yi ?? 0) > 0
        && (industry.periods['5d']?.pct_change ?? 0) > 0
        && (industry.periods['5d']?.net_inflow_yi ?? 0) > 0
      ))
      .sort((left, right) => (
        (right.periods['5d']?.net_inflow_yi ?? 0)
        - (left.periods['5d']?.net_inflow_yi ?? 0)
      ))
      .slice(0, 5)
  }, [result])
  const startupSectors = useMemo(() => {
    if (!result) return []
    return result.industries
      .filter((industry) => industry.startup)
      .sort((left, right) => (
        (right.periods['1d']?.net_inflow_yi ?? 0)
        - (left.periods['1d']?.net_inflow_yi ?? 0)
      ))
      .slice(0, 6)
  }, [result])

  return (
    <>
      <section className="toolbar-panel">
        <div className="toolbar-intro"><span className="toolbar-icon violet-bg"><Icon name="chart" /></span><div><strong>行业轮动与资金流向复盘</strong><p>对照即时及多周期行业涨跌与资金净额，观察短中期强弱变化。</p></div></div>
        <div className="rotation-toolbar-actions">
          <button className="button button-ghost" onClick={onExport} disabled={!result || busy || exportBusy}><Icon name="download" />{exportBusy ? '导出中…' : '导出 Excel'}</button>
          <button className="button button-primary" onClick={onRun} disabled={busy || exportBusy}><Icon name="refresh" />{busy ? '获取中…' : '刷新行业复盘'}</button>
        </div>
      </section>

      {result ? (
        <>
          <section className="stats-grid">
            <StatCard label="行业样本" value={String(result.industry_count)} detail={`查询日 ${result.as_of_date} · ${periodStatus?.label ?? ''}`} icon="chart" tone="violet" />
            <StatCard label="净流入行业" value={String(positiveFlowCount)} detail={`${periodStatus?.label ?? ''}净额为正`} icon="stocks" tone="blue" />
            <StatCard label="上涨行业" value={String(risingIndustryCount)} detail={`${periodStatus?.label ?? ''}阶段涨幅为正`} icon="scan" tone="green" />
            <StatCard label="持续净流入" value={String(sustainedFlowCount)} detail="3日和20日净额均为正" icon="sync" tone="amber" />
          </section>
          {unavailablePeriods.length > 0 && (
            <div className="rotation-warning">
              暂不可用周期：{unavailablePeriods.map((option) => `${option.label}（${result.period_status[option.key].error}）`).join('；')}
            </div>
          )}

          <section className="panel rotation-attention-panel">
            <PanelHeading title="刚启动的板块" subtitle="今日涨幅排名前 15、主力净流入为正，且 5 日或 20 日涨幅仍未转正" />
            <div className="rotation-attention-list">
              {startupSectors.map((industry) => (
                <article className="rotation-attention-card" key={`startup-${industry.industry}`}>
                  <strong>{industry.industry}<span className="rotation-startup-badge">刚启动</span></strong>
                  <span>{industry.startup_detail}</span>
                  {industry.leading_stock && (
                    <span>领涨股 {industry.leading_stock} {formatNumber(industry.leading_stock_pct_change)}%</span>
                  )}
                </article>
              ))}
              {startupSectors.length === 0 && (
                <p className="rotation-attention-empty">当前没有符合刚启动条件的行业。</p>
              )}
            </div>
            <div className="table-footnote">“刚启动”是今日强势与前期弱势的组合信号，用于发现刚开始转强的板块，不代表买入建议。</div>
          </section>

          <section className="panel rotation-attention-panel">
            <PanelHeading title="值得关注的板块" subtitle="筛选近 3 日和 5 日涨幅、净流入均为正的行业，按 5 日净流入排序" />
            <div className="rotation-attention-list">
              {watchSectors.map((industry) => (
                <article className="rotation-attention-card" key={industry.industry}>
                  <strong>{industry.industry}</strong>
                  <span>
                    3日涨幅 +{formatNumber(industry.periods['3d']?.pct_change)}%
                    · 净流入 +{formatNumber(industry.periods['3d']?.net_inflow_yi)} 亿
                  </span>
                  <span>
                    5日涨幅 +{formatNumber(industry.periods['5d']?.pct_change)}%
                    · 净流入 +{formatNumber(industry.periods['5d']?.net_inflow_yi)} 亿
                  </span>
                </article>
              ))}
              {watchSectors.length === 0 && (
                <p className="rotation-attention-empty">当前没有同时满足条件的行业。</p>
              )}
            </div>
            <div className="table-footnote">这是基于近期涨幅与资金净流入的观察名单，不代表买入建议。</div>
          </section>

          <section className="panel active-sector-panel">
            <PanelHeading title="多周期行业轮动" subtitle={`${result.data_source} · 净额单位 ${result.flow_unit} · 轮动标签仅描述涨跌与资金变化`} />
            <div className="rotation-controls">
              <div className="rotation-period-tabs" role="tablist" aria-label="复盘周期">
                {result.period_options.map((option) => (
                  <button
                    type="button"
                    className={`rotation-period-tab ${period === option.key ? 'selected' : ''}`}
                    key={option.key}
                    onClick={() => setPeriod(option.key)}
                    aria-pressed={period === option.key}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
              <div className="rotation-filters">
                <label>行业搜索
                  <input
                    type="search"
                    value={keyword}
                    placeholder="输入行业名称"
                    onChange={(event) => setKeyword(event.target.value)}
                  />
                </label>
                <label>资金状态
                  <select value={activeFlowFilter} onChange={(event) => setFlowFilter(event.target.value)}>
                    <option value="all">全部</option>
                    {flowOptions.map((signal) => <option key={signal} value={signal}>{signal}</option>)}
                  </select>
                </label>
                <label>轮动状态
                  <select value={activeRotationFilter} onChange={(event) => setRotationFilter(event.target.value)}>
                    <option value="all">全部</option>
                    {rotationOptions.map((signal) => <option key={signal} value={signal}>{signal}</option>)}
                  </select>
                </label>
                <label className="rotation-startup-toggle">
                  <input type="checkbox" checked={startupOnly} onChange={(event) => setStartupOnly(event.target.checked)} />
                  仅看刚启动
                </label>
              </div>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead><tr><th>排名</th><th>行业</th><th className="sortable" aria-sort={sortBy === 'pct_change' ? (sortDirection === 'desc' ? 'descending' : 'ascending') : 'none'}><button type="button" onClick={() => toggleSort('pct_change')}>阶段涨跌{sortArrow('pct_change')}</button></th><th className="sortable" aria-sort={sortBy === 'net_inflow_yi' ? (sortDirection === 'desc' ? 'descending' : 'ascending') : 'none'}><button type="button" onClick={() => toggleSort('net_inflow_yi')}>主力净额{sortArrow('net_inflow_yi')}</button></th><th>流入 / 流出</th><th>资金状态(3/20日)</th><th>轮动状态(3/20日)</th><th>持续性评估</th><th>领涨股</th></tr></thead>
                <tbody>
                  {rows.map((industry, index) => {
                    const metrics = industry.periods[period]
                    const changeTone = metrics?.pct_change === null || metrics?.pct_change === undefined
                      ? ''
                      : metrics.pct_change >= 0 ? 'text-positive' : 'text-negative'
                    const flowTone = metrics?.net_inflow_yi === null || metrics?.net_inflow_yi === undefined
                      ? ''
                      : metrics.net_inflow_yi >= 0 ? 'text-positive' : 'text-negative'
                    const flowStateTone = industry.flow_signal.endsWith('净流入')
                      ? 'positive'
                      : industry.flow_signal.endsWith('净流出') ? 'negative' : ''
                    return (
                      <tr key={industry.industry}>
                        <td className="date-cell">{index + 1}</td>
                        <td><div className="stock-link"><strong>{industry.industry}{industry.startup && <span className="rotation-startup-badge">刚启动</span>}</strong><span>成分 {formatNumber(industry.company_count, 0)}</span></div></td>
                        <td className={changeTone}>{formatNumber(metrics?.pct_change)}%</td>
                        <td className={flowTone}>{formatNumber(metrics?.net_inflow_yi)} 亿</td>
                        <td><span className="rotation-flow-detail">+{formatNumber(metrics?.inflow_yi)} / -{formatNumber(metrics?.outflow_yi)} 亿</span></td>
                        <td><span className={`rotation-state ${flowStateTone}`}>{industry.flow_signal}</span></td>
                        <td><span className="rotation-state">{industry.rotation_signal}</span></td>
                        <td><span className="rotation-state">{industry.persistence_label ?? '数据不足'}{industry.persistence_score !== null && industry.persistence_score !== undefined ? ` · ${industry.persistence_score > 0 ? '+' : ''}${industry.persistence_score}` : ''}</span></td>
                        <td>{industry.leading_stock ? <div className="stock-link"><strong>{industry.leading_stock}</strong><span className={(industry.leading_stock_pct_change ?? 0) >= 0 ? 'text-positive' : 'text-negative'}>{formatNumber(industry.leading_stock_pct_change)}%</span></div> : '—'}</td>
                      </tr>
                    )
                  })}
                  {rows.length === 0 && <tr><td colSpan={9}><EmptyState title={activeFlowFilter !== 'all' || activeRotationFilter !== 'all' || normalizedKeyword || startupOnly ? '没有符合筛选条件的行业' : '当前周期没有可用行业数据'} detail={activeFlowFilter !== 'all' || activeRotationFilter !== 'all' || normalizedKeyword || startupOnly ? '试试调整行业搜索、刚启动、资金状态或轮动状态筛选。' : (periodStatus?.error ?? '请刷新数据后重试。')} /></td></tr>}
                </tbody>
              </table>
            </div>
            <div className="table-footnote">周期数据是同花顺行业排行的滚动统计快照，并非 BaoStock 行业指数逐日历史；正负方向仅作复盘参考，不构成投资建议。</div>
          </section>
        </>
      ) : (
        <div className="empty-backtest"><div className="empty-chart"><Icon name="chart" /></div><h3>查看行业板块轮动和资金流向</h3><p>刷新后获取即时及 3/5/10/20 日行业涨跌、资金流入流出和净额，并按周期切换排序。</p></div>
      )}
    </>
  )
}

function MarketReviewView({ result, busy, onRun }: {
  result: MarketReviewResult | null
  busy: boolean
  onRun: () => void
}) {
  return (
    <>
      <section className="toolbar-panel">
        <div className="toolbar-intro"><span className="toolbar-icon violet-bg"><Icon name="chart" /></span><div><strong>隔夜美股 × 当日 A 股</strong><p>按最新已完成的A股交易日，匹配此前最近一个美股交易时段。</p></div></div>
        <button className="button button-primary" onClick={onRun} disabled={busy}><Icon name="refresh" />{busy ? '生成中…' : '生成大盘复盘'}</button>
      </section>

      {result ? (
        <>
          <div className="market-review-summary">
            <strong>复盘摘要</strong>
            <p>{result.summary}</p>
            <small>美股交易日 {result.us_session_date} · A股交易日 {result.trade_date}</small>
          </div>

          <section className="stats-grid">
            <StatCard
              label="隔夜美股均值"
              value={result.us_average_pct_change === null ? '—' : `${formatNumber(result.us_average_pct_change)}%`}
              detail={`${result.us_indices.length} / 3 个主要指数可用`}
              icon="chart"
              tone={result.us_average_pct_change !== null && result.us_average_pct_change >= 0 ? 'green' : 'amber'}
            />
            <StatCard
              label="上证综指"
              value={result.a_share_benchmark_pct_change === null ? '—' : `${formatNumber(result.a_share_benchmark_pct_change)}%`}
              detail={`A股交易日 ${result.trade_date}`}
              icon="stocks"
              tone={result.a_share_benchmark_pct_change !== null && result.a_share_benchmark_pct_change >= 0 ? 'green' : 'amber'}
            />
            <StatCard
              label="A股相对美股"
              value={result.relative_change_pct_points === null ? '—' : `${formatNumber(result.relative_change_pct_points)} 个百分点`}
              detail="上证综指涨跌幅减美股主要指数均值"
              icon="scan"
              tone={result.relative_change_pct_points !== null && result.relative_change_pct_points >= 0 ? 'blue' : 'amber'}
            />
            <StatCard
              label="指数覆盖"
              value={`${result.us_indices.length} + ${result.a_share_indices.length}`}
              detail="美股 / A股指数"
              icon="sync"
              tone="violet"
            />
          </section>

          <div className="market-review-grid">
            <section className="panel market-review-panel">
              <PanelHeading title="隔夜美股主要指数" subtitle={`交易日 ${result.us_session_date}`} />
              <div className="market-index-list">
                {result.us_indices.map((index) => (
                  <article className="market-index-card" key={index.symbol}>
                    <div><strong>{index.name}</strong><small>{index.symbol} · {index.data_source}</small></div>
                    <span className={index.pct_change === null ? '' : index.pct_change >= 0 ? 'text-positive' : 'text-negative'}>
                      {index.pct_change === null ? '—' : `${formatNumber(index.pct_change)}%`}
                    </span>
                    <small>收盘 {formatNumber(index.close)}</small>
                  </article>
                ))}
              </div>
            </section>

            <section className="panel market-review-panel">
              <PanelHeading title="A股主要指数表现" subtitle={`交易日 ${result.trade_date}`} />
              <div className="market-index-list">
                {result.a_share_indices.map((index) => (
                  <article className="market-index-card" key={index.symbol}>
                    <div><strong>{index.name}</strong><small>{index.symbol} · {index.data_source}</small></div>
                    <span className={index.pct_change === null ? '' : index.pct_change >= 0 ? 'text-positive' : 'text-negative'}>
                      {index.pct_change === null ? '—' : `${formatNumber(index.pct_change)}%`}
                    </span>
                    <small>收盘 {formatNumber(index.close)}</small>
                  </article>
                ))}
              </div>
            </section>
          </div>

          {result.errors.length > 0 && (
            <div className="rotation-warning">
              部分市场数据不可用：{result.errors.map((error) => `${error.name}（${error.message}）`).join('；')}
            </div>
          )}
          <div className="table-footnote">报告依据指数收盘表现对照，不表示因果关系或个股走势，也不构成投资建议。</div>
        </>
      ) : (
        <div className="empty-backtest"><div className="empty-chart"><Icon name="chart" /></div><h3>生成A股大盘复盘报告</h3><p>对照标普500、纳斯达克、道琼斯与上证综指、深证成指、创业板指、沪深300的最新日线表现。</p></div>
      )}
    </>
  )
}

function BoardStocksRanking({ result, busy, onRun }: {
  result: BoardRankingResult | null
  busy: boolean
  onRun: (board: string) => void
}) {
  const [boards, setBoards] = useState<BoardOption[]>([])
  const [board, setBoard] = useState(() => window.localStorage.getItem(boardSelectionStorageKey) ?? '')
  const [boardsBusy, setBoardsBusy] = useState(false)
  const [boardsError, setBoardsError] = useState('')
  const [boardsWarning, setBoardsWarning] = useState('')

  useEffect(() => {
    let active = true
    setBoardsBusy(true)
    request<BoardOptionList>('/api/board-industries')
      .then((data) => {
        if (!active) return
        setBoards(data.boards)
        setBoardsWarning(data.warning ?? '')
        setBoard((current) => {
          if (current && data.boards.some((item) => item.name === current)) return current
          return data.boards[0]?.name ?? ''
        })
      })
      .catch((cause) => {
        if (active) setBoardsError(cause instanceof Error ? cause.message : '板块列表获取失败')
      })
      .finally(() => {
        if (active) setBoardsBusy(false)
      })
    return () => {
      active = false
    }
  }, [])

  function changeBoard(value: string) {
    setBoard(value)
    window.localStorage.setItem(boardSelectionStorageKey, value)
  }

  const activeBoard = result?.board ?? board

  return (
    <>
      <section className="toolbar-panel">
        <div className="toolbar-intro"><span className="toolbar-icon violet-bg"><Icon name="scan" /></span><div><strong>行业板块高分筛选</strong><p>选择板块后在线获取成分股日线并评分；排除ST及退市股票，评分大于80的前10名自动加入股票管理列表。</p></div></div>
        <div className="topbar-actions">
          <label className="symbol-picker">
            <span>板块</span>
            <select value={board} onChange={(event) => changeBoard(event.target.value)} disabled={boardsBusy || boards.length === 0}>
              {boards.length === 0 && <option value="">{boardsBusy ? '加载板块…' : '暂无板块'}</option>}
              {boards.map((item) => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select>
          </label>
          <button className="button button-primary" onClick={() => onRun(board)} disabled={busy || boardsBusy || !board}><Icon name="refresh" />{busy ? '筛选中…' : '开始筛选'}</button>
        </div>
      </section>

      {boardsError && <div className="notice notice-error" role="alert"><strong>板块列表获取失败</strong><span>{boardsError}</span></div>}
      {!boardsError && boardsWarning && <div className="notice notice-warning" role="status"><strong>备用数据源</strong><span>{boardsWarning}</span></div>}

      {result ? (
        <>
          <section className="stats-grid">
            <StatCard label="板块成分股" value={String(result.candidate_count)} detail={`「${activeBoard || '—'}」已排除ST和退市股票`} icon="stocks" tone="blue" />
            <StatCard label="有效评分" value={String(result.scored_count)} detail={`在线历史不足 ${result.insufficient_history_count} 只`} icon="scan" tone="violet" />
            <StatCard label={`评分大于${result.minimum_score_exclusive}`} value={String(result.qualified_count)} detail={`合计最多返回 ${result.limit} 只`} icon="chart" tone="green" />
            <StatCard label="行情获取失败" value={String(result.error_count)} detail="行情源请求失败或评分异常" icon="sync" tone="amber" />
          </section>

          <section className="panel active-sector-panel">
            <PanelHeading title={`${activeBoard ? `${activeBoard} · ` : ''}评分大于${result.minimum_score_exclusive}的前${result.limit}名`} subtitle="所选板块内按总分从高到低排序；结果保存在当前浏览器中" />
            <div className="table-scroll">
              <table className="data-table">
                <thead><tr><th>排名</th><th>板块</th><th>股票</th><th>评分</th><th>信号</th><th>覆盖率</th><th>日期</th></tr></thead>
                <tbody>
                  {result.stocks.map((stock, index) => (
                    <tr key={stock.symbol}>
                      <td className="date-cell">{index + 1}</td>
                      <td><span className="group-pill">{stock.board}</span></td>
                      <td><div className="stock-link"><strong>{stock.symbol}</strong><span>{stock.name ?? '—'}</span></div></td>
                      <td><ScoreBadge score={stock.total_score} /></td>
                      <td><span className={`signal-pill ${stock.signal}`}>{signalLabel(stock.signal)}</span></td>
                      <td><span className={`coverage ${stock.available_factors_weight_pct === 100 ? 'full' : ''}`}>{formatNumber(stock.available_factors_weight_pct, 0)}%</span></td>
                      <td className="date-cell">{stock.trade_date}</td>
                    </tr>
                  ))}
                  {result.stocks.length === 0 && (
                    <tr><td colSpan={7}>
                      <EmptyState
                        title={result.scored_count === 0 ? '暂无有效在线评分' : '暂无评分大于80的股票'}
                        detail={result.scored_count === 0 ? '行情源未返回足够的在线历史日线，或请求失败。' : '符合分数阈值的股票不足时不会补入低分股票。'}
                      />
                    </td></tr>
                  )}
                </tbody>
              </table>
            </div>
            {result.data_source && <div className="table-footnote">本次板块成分股数据源：{result.data_source}</div>}
            <div className="table-footnote">{result.data_scope}</div>
            {result.error_count > 0 && (
              <div className="table-footnote">
                获取失败示例：{result.failures.slice(0, 5).map((failure) => `${failure.symbol}：${failure.message}`).join('；')}
                {result.error_count > result.failures.length ? `；仅展示前${result.failures.length}项` : ''}
              </div>
            )}
          </section>
        </>
      ) : (
        <div className="empty-backtest"><div className="empty-chart"><Icon name="scan" /></div><h3>选择一个行业板块，筛选评分大于80的前十只股票</h3><p>点击开始筛选后，会从行情源获取该板块全部成分股的最新日线，并复用现有评分模型在线计算；不会读取或更新本地历史行情。评分超过80的股票不足10只时只展示实际达标结果，行情请求可能耗时较长或受到限流。</p></div>
      )}
    </>
  )
}

function StatCard({ label, value, detail, icon, tone }: { label: string; value: string; detail: string; icon: string; tone: string }) {
  return (
    <article className="stat-card">
      <div className={`stat-icon ${tone}`}><Icon name={icon} /></div>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      <div className="stat-detail">{detail}</div>
    </article>
  )
}

function PanelHeading({ title, subtitle, action }: { title: string; subtitle: string; action?: ReactNode }) {
  return <div className="panel-heading"><div><h3>{title}</h3><p>{subtitle}</p></div>{action}</div>
}

function ScanTable({ results, selectedSymbol, onSelect, onViewAll, expanded = false, limit, onBatchSync, batchBusy = false }: {
  results: ScanResult[]
  selectedSymbol: string
  onSelect: (symbol: string) => void
  onViewAll: () => void
  expanded?: boolean
  limit?: number
  onBatchSync?: (symbols: string[]) => Promise<boolean>
  batchBusy?: boolean
}) {
  const [scoreSort, setScoreSort] = useState<'asc' | 'desc'>('desc')
  const [batchSelection, setBatchSelection] = useState<string[]>([])
  const [dateFilter, setDateFilter] = useState('all')
  const [patternFilter, setPatternFilter] = useState('all')
  const [signalFilter, setSignalFilter] = useState('all')
  const dateOptions = useMemo(() => (
    Array.from(new Set(results.map((result) => result.trade_date).filter((date): date is string => Boolean(date)))).sort().reverse()
  ), [results])
  const patternOptions = useMemo(() => (
    Array.from(new Set(results.flatMap((result) => result.patterns ?? []))).sort((left, right) => left.localeCompare(right, 'zh-CN'))
  ), [results])
  const signalOptions = useMemo(() => (
    Object.keys(signalLabels).filter((signal) => results.some((result) => result.signal === signal))
  ), [results])
  // 扫描结果变化后，已选过滤值可能不存在，此时回退为全部
  const activeDateFilter = dateOptions.includes(dateFilter) ? dateFilter : 'all'
  const activePatternFilter = patternOptions.includes(patternFilter) ? patternFilter : 'all'
  const activeSignalFilter = signalOptions.includes(signalFilter) ? signalFilter : 'all'
  const hasFilter = activeDateFilter !== 'all' || activePatternFilter !== 'all' || activeSignalFilter !== 'all'
  const filteredResults = useMemo(() => results.filter((result) => (
    (activeDateFilter === 'all' || result.trade_date === activeDateFilter)
    && (activePatternFilter === 'all' || (result.patterns ?? []).includes(activePatternFilter))
    && (activeSignalFilter === 'all' || result.signal === activeSignalFilter)
  )), [results, activeDateFilter, activePatternFilter, activeSignalFilter])
  const sortedResults = useMemo(() => {
    return [...filteredResults].sort((left, right) => {
      const leftScore = left.status === 'ok' && typeof left.total_score === 'number' ? left.total_score : null
      const rightScore = right.status === 'ok' && typeof right.total_score === 'number' ? right.total_score : null
      if (leftScore === null && rightScore === null) return left.symbol.localeCompare(right.symbol, 'zh-CN')
      if (leftScore === null) return 1
      if (rightScore === null) return -1
      return scoreSort === 'desc' ? rightScore - leftScore : leftScore - rightScore
    })
  }, [filteredResults, scoreSort])

  useEffect(() => {
    // 扫描结果变化后剔除已不存在的股票，避免保留无效勾选
    setBatchSelection((current) => current.filter((symbol) => results.some((result) => result.symbol === symbol)))
  }, [results])

  const toggleBatchSelection = (symbol: string) => {
    setBatchSelection((current) => {
      if (current.includes(symbol)) return current.filter((item) => item !== symbol)
      if (current.length >= MAX_BATCH_SYNC) return current
      return [...current, symbol]
    })
  }

  const runBatchSync = async () => {
    if (!onBatchSync || batchSelection.length === 0) return
    const succeeded = await onBatchSync(batchSelection)
    if (succeeded) setBatchSelection([])
  }

  const topSelection = sortedResults.slice(0, limit).map((result) => result.symbol).slice(0, MAX_BATCH_SYNC)
  const topSelectCount = Math.min(limit ?? sortedResults.length, MAX_BATCH_SYNC)
  const topAllSelected = topSelection.length > 0 && topSelection.every((symbol) => batchSelection.includes(symbol))

  const toggleSelectTop = () => {
    setBatchSelection(topAllSelected ? [] : topSelection.slice())
  }

  return (
    <section className="panel scan-panel">
      <PanelHeading
        title="扫描结果"
        subtitle={`${scoreSort === 'desc' ? '按评分从高到低排序' : '按评分从低到高排序'}${hasFilter ? ` · 已筛选 ${filteredResults.length}/${results.length} 只` : ''}`}
        action={(
          <div className="scan-heading-actions">
            <div className="pool-filters">
              <label className="pool-filter">日期<select value={activeDateFilter} onChange={(event) => setDateFilter(event.target.value)}><option value="all">全部日期</option>{dateOptions.map((date) => <option key={date} value={date}>{date}</option>)}</select></label>
              <label className="pool-filter">形态<select value={activePatternFilter} onChange={(event) => setPatternFilter(event.target.value)}><option value="all">全部形态</option>{patternOptions.map((pattern) => <option key={pattern} value={pattern}>{pattern}</option>)}</select></label>
              <label className="pool-filter">信号<select value={activeSignalFilter} onChange={(event) => setSignalFilter(event.target.value)}><option value="all">全部信号</option>{signalOptions.map((signal) => <option key={signal} value={signal}>{signalLabels[signal]}</option>)}</select></label>
            </div>
            {onBatchSync && (
              <>
                <button
                  className="button button-ghost"
                  type="button"
                  disabled={batchBusy || batchSelection.length === 0}
                  onClick={() => void runBatchSync()}
                >
                  {batchBusy ? '批量同步中…' : `批量同步（${batchSelection.length}/${MAX_BATCH_SYNC}）`}
                </button>
                {batchSelection.length > 0 && (
                  <button className="text-button" type="button" onClick={() => setBatchSelection([])}>清空</button>
                )}
              </>
            )}
            {!expanded && <button className="text-button" onClick={onViewAll}>全部结果 <Icon name="arrow" /></button>}
          </div>
        )}
      />
      <div className="table-scroll">
        <table className="data-table">
          <thead><tr>
            {onBatchSync && (
              <th className="scan-select-cell">
                <input
                  type="checkbox"
                  checked={topAllSelected}
                  disabled={batchBusy || topSelection.length === 0}
                  onChange={toggleSelectTop}
                  aria-label={`全选前 ${topSelectCount} 只股票`}
                  title={`一键勾选列表前 ${topSelectCount} 只`}
                />
                <span className="scan-select-label">选</span>
              </th>
            )}
            <th>股票</th>
            <th aria-sort={scoreSort === 'asc' ? 'ascending' : 'descending'}>
              <button
                className="score-sort-button"
                type="button"
                onClick={() => setScoreSort((current) => current === 'desc' ? 'asc' : 'desc')}
              >
                评分
                <span aria-hidden="true">{scoreSort === 'asc' ? '↑' : '↓'}</span>
              </button>
            </th>
            <th>信号</th><th>形态提示</th><th>覆盖率</th><th>日期</th>
          </tr></thead>
          <tbody>
            {sortedResults.slice(0, limit).map((result) => {
              const checked = batchSelection.includes(result.symbol)
              return (
              <tr key={result.symbol} className={result.symbol === selectedSymbol ? 'row-selected' : ''} onClick={() => onSelect(result.symbol)}>
                {onBatchSync && (
                  <td className="scan-select-cell" onClick={(event) => event.stopPropagation()}>
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={!checked && batchSelection.length >= MAX_BATCH_SYNC}
                      onChange={() => toggleBatchSelection(result.symbol)}
                      aria-label={`选择 ${result.symbol}`}
                    />
                  </td>
                )}
                <td><button className="stock-link" onClick={(event) => { event.stopPropagation(); onSelect(result.symbol) }}><strong>{result.symbol}</strong><span>{result.name ?? '—'}</span></button></td>
                <td>{result.status === 'ok' ? <ScoreBadge score={result.total_score ?? 0} /> : <span className="muted">—</span>}</td>
                <td>{result.status === 'ok' ? <span className={`signal-pill ${result.signal ?? ''}`}>{signalLabel(result.signal)}</span> : <span className="status-text">{result.status === 'insufficient_data' ? '数据不足' : result.status}</span>}</td>
                <td><div className="pattern-list">{(result.patterns ?? []).length > 0 ? result.patterns?.slice(0, 2).map((pattern) => <span className="pattern-pill" key={pattern}>{pattern}</span>) : <span className="muted">—</span>}</div></td>
                <td>{result.status === 'ok' ? <span className={`coverage ${result.available_factors_weight_pct === 100 ? 'full' : ''}`}>{formatNumber(result.available_factors_weight_pct, 0)}%</span> : <span className="muted">—</span>}</td>
                <td className="date-cell">{result.trade_date ?? `${result.rows ?? 0}/${result.required_rows ?? 0}日`}</td>
              </tr>
              )
            })}
            {sortedResults.length === 0 && <tr><td colSpan={onBatchSync ? 7 : 6}><EmptyState title={results.length === 0 ? '暂无扫描结果' : '没有符合当前筛选的股票'} detail={results.length === 0 ? '添加股票并同步行情后，点击刷新扫描。' : '可调整日期、形态或信号筛选项。'} /></td></tr>}
          </tbody>
        </table>
      </div>
      {expanded && results.length > 0 && <div className="table-footnote">点击一行查看因子详情 · 扫描未自动触发，请使用右上方刷新按钮</div>}
      {onBatchSync && <div className="table-footnote">勾选股票后点击「批量同步」，一次最多 {MAX_BATCH_SYNC} 只；顺序执行，东财限流时自动切换备用数据源</div>}
    </section>
  )
}

function StrategyComparePanel() {
  const [selected, setSelected] = useState<string[]>(['volume_turnover_ma', 'candlestick_pattern'])
  const [target, setTarget] = useState<'buy' | 'sell'>('buy')
  const [onlyMatched, setOnlyMatched] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [result, setResult] = useState<StrategyCompareResult | null>(null)

  function toggleStrategy(key: string) {
    setSelected((current) => current.includes(key) ? current.filter((item) => item !== key) : [...current, key])
  }

  function hitCount(stock: StrategyCompareStock): number {
    return selected.filter((key) => stock.entries[key]?.action === target).length
  }

  async function runCompare() {
    if (selected.length < 2) { setError('至少勾选 2 个策略才能取交集'); return }
    setBusy(true); setError(''); setNotice('')
    try {
      const data = await request<StrategyCompareResult>(`/api/strategy-pool-compare?strategies=${encodeURIComponent(selected.join(','))}`)
      setResult(data)
      const matched = data.stocks.filter((stock) => selected.every((key) => stock.entries[key]?.action === target)).length
      setNotice(`对比完成：${data.stock_count} 只股票中，${selected.length} 个策略同时给出「${target === 'buy' ? '买入' : '卖出'}」的有 ${matched} 只`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '策略对比失败')
    } finally {
      setBusy(false)
    }
  }

  const visibleStocks = (result?.stocks ?? [])
    .filter((stock) => !onlyMatched || selected.every((key) => stock.entries[key]?.action === target))
    .sort((left, right) => hitCount(right) - hitCount(left) || left.symbol.localeCompare(right.symbol))

  function escapeCsv(value: string | number | null | undefined): string {
    const text = value === null || value === undefined ? '' : String(value)
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
  }

  function downloadCsv() {
    if (!result || visibleStocks.length === 0) return
    const rows: (string | number)[][] = [
      ['股票代码', '股票名称', '分组', '命中数', '比较操作', ...selected.map((key) => STRATEGY_LABELS[key as DailyStrategy] ?? key)],
    ]
    for (const stock of visibleStocks) {
      rows.push([
        stock.symbol,
        stock.name ?? '',
        stock.group === 'holding' ? '持仓' : '自选',
        `${hitCount(stock)}/${selected.length}`,
        target === 'buy' ? '买入' : '卖出',
        ...selected.map((key) => {
          const entry = stock.entries[key]
          if (!entry || entry.status !== 'ok') {
            return entry?.status === 'insufficient_data' ? '数据不足' : '分析失败'
          }
          return `${adviceActionLabel(entry.action ?? undefined)}｜${entry.title ?? ''}`
        }),
      ])
    }
    const csv = '\uFEFF' + rows.map((row) => row.map(escapeCsv).join(',')).join('\r\n')
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `strategy-compare-${selected.join('-')}-${target === 'buy' ? 'buy' : 'sell'}-${new Date().toISOString().slice(0, 10)}.csv`
    document.body.appendChild(link)
    link.click()
    link.remove()
    URL.revokeObjectURL(url)
  }

  return (
    <section className="panel strategy-compare-panel">
      <PanelHeading
        title="多策略交集对比"
        subtitle="勾选多个策略同时运行，按买入/卖出取交集；每个策略都独立按本地最新日线计算"
        action={result ? <button className="button button-ghost button-small" onClick={downloadCsv} disabled={visibleStocks.length === 0}><Icon name="download" />下载 CSV</button> : undefined}
      />
      <div className="compare-controls">
        <div className="compare-options">
          {DAILY_STRATEGIES.map((key) => (
            <label key={key} className={`compare-chip ${selected.includes(key) ? 'active' : ''}`}>
              <input type="checkbox" checked={selected.includes(key)} onChange={() => toggleStrategy(key)} />
              {STRATEGY_LABELS[key]}
            </label>
          ))}
        </div>
        <div className="compare-actions">
          <label className="pool-filter">比较操作<select value={target} onChange={(event) => setTarget(event.target.value as 'buy' | 'sell')}><option value="buy">买入</option><option value="sell">卖出</option></select></label>
          <label className="compare-chip"><input type="checkbox" checked={onlyMatched} onChange={(event) => setOnlyMatched(event.target.checked)} />仅显示交集</label>
          <button className="button button-primary" onClick={runCompare} disabled={busy}>{busy ? '对比中…' : '运行交集对比'}</button>
        </div>
      </div>
      {error && <div className="notice notice-error" role="alert"><strong>对比未完成</strong><span>{error}</span><button onClick={() => setError('')} aria-label="关闭错误">×</button></div>}
      {notice && <div className="notice notice-success" role="status"><strong>对比结果</strong><span>{notice}</span></div>}
      {result ? (
        <div className="table-scroll">
          <table className="data-table">
            <thead><tr><th>股票</th><th>分组</th><th>命中数</th>{selected.map((key) => <th key={key}>{STRATEGY_LABELS[key as DailyStrategy] ?? key}</th>)}</tr></thead>
            <tbody>
              {visibleStocks.map((stock) => (
                <tr key={stock.symbol}>
                  <td><strong>{stock.symbol}</strong> {stock.name ?? '—'}</td>
                  <td><span className="group-pill">{stock.group === 'holding' ? '持仓' : '自选'}</span></td>
                  <td>{hitCount(stock)}/{selected.length}</td>
                  {selected.map((key) => {
                    const entry = stock.entries[key]
                    if (!entry || entry.status !== 'ok') {
                      return <td key={key}><span className={`pool-status ${entry?.status ?? 'error'}`}>{entry?.status === 'insufficient_data' ? '数据不足' : '分析失败'}</span></td>
                    }
                    return (
                      <td key={key}>
                        <span className={`pool-action action-${entry.action ?? 'wait'}`}>{adviceActionLabel(entry.action ?? undefined)}</span>
                        {entry.title && <small className="pool-close">{entry.title}</small>}
                      </td>
                    )
                  })}
                </tr>
              ))}
              {visibleStocks.length === 0 && <tr><td colSpan={selected.length + 3}><EmptyState title={result.stocks.length === 0 ? '当前没有启用的管理股票' : '没有同时满足的策略'} detail={result.stocks.length === 0 ? '请先在股票管理中添加股票。' : '可减少勾选的策略，或切换比较操作后重新运行。'} /></td></tr>}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="compare-empty">勾选 2 个以上策略后点击「运行交集对比」，交集股票会列在这里，并展示各策略的判断。</div>
      )}
      <div className="table-footnote">对比会依次运行所选策略，包含量价共振超跌反弹时需要拉取 60 分钟数据，耗时会明显增加。</div>
    </section>
  )
}

function StrategyPoolView({ result, strategy, entryScoreThreshold, exitScoreThreshold, managedStockCount, busy, onStrategyChange, onEntryScoreThresholdChange, onExitScoreThresholdChange, onRun, onSelectStock }: {
  result: StrategyPoolResult | null
  strategy: DailyStrategy
  entryScoreThreshold: string
  exitScoreThreshold: string
  managedStockCount: number
  busy: boolean
  onStrategyChange: (value: DailyStrategy) => void
  onEntryScoreThresholdChange: (value: string) => void
  onExitScoreThresholdChange: (value: string) => void
  onRun: () => void
  onSelectStock: (symbol: string) => void
}) {
  const [actionFilter, setActionFilter] = useState('all')
  const [basisFilter, setBasisFilter] = useState('all')
  const stocks = result?.stocks ?? []
  const basisOptions = Array.from(new Set(
    stocks
      .filter((stock) => stock.status === 'ok' && stock.title)
      .map((stock) => stock.title as string),
  ))
  // 策略或筛选结果变化后，已选依据类别可能不存在，此时回退为全部
  const activeBasisFilter = basisOptions.includes(basisFilter) ? basisFilter : 'all'
  const filteredStocks = stocks.filter((stock) =>
    (actionFilter === 'all' || stock.action === actionFilter)
    && (activeBasisFilter === 'all' || stock.title === activeBasisFilter),
  )

  return (
    <>
      <section className="toolbar-panel strategy-pool-toolbar">
        <div className="toolbar-intro"><span className="toolbar-icon violet-bg"><Icon name="scan" /></span><div><strong>应用当前策略筛选管理股票</strong><p>只分析本地已缓存日线，不会批量同步行情；若日期滞后，请先选择对应股票并同步行情。</p></div></div>
        <div className="strategy-pool-controls">
          <label>买卖策略<select value={strategy} onChange={(event) => onStrategyChange(event.target.value as DailyStrategy)}><option value="oversold_rebound">量价共振超跌反弹</option><option value="boll_kdj_rsi">布林KDJ RSI共振</option><option value="long_term_trend">长期趋势六因子</option><option value="candlestick_pattern">K线形态口诀</option><option value="right_side_pullback">右侧突破缩量回踩</option><option value="left_side_reversion">左侧超跌金字塔</option><option value="low_position_surge">低位放量启动</option><option value="volume_turnover_ma">量比换手均线</option><option value="bias">BIAS 乖离率策略</option><option value="score_threshold">多因子评分策略</option></select></label>
          {strategy === 'score_threshold' && (
            <div className="pool-thresholds">
              <label>买入分≥<input type="number" min="0" max="100" step="1" value={entryScoreThreshold} onChange={(event) => onEntryScoreThresholdChange(event.target.value)} /></label>
              <label>卖出分&lt;<input type="number" min="0" max="100" step="1" value={exitScoreThreshold} onChange={(event) => onExitScoreThresholdChange(event.target.value)} /></label>
            </div>
          )}
          <button className="button button-primary" onClick={onRun} disabled={busy || managedStockCount === 0}><Icon name="scan" />{busy ? '筛选中…' : '运行策略筛选'}</button>
        </div>
      </section>

      <StrategyComparePanel />

      {result ? (
        <>
          <section className="stats-grid">
            <StatCard label="管理股票" value={String(result.total_count)} detail="当前启用的自选股与持仓股" icon="stocks" tone="blue" />
            <StatCard label="有效分析" value={String(result.screened_count)} detail={`数据不足或失败 ${result.unavailable_count} 只`} icon="sync" tone="violet" />
            <StatCard label="买入 / 卖出" value={`${result.action_counts.buy ?? 0} / ${result.action_counts.sell ?? 0}`} detail={`减仓 ${result.action_counts.reduce ?? 0} 只`} icon="chart" tone="green" />
            <StatCard label="观望 / 持有" value={`${result.action_counts.wait ?? 0} / ${result.action_counts.hold ?? 0}`} detail="按策略最新收盘信号统计" icon="scan" tone="amber" />
          </section>
          <section className="panel strategy-pool-panel">
            <PanelHeading
              title="股票池策略信号"
              subtitle={`${result.strategy === 'oversold_rebound' ? '量价共振超跌反弹' : result.strategy === 'boll_kdj_rsi' ? '布林KDJ RSI共振' : result.strategy === 'long_term_trend' ? '长期趋势六因子（月/周/日共振）' : result.strategy === 'candlestick_pattern' ? 'K线形态口诀' : result.strategy === 'right_side_pullback' ? '右侧突破缩量回踩（第二买点，60% + 40% 分批）' : result.strategy === 'left_side_reversion' ? '左侧超跌共振（30% + 40% + 30% 金字塔建仓）' : result.strategy === 'low_position_surge' ? '低位放量启动（首次放量站上 MA55 且距60日低点 ≤60%）' : result.strategy === 'volume_turnover_ma' ? '量比换手均线（九阶段口诀：量比 + 换手率 + MA5/10/20/55）' : result.strategy === 'bias' ? 'BIAS6/12/24 · 超跌 / 趋势回踩 / 底背离分开筛选（仅作研究提示）' : '多因子评分'} · 逐只按最新日线生成操作建议`}
              action={<div className="pool-filters"><label className="pool-filter">信号筛选<select value={actionFilter} onChange={(event) => setActionFilter(event.target.value)}><option value="all">全部信号</option><option value="buy">买入</option><option value="sell">卖出</option><option value="reduce">减仓</option><option value="wait">观望</option><option value="hold">持有</option></select></label><label className="pool-filter">依据筛选<select value={activeBasisFilter} onChange={(event) => setBasisFilter(event.target.value)}><option value="all">全部依据</option>{basisOptions.map((basis) => <option key={basis} value={basis}>{basis}</option>)}</select></label></div>}
            />
            <div className="table-scroll">
              <table className="data-table strategy-pool-table">
                <thead><tr><th>股票</th><th>分组</th><th>信号日期 / 收盘</th><th>策略操作</th><th>持仓 / 建议数量</th><th>信号依据</th></tr></thead>
                <tbody>
                  {filteredStocks.map((stock) => (
                    <tr key={stock.symbol}>
                      <td><button className="stock-link" onClick={() => onSelectStock(stock.symbol)}><strong>{stock.symbol}</strong><span>{stock.name ?? '—'}</span></button></td>
                      <td><span className="group-pill">{stock.group === 'holding' ? '持仓' : '自选'}</span></td>
                      <td>{stock.status === 'ok' ? <><span className="date-cell">{stock.trade_date}</span><small className="pool-close">收盘 {formatNumber(stock.close, 2)}</small></> : '—'}</td>
                      <td>{stock.status === 'ok' ? <span className={`pool-action action-${stock.action ?? 'wait'}`}>{adviceActionLabel(stock.action)}</span> : <span className={`pool-status ${stock.status}`}>{stock.status === 'insufficient_data' ? '数据不足' : '分析失败'}</span>}</td>
                      <td>{stock.status === 'ok' ? `${formatNumber(stock.position_quantity, 0)} / ${formatNumber(stock.suggested_quantity, 0)} 股` : '—'}</td>
                      <td className="pool-reason">{stock.status === 'ok' ? <><strong>{stock.title}</strong><span>{stock.detail}</span></> : stock.message ?? '未能生成策略建议'}</td>
                    </tr>
                  ))}
                  {filteredStocks.length === 0 && <tr><td colSpan={6}><EmptyState title={result.stocks.length === 0 ? '当前没有启用的管理股票' : '没有符合当前筛选的股票'} detail={result.stocks.length === 0 ? '请先在股票管理中添加股票。' : '可切换信号类型或依据类别，或重新运行策略筛选。'} /></td></tr>}
                </tbody>
              </table>
            </div>
            <div className="table-footnote">信号基于本地最新已缓存日线；请核对日期是否滞后。买入按下一交易日执行假设，结果仅作研究参考。</div>
          </section>
        </>
      ) : (
        <div className="empty-backtest"><div className="empty-chart"><Icon name="scan" /></div><h3>将买卖策略应用到当前管理的股票</h3><p>运行后逐只展示最新买入、卖出、减仓或观望建议。尚未缓存足够日线的股票会单独标记，不会影响其他股票的结果。</p></div>
      )}
    </>
  )
}

function ScoreBadge({ score }: { score: number }) {
  return <span className={`score-badge ${score >= 65 ? 'score-high' : score >= 50 ? 'score-mid' : 'score-low'}`}><strong>{formatNumber(score, 1)}</strong><small>/ 100</small></span>
}

function FactorPanel({ result, stock }: { result: ScanResult | undefined; stock: Stock | undefined }) {
  const factorScores = result?.factor_scores ?? {}
  const metrics = result?.metrics ?? {}
  const factorOrder = ['trend', 'volume_price', 'turnover', 'momentum', 'risk', 'chip_concentration', 'main_fund_flow']
  return (
    <section className="panel factor-panel">
      <PanelHeading title="标的分析" subtitle={result?.status === 'ok' ? `${result.symbol} · ${result.trade_date ?? ''}` : '选择扫描结果查看详细指标'} />
      {result?.status === 'ok' ? (
        <>
          <div className="factor-stock-head"><div className="ticker-avatar">{formatNumber(result.total_score, 0)}</div><div><strong>{result.name ?? stock?.name ?? result.symbol}</strong><span>{result.symbol} <i /> 收盘 {formatNumber(result.close, 2)}</span></div><ScoreBadge score={result.total_score ?? 0} /></div>
          <div className="factor-coverage"><span>评分权重覆盖</span><strong>{formatNumber(result.available_factors_weight_pct, 0)}%</strong><div className="coverage-track"><i style={{ width: `${Math.min(result.available_factors_weight_pct ?? 0, 100)}%` }} /></div></div>
          <div className="factor-bars">
            {factorOrder.map((factor) => {
              const score = factorScores[factor]
              if (score === undefined || score === null) return null
              const max = factor === 'trend' ? 25 : factor === 'volume_price' ? 20 : factor === 'turnover' || factor === 'risk' || factor === 'chip_concentration' || factor === 'main_fund_flow' ? 10 : 15
              return <div className="factor-row" key={factor}><span>{factorLabels[factor]}</span><div className="factor-track"><i className={`factor-fill ${factor}`} style={{ width: `${Math.max(0, Math.min(score / max * 100, 100))}%` }} /></div><strong>{formatNumber(score, 1)}</strong></div>
            })}
          </div>
          <div className="metric-grid">
            <Metric label="5日筹码集中度变化" value={metrics.chip_concentration_70_change_5d_pct_points === null || metrics.chip_concentration_70_change_5d_pct_points === undefined ? '暂无数据' : `${formatNumber(metrics.chip_concentration_70_change_5d_pct_points, 2)} pp`} />
            <Metric label="近5日主力净额" value={metrics.main_net_inflow_5d === null || metrics.main_net_inflow_5d === undefined ? '暂无数据' : formatMoney(metrics.main_net_inflow_5d)} />
            <Metric label="净额 / 成交额" value={metrics.main_net_inflow_ratio_5d_pct === null || metrics.main_net_inflow_ratio_5d_pct === undefined ? '暂无数据' : `${formatNumber(metrics.main_net_inflow_ratio_5d_pct, 2)}%`} />
            <Metric label="5日涨跌" value={metrics.return_5d === undefined ? '—' : `${formatNumber(metrics.return_5d, 2)}%`} />
          </div>
          <div className="explanation-block"><div className="mini-heading">评分说明</div>{(result.explanation ?? []).slice(0, 5).map((line) => <p key={line}><span>•</span>{line}</p>)}</div>
        </>
      ) : (
        <EmptyState title={result ? '历史数据不足' : '选择一个标的'} detail={result ? `当前 ${result.rows ?? 0} 个交易日，至少需要 ${result.required_rows ?? 60} 日。` : '点击左侧扫描列表中的股票查看评分明细。'} />
      )}
    </section>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric-item"><span>{label}</span><strong>{value}</strong></div>
}

function SyncSummary({ results }: { results: SyncResult[] }) {
  if (results.length === 0) return null
  return (
    <section className="panel sync-panel">
      <PanelHeading title="最近同步" subtitle="行情与补充因子数据的获取状态" />
      <div className="sync-list">
        {results.map((result) => (
          <div className="sync-row" key={result.symbol}>
            <span className={`sync-status ${result.status}`}>{result.status === 'ok' ? '成功' : result.status === 'partial' ? '部分成功' : result.status === 'error' ? '失败' : result.status}</span>
            <strong>{result.symbol}</strong><span>{result.rows ?? 0} 根日线</span><span>{result.supplemental_rows ?? 0} 条补充数据</span>
            {result.warnings?.length ? <span className="sync-warning">{result.warnings.join('；')}</span> : result.message ? <span className="sync-warning">{result.message}</span> : null}
          </div>
        ))}
      </div>
    </section>
  )
}

function OverviewStrategyAnalysis({ symbol, stockName, strategy, result, mtfAdvice, busy, disabled, onStrategyChange, onAnalyze }: {
  symbol: string
  stockName: string | null
  strategy: BacktestStrategy
  result: BacktestResult | null
  mtfAdvice: MtfAdvice | null
  busy: boolean
  disabled: boolean
  onStrategyChange: (value: BacktestStrategy) => void
  onAnalyze: () => void
}) {
  const data = result?.chart_data ?? []
  const recentWindow = data.slice(-120)
  const recentSignals = recentWindow.filter((point) => point.buy || point.sell).slice(-10).reverse()
  return (
    <>
      <section className="panel overview-analysis-controls">
        <div className="panel-heading">
          <div><h3>近期买卖点分析</h3><p>{symbol ? `${symbol} · ${stockName ?? '未命名'}` : '请先选择股票'}</p></div>
          <div className="overview-analysis-actions">
            <label>分析策略<select value={strategy} onChange={(event) => onStrategyChange(event.target.value as BacktestStrategy)}><option value="oversold_rebound">量价共振超跌反弹</option><option value="boll_kdj_rsi">布林KDJ RSI共振</option><option value="score_threshold">多因子评分策略</option><option value="ashare_mtf">多周期共振交易</option></select></label>
            <button className="button button-primary" onClick={onAnalyze} disabled={disabled}><Icon name="chart" />{busy ? '更新行情并分析中…' : '分析买卖点'}</button>
          </div>
        </div>
      </section>
      {strategy === 'ashare_mtf' ? (
        <MtfAdvicePanel advice={mtfAdvice} />
      ) : result && data.length > 1 ? (
        <>
          {result.today_advice && <TodayAdviceCard advice={result.today_advice} />}
          <BacktestChart data={recentWindow} title="近期价格与买卖点（最多120个交易日）" />
          <section className="panel overview-signal-list">
            <PanelHeading title="最近实际成交信号" subtitle={`展示最近 ${recentSignals.length} 个买卖点 · 成交日 ${result.start_date} 至 ${result.end_date}`} />
            <div className="table-scroll">
              <table className="data-table">
                <thead><tr><th>成交日期</th><th>方向</th><th>成交价</th></tr></thead>
                <tbody>
                  {recentSignals.map((point) => (
                    <tr key={`${point.trade_date}-${point.buy ? 'buy' : 'sell'}`}>
                      <td className="date-cell">{point.trade_date}</td>
                      <td className={point.buy ? 'text-positive' : 'text-negative'}>{point.buy ? '买入' : '卖出'}</td>
                      <td>{formatNumber(point.buy ? point.buy_price ?? point.close : point.sell_price ?? point.close, 4)}</td>
                    </tr>
                  ))}
                  {recentSignals.length === 0 && <tr><td colSpan={3}><EmptyState title="近期没有买卖信号" detail="当前历史数据中未出现所选策略的实际成交点。" /></td></tr>}
                </tbody>
              </table>
            </div>
          </section>
        </>
      ) : (
        <div className="overview-analysis-empty"><p>选择分析策略后点击“分析买卖点”，查看该股票近期的实际成交位置。</p></div>
      )}
    </>
  )
}

function TodayAdviceCard({ advice }: { advice: TodayAdvice }) {
  return (
    <section className={`today-advice action-${advice.action}`}>
      <div className="today-advice-heading"><span>今日操作参考：</span><strong>{advice.title}</strong></div>
      <p>{advice.detail}</p>
      {advice.checks.length > 0 && (
        <div className="today-advice-checks">
          {advice.checks.map((check) => (
            <div className={`advice-check ${check.passed === true ? 'passed' : check.passed === false ? 'failed' : 'informational'}`} key={check.name}>
              <strong>{check.name}<i>{check.passed === true ? '满足' : check.passed === false ? '未满足' : '说明'}</i></strong>
              <span>{check.description}</span>
            </div>
          ))}
        </div>
      )}
      <div className="today-advice-meta">
        <span>信号日期：{advice.signal_date}（最新已保存日线）</span>
        <span>建议时机：{advice.execution}</span>
        {advice.position_quantity > 0 && <span>当前持仓：{advice.position_quantity} 股</span>}
        {advice.suggested_quantity > 0 && <span>策略建议数量：{advice.suggested_quantity} 股</span>}
      </div>
      <small>这是规则策略基于日线数据生成的研究参考，不是实时信号或个性化投资建议；执行前请核对行情、持仓及风险。</small>
    </section>
  )
}

function BacktestView({ result, mtfAdvice, symbol, strategy, capital, costRate, entryScoreThreshold, exitScoreThreshold, busy, recommendationBusy, exportBusy, onCapitalChange, onStrategyChange, onCostRateChange, onEntryScoreThresholdChange, onExitScoreThresholdChange, onRecommend, onExport, onRun }: {
  result: BacktestResult | null
  mtfAdvice: MtfAdvice | null
  symbol: string
  strategy: BacktestStrategy
  capital: string
  costRate: string
  entryScoreThreshold: string
  exitScoreThreshold: string
  busy: boolean
  recommendationBusy: boolean
  exportBusy: boolean
  onCapitalChange: (value: string) => void
  onStrategyChange: (value: BacktestStrategy) => void
  onCostRateChange: (value: string) => void
  onEntryScoreThresholdChange: (value: string) => void
  onExitScoreThresholdChange: (value: string) => void
  onRecommend: () => void
  onExport: () => void
  onRun: () => void
}) {
  return (
    <>
      <section className="panel backtest-controls">
        <div className="backtest-control-copy"><span className="toolbar-icon violet-bg"><Icon name="chart" /></span><div><h3>{strategy === 'ashare_mtf' ? '多周期分析参数' : '回测参数'}</h3><p>{strategy === 'ashare_mtf' ? '按需获取最新60M行情，计算1D + 60M共振信号，不生成历史回测收益。' : strategy === 'oversold_rebound' ? '量价共振超跌反弹策略，信号于下一交易日执行。' : strategy === 'boll_kdj_rsi' ? '布林KDJ RSI共振策略：震荡低吸与趋势突破买入，信号于下一交易日执行。' : '按评分阈值执行，信号于下一交易日开盘成交。'}</p></div></div>
        <div className="control-fields">
          <label>策略<select value={strategy} onChange={(event) => onStrategyChange(event.target.value as BacktestStrategy)}><option value="score_threshold">多因子评分</option><option value="oversold_rebound">量价共振超跌反弹</option><option value="boll_kdj_rsi">布林KDJ RSI共振</option><option value="ashare_mtf">多周期共振交易</option></select></label>
          <label>初始资金 <span className="input-with-prefix"><i>¥</i><input type="number" min="1" value={capital} onChange={(event) => onCapitalChange(event.target.value)} /></span></label>
          {strategy === 'score_threshold' ? <>
            <label>单边成本 <span className="input-with-suffix"><input type="number" min="0" max="0.1" step="0.0001" value={costRate} onChange={(event) => onCostRateChange(event.target.value)} /><i>{(Number(costRate) * 100).toFixed(2)}%</i></span></label>
            <label>买入评分阈值<input type="number" min="0" max="100" step="1" value={entryScoreThreshold} onChange={(event) => onEntryScoreThresholdChange(event.target.value)} /></label>
            <label>卖出评分阈值<input type="number" min="0" max="100" step="1" value={exitScoreThreshold} onChange={(event) => onExitScoreThresholdChange(event.target.value)} /></label>
            <button className="button button-ghost" onClick={onRecommend} disabled={busy || recommendationBusy || exportBusy || !symbol}><Icon name="chart" />{recommendationBusy ? '寻优中…' : '推荐条件'}</button>
          </> : strategy === 'ashare_mtf' ? <span className="backtest-cost-note">分钟行情按需获取 · 信号不自动下单</span> : <span className="backtest-cost-note">佣金0.025% · 卖出印花税0.05% · 滑点0.1%</span>}
          <button className="button button-primary" onClick={onRun} disabled={busy || recommendationBusy || exportBusy || !symbol}><Icon name="chart" />{busy ? (strategy === 'ashare_mtf' ? '分析中…' : '回测计算中…') : strategy === 'ashare_mtf' ? '运行多周期分析' : '运行回测'}</button>
        </div>
        <div className="strategy-note">{strategy === 'score_threshold' ? <><span>买入</span>总分 ≥ {entryScoreThreshold || '—'} <i /> <span>卖出</span>总分 &lt; {exitScoreThreshold || '—'} <i /> <span>成交</span>次日开盘</> : strategy === 'ashare_mtf' ? <><span>周期</span>日线 + 60M <i /> <span>入场</span>大盘/趋势/60M缩量回调 <i /> <span>批量筛选</span>不调用分钟行情</> : strategy === 'boll_kdj_rsi' ? <><span>入场</span>布林下轨+KDJ金叉 / 收口突破+RSI&gt;50+放量 <i /> <span>止盈/风控</span>上轨死叉、跌破中轨止盈、跌破下轨止损 <i /> <span>成交</span>次日开盘</> : <><span>MACD</span>历史回测日线 / 今日建议60M <i /> <span>入场</span>布林下轨 + KDJ + 缩量 + CCI <i /> <span>止盈/风控</span>中轨减仓、上轨止盈、-5%止损</>}</div>
      </section>

      {strategy === 'ashare_mtf' ? (
        <MtfAdvicePanel advice={mtfAdvice} />
      ) : result ? (
        <>
          <section className="backtest-summary">
            <BacktestStat label="总收益金额" value={`${result.total_return_pct >= 0 ? '+' : '-'}${formatMoney(Math.abs(result.ending_equity - result.initial_capital))}`} detail={`${result.total_return_pct >= 0 ? '+' : ''}${formatNumber(result.total_return_pct)}% · ${formatMoney(result.initial_capital)} → ${formatMoney(result.ending_equity)}`} tone={result.total_return_pct >= 0 ? 'positive' : 'negative'} />
            <BacktestStat label="年化收益" value={`${result.annualized_return_pct >= 0 ? '+' : ''}${formatNumber(result.annualized_return_pct)}%`} detail="按252个交易日年化" tone={result.annualized_return_pct >= 0 ? 'positive' : 'negative'} />
            <BacktestStat label="最大回撤" value={`${formatNumber(result.max_drawdown_pct)}%`} detail="按每日收盘权益计算" tone="negative" />
            <BacktestStat label="胜率" value={result.win_rate_pct === null ? '—' : `${formatNumber(result.win_rate_pct)}%`} detail={`${result.winning_trades} 盈 / ${result.losing_trades} 亏`} tone="neutral" />
            <BacktestStat label="盈亏比" value={result.profit_loss_ratio === null ? '—' : `${formatNumber(result.profit_loss_ratio)} : 1`} detail={`${result.trade_count} 笔已完成交易`} tone="neutral" />
            <BacktestStat label="夏普比率" value={result.sharpe_ratio == null ? '—' : formatNumber(result.sharpe_ratio)} detail="日收益率年化 · 无风险利率0" tone="neutral" />
          </section>
          {result.chart_data && result.chart_data.length > 1 && <BacktestChart data={result.chart_data} />}
          <section className="content-grid backtest-grid">
            <div className="panel trade-panel">
              <PanelHeading
                title="逐笔交易"
                subtitle={`${result.symbol} · ${result.start_date} 至 ${result.end_date}`}
                action={<button className="button button-ghost button-small" onClick={onExport} disabled={busy || recommendationBusy || exportBusy}><Icon name="download" />{exportBusy ? '导出中…' : '导出 Excel'}</button>}
              />
              <div className="table-scroll">
                <table className="data-table">
                  <thead><tr><th>开仓日</th><th>平仓日</th><th>买入价</th><th>卖出价</th><th>收益</th><th>回报率</th><th>离场原因</th></tr></thead>
                  <tbody>
                    {result.trades.map((trade, index) => (
                      <tr key={`${trade.entry_date}-${trade.exit_date}-${index}`}>
                        <td className="date-cell">{trade.entry_date}</td><td className="date-cell">{trade.exit_date}</td>
                        <td>{formatNumber(trade.entry_price, 3)}</td><td>{formatNumber(trade.exit_price, 3)}</td>
                        <td className={trade.pnl >= 0 ? 'text-positive' : 'text-negative'}>{formatMoney(trade.pnl)}</td>
                        <td className={trade.return_pct >= 0 ? 'text-positive' : 'text-negative'}>{trade.return_pct >= 0 ? '+' : ''}{formatNumber(trade.return_pct)}%</td>
                        <td><span className="reason-pill">{trade.exit_reason === 'end_of_period' ? '期末清算' : trade.exit_reason === 'stop_loss' ? '破位止损' : trade.exit_reason === 'upper_band' ? '触及上轨' : trade.exit_reason === 'j_overbought' ? 'KDJ超买' : trade.exit_reason === 'mid_rejection' ? '中轨未站稳' : trade.exit_reason === 'mid_target_small_position' ? '中轨止盈' : result.strategy === 'oversold_rebound' ? '策略离场' : '评分离场'}</span></td>
                      </tr>
                    ))}
                    {result.trades.length === 0 && <tr><td colSpan={7}><EmptyState title="回测期内没有完成交易" detail="当前分数未触发入场条件，或历史数据不足以形成信号。" /></td></tr>}
                  </tbody>
                </table>
              </div>
            </div>
            <aside className="panel backtest-method">
              <PanelHeading title="策略规则" subtitle="本次回测使用的执行假设" />
              <div className="rule-list"><div><span className="rule-index">01</span><p><strong>入场条件</strong><small>{result.entry_rule}</small></p></div><div><span className="rule-index">02</span><p><strong>离场条件</strong><small>{result.exit_rule}</small></p></div><div><span className="rule-index">03</span><p><strong>成交方式</strong><small>信号次日开盘 · 单标的全仓</small></p></div><div><span className="rule-index">04</span><p><strong>交易成本</strong><small>买卖每边 {formatNumber(result.cost_per_side_pct, 3)}%</small></p></div></div>
              <div className="disclaimer"><strong>结果说明</strong><p>{result.strategy === 'oversold_rebound' ? '历史回测按日线 MACD 信号及日线信号次日开盘成交；今日操作建议的 MACD 条件使用已完成的 60 分钟 K 线。分钟线不可用时不会以日线 MACD 替代买入判断。采用100股整手及固定佣金、印花税、滑点；历史财报、ST及停牌标记未作为点时过滤条件。' : '推荐条件按当前历史区间收益择优，可能过拟合，不代表未来收益。当前不模拟停牌、涨跌停无法成交、整手约束及滑点。'}</p></div>
            </aside>
          </section>
        </>
      ) : (
        <div className="empty-backtest"><div className="empty-chart"><Icon name="chart" /></div><h3>运行一次历史回测</h3><p>选择标的并确认参数后，系统会展示收益、回撤、胜率、盈亏比和逐笔记录。</p><div className="empty-backtest-tags"><span>次日开盘成交</span><span>双边成本计入</span><span>策略规则透明</span></div></div>
      )}
    </>
  )
}

const longTermFactorMeta: { key: string; label: string; max: number; color: string }[] = [
  { key: 'trend', label: '趋势', max: 20, color: '#51b89b' },
  { key: 'momentum', label: '动量', max: 20, color: '#8f7ce8' },
  { key: 'volume', label: '量能', max: 15, color: '#5aa7e8' },
  { key: 'pattern', label: '形态', max: 15, color: '#d3a04f' },
  { key: 'risk', label: '波动/风险', max: 15, color: '#62b0a8' },
  { key: 'relative_strength', label: 'RSI强弱', max: 15, color: '#c98b5c' },
]

const candlestickFactorMeta: { key: string; label: string; max: number; color: string }[] = [
  { key: 'pattern', label: 'K线形态', max: 20, color: '#d3a04f' },
  { key: 'trend', label: '趋势均线', max: 20, color: '#51b89b' },
  { key: 'volume', label: '量能', max: 20, color: '#5aa7e8' },
  { key: 'support', label: '支撑压力', max: 15, color: '#62b0a8' },
  { key: 'momentum', label: '动能', max: 15, color: '#8f7ce8' },
  { key: 'multi_timeframe', label: '多周期', max: 10, color: '#c98b5c' },
]

const longTermTrendLabels: Record<'monthly' | 'weekly' | 'daily', string> = {
  monthly: '月线',
  weekly: '周线',
  daily: '日线',
}

function patternSketchPath(name: string): string {
  if (name.includes('圆弧底')) return 'M4 12 C10 32 20 34 27 26 C33 19 39 12 46 14'
  if (name.includes('杯柄')) return 'M4 12 C9 30 20 33 28 24 C33 19 36 14 40 16 L44 22 L48 19'
  if (name.includes('头肩底')) return 'M4 14 L9 26 L14 18 L21 30 L28 18 L33 26 L38 14 L46 10'
  if (name.includes('W')) return 'M4 10 L11 26 L18 16 L25 26 L32 10'
  if (name.includes('头肩顶')) return 'M4 20 L9 8 L14 16 L21 4 L28 16 L33 8 L38 20 L46 24'
  if (name.includes('M头')) return 'M4 26 L11 10 L18 20 L25 10 L32 26'
  if (name.includes('旗形')) return 'M4 30 L12 12 L19 18 L27 14 L35 17 L43 15 L48 16'
  if (name.includes('箱体')) return 'M4 10 L44 10 L44 28 L4 28 Z M4 19 L48 19'
  if (name.includes('上升三角形')) return 'M4 8 L46 20 M4 30 L46 20'
  if (name.includes('下降三角形')) return 'M4 8 L46 18 M4 28 L46 27'
  if (name.includes('三角形')) return 'M4 6 L46 19 M4 30 L46 20'
  if (name.includes('上升楔形')) return 'M4 28 L46 14 M4 16 L46 9'
  if (name.includes('下降楔形')) return 'M4 8 L46 22 M4 16 L46 24'
  return 'M4 10 L12 20 L20 14 L28 26 L36 18 L44 10'
}

function PatternSketch({ name, direction }: { name: string; direction: string }) {
  return (
    <svg className={`pattern-sketch ${direction}`} viewBox="0 0 52 34" role="img" aria-label={`${name} 形态草图`}>
      <path d={patternSketchPath(name)} />
    </svg>
  )
}

type ResearchMode = 'trend' | 'candlestick'

function StrategyChartPanel({ analysis, mode }: { analysis: StrategyAnalysis; mode: ResearchMode }) {
  const points = analysis.chart
  const isTrend = mode === 'trend'
  const width = 920
  const height = isTrend ? 300 : 280
  const left = 44
  const right = isTrend ? 132 : 108
  const top = isTrend ? 18 : 16
  const bottom = 30
  if (points.length < 2) return null

  const seen = new Set<string>()
  const priceValues = points.flatMap((point) => [point.close, point.high ?? point.close, point.low ?? point.close])
  const priceMin = priceValues.length ? Math.min(...priceValues) : 0
  const priceMax = priceValues.length ? Math.max(...priceValues) : 1
  // K线模式下只保留落在当前价格区间内的颈线，避免远端颈线把K线压缩到一角
  const shownPatterns = analysis.patterns.filter((pattern) => {
    if (!Number.isFinite(pattern.neckline)) return false
    if (!isTrend) {
      const neckline = Number(pattern.neckline)
      if (neckline < priceMin || neckline > priceMax) return false
    }
    if (seen.has(pattern.name)) return false
    seen.add(pattern.name)
    return true
  }).slice(0, 4)

  const values = [
    ...priceValues,
    ...(isTrend ? shownPatterns.map((pattern) => Number(pattern.neckline)) : []),
    ...shownPatterns.flatMap((pattern) => (pattern.points ?? []).map((point) => point.price)),
  ].filter((value) => Number.isFinite(value))
  const min = values.length ? Math.min(...values) : 0
  const max = values.length ? Math.max(...values) : 1
  const range = max - min || 1
  const priceTicks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => max - range * ratio)
  const x = (index: number) => left + index / Math.max(points.length - 1, 1) * (width - left - right)
  const y = (value: number) => top + (max - value) / range * (height - top - bottom)
  const indexByDate = new Map(points.map((point, index) => [point.trade_date, index]))
  const linePoints = points.map((point, index) => `${x(index)},${y(point.close)}`).join(' ')
  const areaPath = points.length > 1
    ? `M${x(0)},${height - bottom} L${linePoints.replace(/ /g, ' L')} L${x(points.length - 1)},${height - bottom} Z`
    : ''
  const barWidth = Math.max(1.4, Math.min(7, (width - left - right) / Math.max(points.length - 1, 1) * 0.62))

  const necklines = shownPatterns.map((pattern) => ({
    pattern,
    lineY: y(Number(pattern.neckline)),
    labelY: y(Number(pattern.neckline)),
  })).sort((a, b) => a.lineY - b.lineY)
  let lastLabelY = -Infinity
  for (const neckline of necklines) {
    neckline.labelY = Math.max(neckline.lineY, lastLabelY + 15)
    lastLabelY = neckline.labelY
  }

  type PatternShape = {
    key: string
    name: string
    direction: string
    points: string
    labelX: number
    labelY: number
  }
  const patternShapes: PatternShape[] = []
  for (const pattern of shownPatterns) {
    const mapped = (pattern.points ?? [])
      .map((point) => {
        const index = indexByDate.get(point.trade_date)
        if (index === undefined) return null
        return { x: x(index), y: y(point.price) }
      })
      .filter((item): item is { x: number; y: number } => item !== null)
    if (mapped.length < 2) continue
    patternShapes.push({
      key: `${pattern.name}-${pattern.confirmed_at}`,
      name: pattern.name,
      direction: pattern.direction,
      points: mapped.map((item) => `${item.x},${item.y}`).join(' '),
      labelX: mapped.reduce((sum, item) => sum + item.x, 0) / mapped.length,
      labelY: mapped.reduce((sum, item) => sum + item.y, 0) / mapped.length - 6,
    })
  }

  const markers = isTrend ? [] : analysis.patterns.filter((pattern) => indexByDate.has(pattern.confirmed_at))
  const pivots = isTrend ? analysis.pivots ?? [] : []
  const lastIndex = points.length - 1

  return (
    <section className="panel long-term-chart-panel">
      <PanelHeading
        title={isTrend ? '分析结论与走势草图' : '日K与形态颈线'}
        subtitle={isTrend
          ? `最近 ${points.length} 根日线 · 虚线为形态颈线，折线为已识别形态轮廓，三角标记为已确认 Pivot`
          : `最近 ${points.length} 根日线 · 阳线红/阴线绿为日K实体，虚线为形态颈线，圆点为形态确认日`}
      />
      <div className="long-term-chart-summary">
        <div>
          <strong>{analysis.signal.title}</strong>
          <span>收盘 {formatNumber(analysis.indicators.close, 2)}</span>
          <span>综合评分 {formatNumber(analysis.total_score, 1)}</span>
        </div>
        <p>{analysis.signal.detail}</p>
        <div className="long-term-chart-tags">
          {analysis.patterns.length > 0 ? analysis.patterns.map((pattern, index) => (
            <span className={pattern.direction} key={`${pattern.name}-${index}`}>
              {pattern.name} · {pattern.active
                ? pattern.direction === 'bullish' ? '已突破' : pattern.direction === 'bearish' ? '已破位' : '已确认'
                : '构筑中'}
            </span>
          )) : <span className="muted">未识别到形态</span>}
        </div>
      </div>
      <div className="long-term-chart">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={isTrend ? '中长期走势草图与形态颈线' : '日K线图与形态颈线'}>
          <defs>
            <linearGradient id="long-term-area" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#5cc8ab" stopOpacity="0.26" />
              <stop offset="100%" stopColor="#5cc8ab" stopOpacity="0" />
            </linearGradient>
          </defs>
          {priceTicks.map((value) => (
            <g key={`tick-${value}`}>
              <line className="lt-grid-line" x1={left} x2={width - right} y1={y(value)} y2={y(value)} />
              <text className="lt-axis-price" x={left - 6} y={y(value) + 3} textAnchor="end">{formatNumber(value, 2)}</text>
            </g>
          ))}
          {isTrend ? (
            <>
              <path className="lt-chart-area" d={areaPath} fill="url(#long-term-area)" />
              <polyline className="lt-chart-line" points={linePoints} />
            </>
          ) : (
            points.map((point, index) => {
              const open = point.open ?? point.close
              const close = point.close
              const high = point.high ?? Math.max(open, close)
              const low = point.low ?? Math.min(open, close)
              const rising = close >= open
              const center = x(index)
              const bodyTop = y(Math.max(open, close))
              const bodyHeight = Math.max(1, Math.abs(y(open) - y(close)))
              return (
                <g key={`k-${point.trade_date}`} className={rising ? 'lt-k-up' : 'lt-k-down'}>
                  <line className="lt-k-wick" x1={center} x2={center} y1={y(high)} y2={y(low)} />
                  <rect className="lt-k-body" x={center - barWidth / 2} y={bodyTop} width={barWidth} height={bodyHeight} />
                </g>
              )
            })
          )}
          {necklines.map(({ pattern, lineY, labelY }) => (
            <g key={`${pattern.name}-${pattern.confirmed_at}`}>
              <line
                className={`lt-chart-neckline ${pattern.direction}`}
                x1={left}
                x2={width - right}
                y1={lineY}
                y2={lineY}
              />
              <text
                className={`lt-chart-neckline-label ${pattern.direction}`}
                x={width - right + 8}
                y={labelY + 3}
              >
                {pattern.name} {formatNumber(pattern.neckline, 2)}
              </text>
            </g>
          ))}
          {patternShapes.map((shape) => (
            <g key={`shape-${shape.key}`}>
              <polyline className={`lt-pattern-shape ${shape.direction}`} points={shape.points} />
              <text className={`lt-pattern-label ${shape.direction}`} x={shape.labelX} y={shape.labelY} textAnchor="middle">
                {shape.name}
              </text>
            </g>
          ))}
          {pivots.map((pivot) => {
            const index = indexByDate.get(pivot.pivot_date)
            if (index === undefined) return null
            const cx = x(index)
            const cy = y(pivot.price)
            return pivot.kind === 'high'
              ? <polygon key={`${pivot.kind}-${pivot.pivot_date}`} className="lt-pivot-high" points={`${cx},${cy - 5} ${cx - 4},${cy + 2} ${cx + 4},${cy + 2}`} />
              : <polygon key={`${pivot.kind}-${pivot.pivot_date}`} className="lt-pivot-low" points={`${cx},${cy + 5} ${cx - 4},${cy - 2} ${cx + 4},${cy - 2}`} />
          })}
          {markers.map((pattern, index) => {
            const pointIndex = indexByDate.get(pattern.confirmed_at) ?? 0
            return (
              <g key={`${pattern.name}-${pattern.confirmed_at}-${index}`}>
                <circle
                  className={`candlestick-marker ${pattern.direction}`}
                  cx={x(pointIndex)}
                  cy={y(points[pointIndex].close)}
                  r="4"
                />
                <text
                  className={`candlestick-marker-label ${pattern.direction}`}
                  x={x(pointIndex)}
                  y={y(points[pointIndex].close) - 9}
                  textAnchor="middle"
                >
                  {pattern.name}
                </text>
              </g>
            )
          })}
          {lastIndex >= 0 && <circle className="lt-chart-last" cx={x(lastIndex)} cy={y(points[lastIndex].close)} r="3" />}
          <text className="lt-axis-label" x={left} y={height - 8} textAnchor="start">{points[0].trade_date}</text>
          <text className="lt-axis-label" x={x(Math.floor(lastIndex / 2))} y={height - 8} textAnchor="middle">{points[Math.floor(lastIndex / 2)].trade_date}</text>
          <text className="lt-axis-label" x={x(lastIndex)} y={height - 8} textAnchor="end">{points[lastIndex].trade_date}</text>
        </svg>
        <div className="chart-legend">
          {isTrend ? (
            <>
              <span><i className="legend-close" />收盘价</span>
              <span><i className="legend-bullish" />看涨颈线</span>
              <span><i className="legend-bearish" />看跌颈线</span>
              <span><i className="legend-pattern" />形态轮廓</span>
              <span><i className="legend-pivot" />已确认 Pivot</span>
            </>
          ) : (
            <>
              <span><i className="legend-k-up" />阳线</span>
              <span><i className="legend-k-down" />阴线</span>
              <span><i className="legend-bullish" />看涨颈线</span>
              <span><i className="legend-bearish" />看跌颈线</span>
              <span><i className="legend-pivot" />口诀确认</span>
            </>
          )}
        </div>
      </div>
    </section>
  )
}

function TrendGrid({ trends }: { trends: StrategyAnalysis['trends'] }) {
  return (
    <div className="long-term-trends">
      {(['monthly', 'weekly', 'daily'] as const).map((key) => {
        const trend = trends[key]
        return (
          <div className={`long-term-trend ${trend.trend}`} key={key}>
            <span>{longTermTrendLabels[key]}</span>
            <strong>{trend.trend === 'up' ? '上升' : trend.trend === 'down' ? '下降' : '震荡'}</strong>
            <small>MA {formatNumber(trend.ma_fast, 2)} / {formatNumber(trend.ma_slow, 2)}</small>
            <small>斜率 {trend.slope_pct === null ? '—' : `${formatNumber(trend.slope_pct, 2)}%`} · {trend.as_of ?? '数据不足'}</small>
          </div>
        )
      })}
    </div>
  )
}

function FactorBars({
  scores,
  meta,
}: {
  scores: Record<string, number>
  meta: { key: string; label: string; max: number; color: string }[]
}) {
  return (
    <div className="factor-bars">
      {meta.map((factor) => {
        const score = scores[factor.key] ?? 0
        return (
          <div className="factor-row long-term-factor-row" key={factor.key}>
            <span>{factor.label}</span>
            <div className="factor-track"><i className="factor-fill" style={{ width: `${Math.max(0, Math.min(score / factor.max * 100, 100))}%`, background: factor.color }} /></div>
            <strong>{formatNumber(score, 1)}/{factor.max}</strong>
          </div>
        )
      })}
    </div>
  )
}

function PatternCards({ patterns, mode }: { patterns: StrategyPattern[]; mode: ResearchMode }) {
  if (patterns.length === 0) {
    return mode === 'trend'
      ? <EmptyState title="暂未识别到形态" detail="当前已确认 Pivot 未构成基础反转或楔形形态。" />
      : <EmptyState title="暂未识别到形态口诀" detail="当前K线组合与经典形态未触发，继续观察量价变化。" />
  }
  return (
    <div className="long-term-patterns">
      {patterns.map((pattern, index) => (
        <div className={`long-term-pattern ${pattern.direction}`} key={`${pattern.name}-${index}`}>
          <div>
            <span className="long-term-pattern-title">
              <PatternSketch name={pattern.name} direction={pattern.direction} />
              <strong>{pattern.name}</strong>
            </span>
            <span className={`long-term-tag ${pattern.active ? 'active' : ''}`}>
              {mode === 'trend'
                ? pattern.active ? (pattern.direction === 'bullish' ? '已突破' : '已破位') : '构筑中'
                : `${pattern.direction === 'bullish' ? '看涨' : pattern.direction === 'bearish' ? '看跌' : '中性'} · 强度 ${pattern.strength ?? '—'}`}
            </span>
          </div>
          {mode === 'candlestick' && pattern.mnemonic && <p className="candlestick-mnemonic">「{pattern.mnemonic}」</p>}
          <p>{pattern.detail}</p>
          <small>
            {mode === 'trend'
              ? `颈线 ${formatNumber(pattern.neckline, 2)} · 确认日 ${pattern.confirmed_at}`
              : `${pattern.kind === 'price' ? '价格形态' : 'K线组合'} · ${pattern.confirmed_at}${pattern.neckline === null ? '' : ` · 颈线 ${formatNumber(pattern.neckline, 2)}`}`}
          </small>
        </div>
      ))}
    </div>
  )
}

function PivotTable({ pivots }: { pivots: LongTermPivot[] }) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead><tr><th>类型</th><th>Pivot 日期</th><th>确认日期</th><th>价格</th></tr></thead>
        <tbody>
          {[...pivots].reverse().map((pivot) => (
            <tr key={`${pivot.kind}-${pivot.pivot_date}`}>
              <td><span className={`long-term-pivot-tag ${pivot.kind}`}>{pivot.kind === 'high' ? '高点' : '低点'}</span></td>
              <td className="date-cell">{pivot.pivot_date}</td>
              <td className="date-cell">{pivot.confirmed_at}</td>
              <td>{formatNumber(pivot.price, 2)}</td>
            </tr>
          ))}
          {pivots.length === 0 && <tr><td colSpan={4}><EmptyState title="暂无已确认 Pivot" detail="需要更多日线形成分形高低点。" /></td></tr>}
        </tbody>
      </table>
    </div>
  )
}

function StrategyBacktestSection({
  backtest,
  title,
  emptyDetail,
}: {
  backtest: LongTermBacktest
  title: string
  emptyDetail: string
}) {
  return (
    <>
      <section className="backtest-summary">
        <BacktestStat label="期末权益" value={formatMoney(backtest.ending_equity)} detail={[backtest.instrument_name ?? (backtest.symbol ? `结果标的 ${backtest.symbol}` : null), `${formatMoney(backtest.initial_capital)} 起步`].filter(Boolean).join(' · ')} tone="neutral" />
        <BacktestStat label="总收益" value={`${backtest.total_return_pct >= 0 ? '+' : ''}${formatNumber(backtest.total_return_pct)}%`} detail={`${backtest.trade_count} 笔已完成交易`} tone={backtest.total_return_pct >= 0 ? 'positive' : 'negative'} />
        <BacktestStat label="年化收益" value={`${backtest.annualized_return_pct >= 0 ? '+' : ''}${formatNumber(backtest.annualized_return_pct)}%`} detail="按自然日折算" tone={backtest.annualized_return_pct >= 0 ? 'positive' : 'negative'} />
        <BacktestStat label="最大回撤" value={`${formatNumber(backtest.max_drawdown_pct)}%`} detail="按每日收盘权益" tone="negative" />
        <BacktestStat label="胜率" value={backtest.win_rate_pct === null ? '—' : `${formatNumber(backtest.win_rate_pct)}%`} detail={`${backtest.trade_count} 笔交易`} tone="neutral" />
        <BacktestStat label="盈亏比" value={backtest.profit_factor === null ? '—' : `${formatNumber(backtest.profit_factor)} : 1`} detail={`入场 ≥ ${backtest.entry_score} / 离场 < ${backtest.exit_score}`} tone="neutral" />
      </section>

      <section className="panel trade-panel">
        <PanelHeading title={title} subtitle={backtest.execution} />
        <div className="table-scroll">
          <table className="data-table">
            <thead><tr><th>开仓日</th><th>平仓日</th><th>买入价</th><th>卖出价</th><th>数量</th><th>收益</th><th>回报率</th><th>离场原因</th></tr></thead>
            <tbody>
              {backtest.trades.map((trade, index) => (
                <tr key={`${trade.entry_date}-${trade.exit_date}-${index}`}>
                  <td className="date-cell">{trade.entry_date}</td>
                  <td className="date-cell">{trade.exit_date}</td>
                  <td>{formatNumber(trade.entry_price, 2)}</td>
                  <td>{formatNumber(trade.exit_price, 2)}</td>
                  <td>{formatNumber(trade.quantity, 0)}</td>
                  <td className={trade.pnl >= 0 ? 'text-positive' : 'text-negative'}>{formatMoney(trade.pnl)}</td>
                  <td className={trade.return_pct >= 0 ? 'text-positive' : 'text-negative'}>{trade.return_pct >= 0 ? '+' : ''}{formatNumber(trade.return_pct)}%</td>
                  <td><span className="reason-pill">{trade.exit_reason}</span></td>
                </tr>
              ))}
              {backtest.trades.length === 0 && <tr><td colSpan={8}><EmptyState title="回测期内没有完成交易" detail={emptyDetail} /></td></tr>}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

function resultSymbolLabel(
  analysis: StrategyAnalysis,
  symbol: string,
  stockName: string | null,
  stockNames: Record<string, string | null>,
): string {
  return describeResultSymbol(
    analysis.symbol,
    analysis.stock_name,
    analysis.instrument_name,
    analysis.symbol ? stockNames[analysis.symbol] : null,
    analysis.symbol === symbol ? stockName : null,
  )
}

function LongTermView({
  symbol,
  stockName,
  stockNames,
}: {
  symbol: string
  stockName: string | null
  stockNames: Record<string, string | null>
}) {
  const [mode, setMode] = useState<ResearchMode>('trend')
  const [capital, setCapital] = useState('100000')
  const [riskPct, setRiskPct] = useState('1')
  const [atrMultiple, setAtrMultiple] = useState('2')
  const [maxPositionPct, setMaxPositionPct] = useState('30')
  const [entryScore, setEntryScore] = useState('70')
  const [exitScore, setExitScore] = useState('45')
  const [trendAnalysis, setTrendAnalysis] = useState<StrategyAnalysis | null>(
    () => loadLongTermResult(longTermAnalysisStorageKey, isStrategyAnalysis),
  )
  const [trendBacktest, setTrendBacktest] = useState<LongTermBacktest | null>(
    () => loadLongTermResult(longTermBacktestStorageKey, isLongTermBacktest),
  )
  const [candleAnalysis, setCandleAnalysis] = useState<StrategyAnalysis | null>(
    () => loadLongTermResult(candlestickAnalysisStorageKey, isStrategyAnalysis),
  )
  const [candleBacktest, setCandleBacktest] = useState<LongTermBacktest | null>(
    () => loadLongTermResult(candlestickBacktestStorageKey, isLongTermBacktest),
  )
  const [indices, setIndices] = useState<IndexOption[]>([])
  const [indexCode, setIndexCode] = useState(() => {
    try {
      return window.localStorage.getItem(longTermIndexStorageKey) ?? ''
    } catch {
      return ''
    }
  })
  const [busy, setBusy] = useState<'analysis' | 'backtest' | null>(null)
  const [error, setError] = useState('')

  const isTrend = mode === 'trend'
  const analysis = isTrend ? trendAnalysis : candleAnalysis
  const backtest = isTrend ? trendBacktest : candleBacktest
  const isIndex = isTrend && indexCode !== ''
  const targetCode = isIndex ? indexCode : symbol
  const targetName = isIndex ? indices.find((item) => item.code === indexCode)?.name ?? null : stockName
  const modeLabel = isTrend ? '中长期' : 'K线形态'

  useEffect(() => {
    let active = true
    request<IndexOptionList>('/api/long-term/indices')
      .then((data) => {
        if (active) setIndices(data.indices)
      })
      .catch(() => {
        if (active) setIndices([])
      })
    return () => {
      active = false
    }
  }, [])

  function validate(): string | null {
    if (!isIndex && !symbol) return '请先在右上角选择标的，或选择要分析的大盘指数'
    if (!(Number(capital) > 0)) return '初始资金必须为正数'
    if (!(Number(riskPct) > 0 && Number(riskPct) <= 10)) return '单笔风险需在 0-10% 之间'
    if (!(Number(atrMultiple) > 0 && Number(atrMultiple) <= 10)) return 'ATR 倍数需在 0-10 之间'
    if (!(Number(maxPositionPct) > 0 && Number(maxPositionPct) <= 100)) return '仓位上限需在 0-100% 之间'
    if (!(Number(entryScore) >= 0 && Number(entryScore) <= 100)) return '买入评分需在 0-100 之间'
    if (!(Number(exitScore) >= 0 && Number(exitScore) <= 100)) return '卖出评分需在 0-100 之间'
    return null
  }

  function buildQuery(extra?: Record<string, string>): string {
    const params: Record<string, string> = {
      initial_capital: capital,
      risk_pct: String(Number(riskPct) / 100),
      atr_multiple: atrMultiple,
      max_position_pct: String(Number(maxPositionPct) / 100),
      ...extra,
    }
    if (isIndex) {
      params.code = indexCode
    } else {
      params.symbol = symbol
    }
    return new URLSearchParams(params).toString()
  }

  function endpoint(kind: 'analyze' | 'backtest'): string {
    return `${isTrend ? '/api/long-term' : '/api/candlestick'}/${kind}${isIndex ? '-index' : ''}`
  }

  function changeIndex(value: string) {
    setIndexCode(value)
    try {
      window.localStorage.setItem(longTermIndexStorageKey, value)
    } catch {
      // Ignore storage failures; selection still works for this session.
    }
  }

  async function runAnalysis() {
    const message = validate()
    if (message) {
      setError(message)
      return
    }
    const trendMode = isTrend
    setBusy('analysis')
    setError('')
    try {
      const result = await request<StrategyAnalysis>(`${endpoint('analyze')}?${buildQuery()}`)
      if (trendMode) {
        setTrendAnalysis(result)
        saveLongTermResult(longTermAnalysisStorageKey, targetCode, result)
      } else {
        setCandleAnalysis(result)
        saveLongTermResult(candlestickAnalysisStorageKey, targetCode, result)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : `${modeLabel}分析失败`)
    } finally {
      setBusy(null)
    }
  }

  async function runBacktest() {
    const message = validate()
    if (message) {
      setError(message)
      return
    }
    const trendMode = isTrend
    setBusy('backtest')
    setError('')
    try {
      const result = await request<LongTermBacktest>(`${endpoint('backtest')}?${buildQuery({ entry_score: entryScore, exit_score: exitScore, cost_rate: '0.001' })}`)
      if (trendMode) {
        setTrendBacktest(result)
        saveLongTermResult(longTermBacktestStorageKey, targetCode, result)
      } else {
        setCandleBacktest(result)
        saveLongTermResult(candlestickBacktestStorageKey, targetCode, result)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : `${modeLabel}回测失败`)
    } finally {
      setBusy(null)
    }
  }

  const signalTone = analysis?.signal.action === 'buy_watch' ? 'positive' : analysis?.signal.action === 'exit' ? 'negative' : 'neutral'
  const bullishCount = analysis?.patterns.filter((pattern) => pattern.direction === 'bullish').length ?? 0
  const bearishCount = analysis?.patterns.filter((pattern) => pattern.direction === 'bearish').length ?? 0
  const symbolLabel = analysis ? resultSymbolLabel(analysis, symbol, stockName, stockNames) : ''

  return (
    <>
      <section className="panel backtest-controls">
        <div className="backtest-control-copy">
          <span className="toolbar-icon violet-bg"><Icon name={isTrend ? 'chart' : 'scan'} /></span>
          <div>
            <h3>{isTrend ? '中长期策略参数' : 'K线形态口诀参数'}</h3>
            <p>{targetCode
              ? `${targetCode} ${targetName ?? ''} · ${isTrend ? (isIndex ? '大盘指数日线' : '个股日线') : '个股日线'} · ${isTrend ? '月/周/日趋势 + 已确认 Pivot + 六因子评分' : '单/双/三根K线组合 + 经典形态口诀 + 六因子评分'}`
              : '请先在右上角选择标的，或选择大盘指数'}</p>
            <div className="research-mode-tabs" role="tablist" aria-label="研究模式">
              <button role="tab" aria-selected={isTrend} className={isTrend ? 'active' : ''} onClick={() => { setMode('trend'); setEntryScore((current) => current === '60' ? '70' : current) }}>中长期趋势</button>
              <button role="tab" aria-selected={!isTrend} className={!isTrend ? 'active' : ''} onClick={() => { setMode('candlestick'); setEntryScore((current) => current === '70' ? '60' : current) }}>K线形态口诀</button>
            </div>
          </div>
        </div>
        <div className="control-fields">
          {isTrend && (
            <label>分析对象
              <select value={indexCode} onChange={(event) => changeIndex(event.target.value)}>
                <option value="">个股 · {symbol || '未选择'}</option>
                {indices.map((item) => (
                  <option key={item.code} value={item.code}>{item.name} · {item.code}</option>
                ))}
              </select>
            </label>
          )}
          <label>初始资金 <span className="input-with-prefix"><i>¥</i><input type="number" min="1" value={capital} onChange={(event) => setCapital(event.target.value)} /></span></label>
          <label>单笔风险 %<input type="number" min="0.1" max="10" step="0.1" value={riskPct} onChange={(event) => setRiskPct(event.target.value)} /></label>
          <label>ATR 倍数<input type="number" min="0.5" max="10" step="0.1" value={atrMultiple} onChange={(event) => setAtrMultiple(event.target.value)} /></label>
          <label>仓位上限 %<input type="number" min="1" max="100" step="1" value={maxPositionPct} onChange={(event) => setMaxPositionPct(event.target.value)} /></label>
          <label>买入评分<input type="number" min="0" max="100" step="1" value={entryScore} onChange={(event) => setEntryScore(event.target.value)} /></label>
          <label>卖出评分<input type="number" min="0" max="100" step="1" value={exitScore} onChange={(event) => setExitScore(event.target.value)} /></label>
          <button className="button button-ghost" onClick={() => void runAnalysis()} disabled={busy !== null || !targetCode}><Icon name="scan" />{busy === 'analysis' ? '分析中…' : '运行分析'}</button>
          <button className="button button-primary" onClick={() => void runBacktest()} disabled={busy !== null || !targetCode}><Icon name="chart" />{busy === 'backtest' ? '回测中…' : '运行回测'}</button>
        </div>
        <div className="strategy-note">
          {isTrend
            ? <><span>周期</span>月线 / 周线 / 日线 <i /><span>Pivot</span>确认后才生效 <i /><span>成交</span>收盘信号 · 次日开盘</>
            : <><span>形态</span>单/双/三根K线 + 经典形态 <i /><span>评分</span>形态20·趋势20·量能20·支撑15·动能15·多周期10 <i /><span>成交</span>收盘信号 · 次日开盘</>}
        </div>
      </section>

      {error && <div className="notice notice-error" role="alert"><strong>操作未完成</strong><span>{error}</span><button onClick={() => setError('')} aria-label="关闭错误">×</button></div>}
      {analysis?.instrument_type === 'index' && analysis.data_source_warning && (
        <div className="notice notice-warning" role="status"><strong>备用数据源</strong><span>{analysis.data_source_warning}</span></div>
      )}

      {analysis && (
        <>
          <section className="backtest-summary">
            <BacktestStat label="综合评分" value={formatNumber(analysis.total_score, 1)} detail={[symbolLabel || null, `${analysis.bar_count} 根日线`, analysis.as_of_date].filter(Boolean).join(' · ')} tone={analysis.total_score >= 70 ? 'positive' : analysis.total_score < 45 ? 'negative' : 'neutral'} />
            <BacktestStat label="操作信号" value={analysis.signal.title} detail={analysis.signal.detail} tone={signalTone} />
            {isTrend
              ? <BacktestStat label="周期共振" value={`${analysis.signal.up_timeframes} / 3`} detail="月线、周线、日线向上数量" tone={analysis.signal.up_timeframes >= 2 ? 'positive' : 'neutral'} />
              : <BacktestStat label="形态统计" value={`${bullishCount} 涨 / ${bearishCount} 跌`} detail={`共识别 ${analysis.patterns.length} 个形态`} tone={bullishCount > bearishCount ? 'positive' : bearishCount > bullishCount ? 'negative' : 'neutral'} />}
            {isTrend && analysis.instrument_type === 'index'
              ? <BacktestStat label="模拟仓位" value={`${formatNumber(analysis.position.position_pct, 1)}%`} detail={`模拟市值 ${formatMoney(analysis.position.position_value)} · 按指数点位测算`} tone="neutral" />
              : <BacktestStat label="建议仓位" value={`${formatNumber(analysis.position.suggested_quantity, 0)} 股`} detail={`${formatMoney(analysis.position.position_value)} · 占总资金 ${formatNumber(analysis.position.position_pct, 1)}%`} tone="neutral" />}
            <BacktestStat
              label={isIndex ? '止损点位' : '止损价'}
              value={formatNumber(analysis.position.stop_price, 2)}
              detail={isTrend
                ? `ATR ${formatNumber(analysis.position.atr14, 2)} · 2×ATR 风险`
                : `ATR ${formatNumber(analysis.position.atr14, 2)} · 风险预算 ${formatMoney(analysis.position.risk_budget)}`}
              tone="negative"
            />
            <BacktestStat
              label={isTrend ? 'RSI / ATR' : 'RSI / 量比'}
              value={isTrend
                ? `${formatNumber(analysis.indicators.rsi14, 1)} / ${formatNumber(analysis.indicators.atr_pct, 2)}%`
                : `${formatNumber(analysis.indicators.rsi14, 1)} / ${formatNumber(analysis.indicators.volume_ratio, 2)}`}
              detail={`MACD 柱 ${formatNumber(analysis.indicators.macd_hist, 3)}`}
              tone="neutral"
            />
          </section>

          <StrategyChartPanel analysis={analysis} mode={mode} />

          <section className="content-grid">
            <div className="panel">
              <PanelHeading
                title={isTrend ? '多周期趋势与因子' : '多周期趋势与六因子'}
                subtitle={isTrend ? '仅使用已收盘完成周期，避免未来函数' : '形态 20 / 趋势 20 / 量能 20 / 支撑 15 / 动能 15 / 多周期 10'}
              />
              <TrendGrid trends={analysis.trends} />
              <FactorBars scores={analysis.factor_scores} meta={isTrend ? longTermFactorMeta : candlestickFactorMeta} />
              <div className="metric-grid">
                <Metric label="收盘价" value={formatNumber(analysis.indicators.close, 2)} />
                <Metric label="MA20 / MA60" value={`${formatNumber(analysis.indicators.ma20, 2)} / ${formatNumber(analysis.indicators.ma60, 2)}`} />
                {isTrend ? (
                  <>
                    <Metric label="量比" value={formatNumber(analysis.indicators.volume_ratio, 2)} />
                    <Metric label="20日收益" value={`${formatNumber(analysis.indicators.return_20d, 2)}%`} />
                  </>
                ) : (
                  <>
                    <Metric label="60日区间位置" value={analysis.indicators.range_pos_60 === null ? '—' : `${formatNumber((analysis.indicators.range_pos_60 ?? 0) * 100, 1)}%`} />
                    <Metric label="MACD DIF / DEA" value={`${formatNumber(analysis.indicators.macd_dif, 3)} / ${formatNumber(analysis.indicators.macd_dea, 3)}`} />
                  </>
                )}
              </div>
            </div>

            <div className="panel">
              <PanelHeading
                title={isTrend ? '形态与已确认 Pivot' : '形态与口诀'}
                subtitle={isTrend ? '形态确认日之后才纳入判断' : '形态确认后再纳入判断，口诀说明应对方式'}
              />
              <PatternCards patterns={analysis.patterns} mode={mode} />
              {isTrend && <PivotTable pivots={analysis.pivots ?? []} />}
            </div>
          </section>
        </>
      )}

      {backtest && (
        <StrategyBacktestSection
          backtest={backtest}
          title={`${modeLabel}逐笔交易`}
          emptyDetail={isTrend ? '评分与趋势条件未同时触发，或数据区间不足。' : '口诀评分与趋势条件未同时触发，或数据区间不足。'}
        />
      )}

      {!analysis && !backtest && (
        <div className="empty-backtest">
          <div className="empty-chart"><Icon name={isTrend ? 'chart' : 'scan'} /></div>
          <h3>{isTrend ? '运行一次中长期分析' : '运行一次K线形态口诀分析'}</h3>
          <p>{isTrend
            ? '选择个股或大盘指数后，系统会计算月/周/日趋势、ATR/RSI/MACD、已确认 Pivot、经典形态、六因子评分与建议仓位。'
            : '系统会识别锤子线、吞没、早晨之星、红三兵、缺口等K线组合，并复用W底、头肩、三角形、旗形、箱体等经典形态，给出六因子评分与仓位建议。'}</p>
          <div className="empty-backtest-tags">
            {isTrend
              ? <><span>多周期趋势</span><span>已确认 Pivot</span><span>六因子评分</span><span>ATR 仓位</span></>
              : <><span>单/双/三根K线</span><span>经典形态口诀</span><span>六因子评分</span><span>ATR 仓位</span></>}
          </div>
        </div>
      )}
    </>
  )
}

function StockAgentView({ symbol, stockName }: { symbol: string; stockName: string | null }) {
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [status, setStatus] = useState<StockAgentStatus | null>(null)
  const [result, setResult] = useState<StockAgentResult | null>(() => loadLongTermResult(stockAgentStorageKey, isStockAgentResult))
  const visibleResult = result && result.symbol === symbol ? result : null

  useEffect(() => {
    let active = true
    request<StockAgentStatus>('/api/stock-agent/status')
      .then((data) => {
        if (active) setStatus(data)
      })
      .catch(() => {
        if (active) setStatus(null)
      })
    return () => {
      active = false
    }
  }, [])

  async function runAnalysis() {
    if (!symbol) {
      setError('请先在右上角选择要分析的股票')
      return
    }
    setBusy(true)
    setError('')
    try {
      const data = await request<StockAgentResult>('/api/stock-agent/analyze', {
        method: 'POST',
        body: JSON.stringify({ symbol, question: question.trim() || null, provider: 'glm' }),
      })
      setResult(data)
      saveLongTermResult(stockAgentStorageKey, symbol, data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'AI 分析失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <section className="panel agent-controls">
        <div className="agent-controls-head">
          <div className="backtest-control-copy">
            <span className="toolbar-icon violet-bg"><Icon name="ai" /></span>
            <div>
              <h3>AI 个股分析</h3>
              <p>{symbol ? `${symbol} ${stockName ?? ''} · 本地日线与策略结果，60 分钟行情按需获取` : '请先在右上角选择标的'}</p>
            </div>
          </div>
          <div className="agent-controls-actions">
            <span className="agent-chip ready">模型 智谱 GLM{status ? ` · ${status.glm.model}` : ''}</span>
            <button className="button button-primary" onClick={() => void runAnalysis()} disabled={busy || !symbol}>
              <Icon name="ai" />{busy ? '分析中…' : '开始分析'}
            </button>
          </div>
        </div>
        <label className="agent-question">分析问题（可选）
          <textarea
            rows={2}
            maxLength={1000}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="例如：当前是否适合加仓？主要风险是什么？"
          />
        </label>
        <div className="agent-meta">
          <span className="agent-chip">标的 {symbol || '未选择'}{stockName ? ` · ${stockName}` : ''}</span>
          {status && <span className={`agent-chip ${status.glm.configured ? 'ready' : 'muted'}`}>智谱 GLM {status.glm.configured ? '已配置' : '未配置密钥'}</span>}
          <span className="agent-chip muted">价格：元 · 成交量：手 · 比例：%</span>
        </div>
      </section>

      {error && <div className="notice notice-error" role="alert"><strong>分析未完成</strong><span>{error}</span><button onClick={() => setError('')} aria-label="关闭错误">×</button></div>}

      {visibleResult && (
        <>
          <section className="backtest-summary">
            <BacktestStat label="分析标的" value={visibleResult.name ?? visibleResult.symbol} detail={`数据截止 ${visibleResult.as_of_date}`} tone="neutral" />
            <BacktestStat label="模型来源" value={visibleResult.provider_label} detail={visibleResult.model} tone="neutral" />
            <BacktestStat label="数据提示" value={`${visibleResult.warnings.length} 条`} detail={visibleResult.warnings[0] ?? '所有策略结果均可用'} tone={visibleResult.warnings.length ? 'negative' : 'positive'} />
          </section>

          <section className="panel agent-panel">
            <div className="panel-heading">
              <div>
                <h3>分析结论</h3>
                <p>由大模型基于下方数据快照生成，仅供研究参考，不构成投资建议。</p>
              </div>
            </div>
            <div className="agent-answer">{renderAgentAnswer(visibleResult.content)}</div>
          </section>

          <details className="panel agent-context">
            <summary>查看发送给模型的数据快照</summary>
            <pre>{visibleResult.context_markdown}</pre>
          </details>
        </>
      )}

      {!visibleResult && (
        <div className="empty-backtest">
          <div className="empty-chart"><Icon name="ai" /></div>
          <h3>运行一次 AI 个股分析</h3>
          <p>系统会把本地日线、BIAS乖离率三类信号与综合评分、六因子评分、中长期趋势与K线形态，以及多周期共振交易（日线 + 60分钟条件检查）整理成带单位的数据快照，再交给智谱 GLM-4-Flash（免费）归纳。</p>
        </div>
      )}
    </>
  )
}

function BacktestChart({ data, title = '布林带与交易信号' }: { data: BacktestChartPoint[]; title?: string }) {
  const width = 900
  const height = 280
  const validValues = data.flatMap((point) => [point.close, point.mb, point.ub, point.lb, point.buy_price, point.sell_price]).filter((value): value is number => value !== null && Number.isFinite(value))
  const min = Math.min(...validValues)
  const max = Math.max(...validValues)
  const range = max - min || 1
  const x = (index: number) => 35 + index / Math.max(data.length - 1, 1) * (width - 70)
  const y = (value: number) => 15 + (max - value) / range * (height - 45)
  const line = (key: 'close' | 'mb' | 'ub' | 'lb') => data
    .map((point, index) => point[key] === null ? null : `${x(index)},${y(point[key] as number)}`)
    .filter((point): point is string => point !== null)
    .join(' ')
  return (
    <section className="panel backtest-chart-panel">
      <PanelHeading title={title} subtitle={`${data[0]?.trade_date} 至 ${data[data.length - 1]?.trade_date}`} />
      <div className="backtest-chart">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="收盘价、布林带、买卖点回测图">
          {data.some((point) => point.ub !== null) && <polyline className="chart-band" points={line('ub')} />}
          {data.some((point) => point.lb !== null) && <polyline className="chart-band" points={line('lb')} />}
          {data.some((point) => point.mb !== null) && <polyline className="chart-mid" points={line('mb')} />}
          <polyline className="chart-close" points={line('close')} />
          {data.map((point, index) => point.buy ? <circle key={`buy-${point.trade_date}-${index}`} className="chart-buy" cx={x(index)} cy={y(point.buy_price ?? point.close)} r="4" /> : null)}
          {data.map((point, index) => point.sell ? <circle key={`sell-${point.trade_date}-${index}`} className="chart-sell" cx={x(index)} cy={y(point.sell_price ?? point.close)} r="4" /> : null)}
        </svg>
        <div className="chart-legend"><span><i className="legend-close" />收盘价</span>{data.some((point) => point.mb !== null) && <><span><i className="legend-band" />布林上/下轨</span><span><i className="legend-mid" />中轨</span></>}<span><i className="legend-buy" />买入成交</span><span><i className="legend-sell" />卖出成交</span></div>
      </div>
    </section>
  )
}

function MtfAdvicePanel({ advice }: { advice: MtfAdvice | null }) {
  if (!advice) {
    return (
      <div className="empty-backtest">
        <div className="empty-chart"><Icon name="chart" /></div>
        <h3>运行一次多周期分析</h3>
        <p>分析使用本地日线和按需获取的分钟线；首次使用前请先同步至少60个交易日日线。</p>
      </div>
    )
  }

  return (
    <section className="panel today-advice">
      <div className="today-advice-heading">
        <strong>{advice.title}</strong>
        <span>{advice.symbol} · {advice.signal_date} · 收盘 {formatNumber(advice.close, 3)}</span>
      </div>
      <p>{advice.detail}</p>
      <div className="today-advice-meta">
        <span>日线缓存至 {advice.daily_data_date}</span>
        <span>已用K线：日线 {advice.timeframes.daily_bars} / 60M {advice.timeframes.hourly_bars}</span>
        <span>持仓 {formatNumber(advice.position_quantity, 0)} 股</span>
        {advice.suggested_quantity > 0 && <span>人工前置核验通过后参考试探仓 {formatNumber(advice.suggested_quantity, 0)} 股</span>}
      </div>
      <div className="today-advice-checks">
        {advice.checks.map((check) => (
          <div
            className={`advice-check ${check.passed === null ? 'informational' : check.passed ? 'passed' : 'failed'}`}
            key={check.name}
          >
            <strong><span>{check.name}</span><i>{check.passed === null ? '待核验' : check.passed ? '通过' : '未通过'}</i></strong>
            <span>{check.description}</span>
          </div>
        ))}
      </div>
      <small>{advice.data_warning} {advice.execution}</small>
    </section>
  )
}

function BacktestStat({ label, value, detail, tone }: { label: string; value: string; detail: string; tone: string }) {
  return <article className="backtest-stat"><span>{label}</span><strong className={tone}>{value}</strong><small>{detail}</small></article>
}

function EmptyState({ title, detail }: { title: string; detail: string }) {
  return <div className="empty-state"><div className="empty-mark">—</div><strong>{title}</strong><p>{detail}</p></div>
}

export default App
