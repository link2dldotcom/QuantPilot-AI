import { request } from '../../services/api'
import type { LeftSideAnalysis, LeftSideBacktest, LeftSideParams } from './types'

function buildQuery(symbol: string, params: LeftSideParams): string {
  return new URLSearchParams({
    symbol,
    initial_capital: String(params.initialCapital),
    bias_threshold: String(params.biasThreshold),
    rsi_oversold: String(params.rsiOversold),
    add_drop_pct: String(params.addDropPct),
    final_drop_pct: String(params.finalDropPct),
    max_loss_pct: String(params.maxLossPct),
    max_hold_days: String(params.maxHoldDays),
    position_pct: String(params.positionPct),
    cost_rate: '0.001',
    entry_mode: params.entryMode ?? 'combined',
  }).toString()
}

export function analyzeLeftSide(symbol: string, params: LeftSideParams): Promise<LeftSideAnalysis> {
  return request<LeftSideAnalysis>(`/api/left-side/analyze?${buildQuery(symbol, params)}`)
}

export function backtestLeftSide(symbol: string, params: LeftSideParams): Promise<LeftSideBacktest> {
  return request<LeftSideBacktest>(`/api/left-side/backtest?${buildQuery(symbol, params)}`)
}
