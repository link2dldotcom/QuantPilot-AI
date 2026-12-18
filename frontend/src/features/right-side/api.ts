import { request } from '../../services/api'
import type {
  RightSideAnalysis,
  RightSideBacktest,
  RightSideParams,
  VolumePullbackScreenResult,
} from './types'

function buildQuery(symbol: string, params: RightSideParams): string {
  return new URLSearchParams({
    symbol,
    initial_capital: String(params.initialCapital),
    stop_loss_pct: String(params.stopLossPct),
    vol_expand_ratio: String(params.volExpandRatio),
    vol_shrink_ratio: String(params.volShrinkRatio),
    position_pct: String(params.positionPct),
    cost_rate: '0.001',
  }).toString()
}

export function analyzeRightSide(symbol: string, params: RightSideParams): Promise<RightSideAnalysis> {
  return request<RightSideAnalysis>(`/api/right-side/analyze?${buildQuery(symbol, params)}`)
}

export function backtestRightSide(symbol: string, params: RightSideParams): Promise<RightSideBacktest> {
  return request<RightSideBacktest>(`/api/right-side/backtest?${buildQuery(symbol, params)}`)
}

export function screenVolumePullback(): Promise<VolumePullbackScreenResult> {
  return request<VolumePullbackScreenResult>('/api/right-side/portfolio-screen')
}
