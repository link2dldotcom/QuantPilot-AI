import { request } from '../../services/api'
import type { BiasAnalysis, BiasBacktest, BiasBacktestParams } from './types'

export function analyzeBias(symbol: string, biasPeriod: number): Promise<BiasAnalysis> {
  const query = new URLSearchParams({
    symbol,
    bias_period: String(biasPeriod),
  })
  return request<BiasAnalysis>(`/api/bias/analyze?${query.toString()}`)
}

export function backtestBias(params: BiasBacktestParams): Promise<BiasBacktest> {
  const query = new URLSearchParams({
    symbol: params.symbol,
    signal_type: params.signalType,
    bias_period: String(params.biasPeriod),
    initial_capital: String(params.initialCapital),
    stop_loss_pct: String(params.stopLossPct),
    exit_rule: params.exitRule,
    exit_bias_threshold: String(params.exitBiasThreshold),
    cost_rate: String(params.costRate),
  })
  return request<BiasBacktest>(`/api/bias/backtest?${query.toString()}`)
}
