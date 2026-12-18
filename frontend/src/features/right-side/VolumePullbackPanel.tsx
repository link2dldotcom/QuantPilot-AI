import { useState } from 'react'
import { screenVolumePullback } from './api'
import type { VolumePullbackScreenResult } from './types'

function isScreenResult(value: unknown): value is VolumePullbackScreenResult {
  if (typeof value !== 'object' || value === null) return false
  const result = value as Partial<VolumePullbackScreenResult>
  return typeof result.as_of_date === 'string'
    && typeof result.stock_pool_count === 'number'
    && typeof result.scanned_count === 'number'
    && typeof result.buyable_count === 'number'
    && typeof result.watch_count === 'number'
    && Array.isArray(result.excluded_stocks)
    && Array.isArray(result.candidates)
}

function formatNumber(value: number, digits = 2): string {
  return value.toLocaleString('zh-CN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

export function VolumePullbackPanel() {
  const [result, setResult] = useState<VolumePullbackScreenResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function screenStocks() {
    setBusy(true)
    setError('')
    try {
      const response = await screenVolumePullback()
      if (!isScreenResult(response)) throw new Error('筛选接口返回的数据格式无效')
      setResult(response)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '本地股票池筛选失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel rsv-panel">
      <header className="rsv-head">
        <div>
          <h3>本地股票池买入 / 观察信号</h3>
          <p>可买入：最新日满足 T+1 转强确认；可观察：最新日满足回踩条件，等待次日确认。</p>
        </div>
        <button className="button button-primary" onClick={() => void screenStocks()} disabled={busy}>
          {busy ? '正在筛选本地股票…' : '筛选近期可买入股票'}
        </button>
      </header>

      <p className="rsv-note">
        仅使用本地股票池和已保存日线，不请求外部数据。结果按启动日涨幅与量比强度排序；
        信号基于最新已保存日线收盘，不代表盘中实时信号或保证可成交。
      </p>

      {busy && <p className="rsv-status" role="status">正在读取本地股票池与最新日线数据。</p>}
      {error && <div className="notice notice-error rsv-error" role="alert">{error}</div>}

      {result && (
        <>
          <p className="rsv-result-note">
            数据日：{result.as_of_date} · 股票池 {result.stock_pool_count} 只 · 有效数据 {result.scanned_count} 只 ·
            可买入 {result.buyable_count} 只 · 可观察 {result.watch_count} 只
          </p>
          {result.candidates.length > 0 ? (
            <div className="rs-table-wrap">
              <table className="rs-table rsv-candidates">
                <thead>
                  <tr>
                    <th>状态</th><th>股票</th><th>信号日</th><th>收盘价</th><th>回踩幅度</th>
                    <th>启动日</th><th>启动涨幅</th><th>启动量比</th>
                    <th>当日量比</th><th>当日换手率</th><th>强度</th>
                  </tr>
                </thead>
                <tbody>
                  {result.candidates.map((candidate) => (
                    <tr key={`${candidate.code}-${candidate.signal_date}`}>
                      <td>
                        <span className={`rsv-signal ${candidate.status}`}>
                          {candidate.status === 'buyable' ? '可买入' : '可观察'}
                        </span>
                      </td>
                      <td>{candidate.stock_name || candidate.code} <span className="rsv-code">{candidate.code}</span></td>
                      <td className="rs-date">{candidate.signal_date}</td>
                      <td>{formatNumber(candidate.close, 3)}</td>
                      <td>{formatNumber(candidate.pullback_pct)}%</td>
                      <td className="rs-date">{candidate.start_date}</td>
                      <td className="rs-positive">{formatNumber(candidate.start_return_pct)}%</td>
                      <td>{formatNumber(candidate.start_volume_ratio)}</td>
                      <td>{formatNumber(candidate.volume_ratio)}</td>
                      <td>{formatNumber(candidate.turnover_rate)}%</td>
                      <td>{formatNumber(candidate.strength, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="rs-empty">
              <h3>最新本地行情日没有可买入或可观察信号</h3>
              <p>请确认股票池行情已同步，且本地至少有62个交易日的有效 OHLCV 与换手率数据。</p>
            </div>
          )}

          {result.excluded_stocks.length > 0 && (
            <details className="rsv-excluded">
              <summary>未参与筛选的股票（{result.excluded_stocks.length}）</summary>
              <ul>
                {result.excluded_stocks.map((stock) => (
                  <li key={stock.code}>
                    <strong>{stock.name || stock.code}（{stock.code}）</strong>
                    <span>{stock.reason}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </section>
  )
}
