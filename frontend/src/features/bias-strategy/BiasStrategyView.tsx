import { useState } from 'react'
import { analyzeBias, backtestBias } from './api'
import type {
  BiasAnalysis,
  BiasBacktest,
  BiasPeriod,
  BiasSignalKey,
} from './types'
import './bias-strategy.css'

const SIGNALS: { key: BiasSignalKey; label: string }[] = [
  { key: 'BIAS_PULLBACK', label: '上涨趋势回踩' },
  { key: 'BIAS_OVERSOLD', label: '负乖离超跌' },
  { key: 'BIAS_DIVERGENCE', label: '底背离反转' },
]

function format(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return value.toLocaleString('zh-CN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

function formatMoney(value: number): string {
  return `${format(value)} 元`
}

export function BiasStrategyView({
  symbol,
  stockName,
}: {
  symbol: string
  stockName: string | null
}) {
  const [biasPeriod, setBiasPeriod] = useState<BiasPeriod>(6)
  const [signalType, setSignalType] = useState<BiasSignalKey>('BIAS_PULLBACK')
  const [initialCapital, setInitialCapital] = useState('100000')
  const [stopLossPct, setStopLossPct] = useState('8')
  const [exitRule, setExitRule] = useState<'bias_target' | 'ma20_break'>('bias_target')
  const [exitBiasThreshold, setExitBiasThreshold] = useState('5')
  const [costRate, setCostRate] = useState('0.001')
  const [analysis, setAnalysis] = useState<BiasAnalysis | null>(null)
  const [backtest, setBacktest] = useState<BiasBacktest | null>(null)
  const [busy, setBusy] = useState<'analysis' | 'backtest' | null>(null)
  const [error, setError] = useState('')

  async function runAnalysis() {
    if (!symbol) {
      setError('请先在右上角选择标的')
      return
    }
    setBusy('analysis')
    setError('')
    try {
      setAnalysis(await analyzeBias(symbol, biasPeriod))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'BIAS 分析失败')
    } finally {
      setBusy(null)
    }
  }

  async function runBacktest() {
    const capital = Number(initialCapital)
    const stop = Number(stopLossPct)
    const target = Number(exitBiasThreshold)
    const cost = Number(costRate)
    if (!symbol) {
      setError('请先在右上角选择标的')
      return
    }
    if (!(capital > 0) || !(stop > 0 && stop <= 20) || !(target >= 0 && target <= 20) || !(cost >= 0 && cost <= 0.1)) {
      setError('请检查回测参数：资金须为正数、止损为0至20%、BIAS阈值为0至20%、单边成本为0至10%。')
      return
    }
    setBusy('backtest')
    setError('')
    try {
      setBacktest(await backtestBias({
        symbol,
        signalType,
        biasPeriod,
        initialCapital: capital,
        stopLossPct: stop / 100,
        exitRule,
        exitBiasThreshold: target,
        costRate: cost,
      }))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'BIAS 回测失败')
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="bias-page">
      <section className="panel bias-controls">
        <div className="bias-controls-head">
          <div>
            <h2>BIAS 乖离率策略</h2>
            <p>{symbol ? `${symbol} ${stockName ?? ''} · 已保存日线 · 收盘后计算` : '请先在右上角选择标的'}</p>
          </div>
          <div className="bias-actions">
            <button className="button button-ghost" onClick={() => void runAnalysis()} disabled={busy !== null || !symbol}>
              {busy === 'analysis' ? '分析中…' : '运行分析'}
            </button>
            <button className="button button-primary" onClick={() => void runBacktest()} disabled={busy !== null || !symbol}>
              {busy === 'backtest' ? '回测中…' : '运行回测'}
            </button>
          </div>
        </div>
        <div className="bias-fields">
          <label>BIAS周期
            <select value={biasPeriod} onChange={(event) => setBiasPeriod(Number(event.target.value) as BiasPeriod)}>
              <option value={6}>BIAS6</option><option value={12}>BIAS12</option><option value={24}>BIAS24</option>
            </select>
          </label>
          <label>回测信号
            <select value={signalType} onChange={(event) => setSignalType(event.target.value as BiasSignalKey)}>
              {SIGNALS.map((signal) => <option key={signal.key} value={signal.key}>{signal.label}</option>)}
            </select>
          </label>
          <label>初始资金<input type="number" min="1" value={initialCapital} onChange={(event) => setInitialCapital(event.target.value)} /></label>
          <label>固定止损 %<input type="number" min="0.1" max="20" step="0.5" value={stopLossPct} onChange={(event) => setStopLossPct(event.target.value)} /></label>
          <label>离场规则
            <select value={exitRule} onChange={(event) => setExitRule(event.target.value as 'bias_target' | 'ma20_break')}>
              <option value="bias_target">BIAS阈值</option><option value="ma20_break">收盘跌破MA20</option>
            </select>
          </label>
          {exitRule === 'bias_target' && (
            <label>BIAS离场阈值 %<input type="number" min="0" max="20" step="0.5" value={exitBiasThreshold} onChange={(event) => setExitBiasThreshold(event.target.value)} /></label>
          )}
          <label>单边成本率<input type="number" min="0" max="0.1" step="0.0001" value={costRate} onChange={(event) => setCostRate(event.target.value)} /></label>
        </div>
        <div className="bias-note">
          <span>计算</span>BIAS(N) = (收盘价 - MA(N)) / MA(N) × 100% <i />
          <span>信号</span>超跌观察、趋势回踩、底背离分别计算 <i />
          <span>回测</span>初始阈值与执行假设仅供研究，不能视为固定买卖建议
        </div>
      </section>

      {error && <div className="notice notice-error" role="alert"><strong>操作未完成</strong><span>{error}</span><button onClick={() => setError('')} aria-label="关闭错误">×</button></div>}

      {analysis && (
        <>
          <section className="bias-summary">
            <article className="bias-stat"><span>分析状态</span><strong>{analysis.summary.title}</strong><small>{analysis.as_of_date} · {analysis.bar_count} 根日线</small></article>
            <article className="bias-stat"><span>BIAS 综合评分</span><strong>{format(analysis.score.total_score, 1)} / 100</strong><small>{analysis.score.grade} · 可用因子权重 {format(analysis.score.available_weight_pct, 0)}%</small></article>
            <article className="bias-stat"><span>BIAS6 / BIAS12</span><strong>{format(analysis.indicators.bias6)}% / {format(analysis.indicators.bias12)}%</strong><small>短线 / 中短期乖离率</small></article>
            <article className="bias-stat"><span>BIAS24</span><strong>{format(analysis.indicators.bias24)}%</strong><small>中期乖离率</small></article>
            <article className="bias-stat"><span>收盘 / MA5 / MA20</span><strong>{format(analysis.indicators.close)} / {format(analysis.indicators.ma5)} / {format(analysis.indicators.ma20)}</strong><small>MA20 五日斜率 {format(analysis.indicators.ma20_slope_pct)}%</small></article>
            <article className="bias-stat"><span>量比 / 换手率</span><strong>{format(analysis.indicators.volume_ratio)} / {analysis.indicators.turnover_rate === null ? '—' : `${format(analysis.indicators.turnover_rate)}%`}</strong><small>换手率缺失时，评分会标出可用权重</small></article>
          </section>

          <section className="bias-signal-grid">
            {SIGNALS.map(({ key, label }) => {
              const signal = analysis.signals[key]
              return (
                <article className={`bias-signal ${signal.status}`} key={key}>
                  <header><span>{key} · {signal.title}</span><strong className={`bias-action ${signal.action}`}>{signal.action_label}</strong></header>
                  <h3>{label}</h3>
                  <p>{signal.reason}</p>
                  <ul>
                    {signal.checks.map((check) => (
                      <li key={check.name} className={check.passed ? 'passed' : 'failed'}>
                        <b>{check.passed ? '✓' : '·'}</b><span>{check.name}<small>{check.detail}</small></span>
                      </li>
                    ))}
                  </ul>
                </article>
              )
            })}
          </section>

          <section className="panel bias-score-panel">
            <header><h3>条件触发后的动作分类</h3><p>当前规则分类：{analysis.summary.action_label}。买入/卖出均为策略观察提示，不是自动委托。</p></header>
            <ul className="bias-risk-list">
              {analysis.exit_signals.map((signal) => (
                <li className={`${signal.triggered ? 'triggered' : ''} ${signal.action}`} key={signal.key}>
                  <strong>{signal.triggered ? '已触发' : '未触发'} · {signal.action_label} · {signal.name}</strong>
                  <small>{signal.detail}</small>
                </li>
              ))}
            </ul>
          </section>

          <section className="panel bias-score-panel">
            <header><h3>BIAS综合评分（100分）</h3><p>缺失因子不按0分惩罚，按可用因子权重折算；硬性风险条件单独显示。</p></header>
            <div className="bias-factor-list">
              {analysis.score.factors.map((factor) => (
                <div className="bias-factor" key={factor.name}>
                  <span>{factor.name}<small>{factor.available ? `${factor.points} / ${factor.max_points} 分` : '数据不可用，未计入'}</small></span>
                  <div><i style={{ width: `${factor.available ? factor.points / factor.max_points * 100 : 0}%` }} /></div>
                </div>
              ))}
            </div>
            <ul className="bias-risk-list">
              {analysis.score.hard_risk_filters.map((item) => (
                <li className={item.passed === true ? 'passed' : item.passed === false ? 'failed' : 'unknown'} key={item.name}>
                  <strong>{item.passed === true ? '通过' : item.passed === false ? '未通过' : '待核验'} · {item.name}</strong><small>{item.detail}</small>
                </li>
              ))}
            </ul>
          </section>

          <section className="panel bias-history">
            <header><h3>近期乖离率</h3><p>BIAS均按各自收盘均线计算，展示最近20个交易日。</p></header>
            <div className="bias-table-wrap">
              <table><thead><tr><th>日期</th><th>收盘</th><th>MA5</th><th>MA20</th><th>BIAS6</th><th>BIAS12</th><th>BIAS24</th></tr></thead>
                <tbody>{analysis.chart.slice(-20).reverse().map((row) => (
                  <tr key={row.trade_date}><td>{row.trade_date}</td><td>{format(row.close)}</td><td>{format(row.ma5)}</td><td>{format(row.ma20)}</td><td>{format(row.bias6)}%</td><td>{format(row.bias12)}%</td><td>{format(row.bias24)}%</td></tr>
                ))}</tbody>
              </table>
            </div>
          </section>
          <p className="bias-disclaimer">{analysis.summary.detail} {analysis.assumptions.note}</p>
        </>
      )}

      {backtest && (
        <>
          <section className="bias-backtest-stats">
            <article className="bias-stat"><span>期末权益</span><strong>{formatMoney(backtest.ending_equity)}</strong><small>初始资金 {formatMoney(backtest.initial_capital)}</small></article>
            <article className="bias-stat"><span>总收益</span><strong className={backtest.total_return_pct >= 0 ? 'positive' : 'negative'}>{backtest.total_return_pct >= 0 ? '+' : ''}{format(backtest.total_return_pct)}%</strong><small>{backtest.trade_count} 笔已完成交易</small></article>
            <article className="bias-stat"><span>年化收益 / 最大回撤</span><strong>{format(backtest.annualized_return_pct)}% / {format(backtest.max_drawdown_pct)}%</strong><small>基于日线权益序列</small></article>
            <article className="bias-stat"><span>胜率 / 盈利因子</span><strong>{backtest.win_rate_pct === null ? '—' : `${format(backtest.win_rate_pct)}%`} / {backtest.profit_factor === null ? '—' : format(backtest.profit_factor)}</strong><small>成本已计入逐笔交易</small></article>
          </section>
          <section className="panel bias-history">
            <header><h3>BIAS回测逐笔交易</h3><p>{backtest.execution}</p></header>
            <div className="bias-table-wrap">
              <table><thead><tr><th>开仓日</th><th>平仓日</th><th>买入价</th><th>卖出价</th><th>数量</th><th>盈亏</th><th>回报</th><th>离场原因</th></tr></thead>
                <tbody>{backtest.trades.map((trade, index) => (
                  <tr key={`${trade.entry_date}-${index}`}><td>{trade.entry_date}</td><td>{trade.exit_date}</td><td>{format(trade.entry_price, 3)}</td><td>{format(trade.exit_price, 3)}</td><td>{format(trade.quantity, 0)}</td><td className={trade.pnl >= 0 ? 'positive' : 'negative'}>{formatMoney(trade.pnl)}</td><td className={trade.return_pct >= 0 ? 'positive' : 'negative'}>{format(trade.return_pct)}%</td><td>{trade.exit_reason}</td></tr>
                ))}
                  {backtest.trades.length === 0 && <tr><td colSpan={8} className="bias-empty">当前区间没有完成的交易。</td></tr>}
                </tbody>
              </table>
            </div>
          </section>
          {backtest.open_position && <div className="bias-open-position">期末仍持仓：{backtest.open_position.entry_date} 买入 {format(backtest.open_position.quantity, 0)} 股，浮动盈亏（估算）{formatMoney(backtest.open_position.unrealised_pnl)}。</div>}
          <p className="bias-disclaimer">{backtest.assumptions.limitations}</p>
        </>
      )}

      {!analysis && !backtest && (
        <div className="bias-empty-state">
          <h3>分析乖离率与独立策略信号</h3>
          <p>先选择标的并运行分析。策略分别展示 BIAS_OVERSOLD、BIAS_PULLBACK、BIAS_DIVERGENCE，不会将三类观察条件混为单一买入信号。</p>
        </div>
      )}
    </div>
  )
}
