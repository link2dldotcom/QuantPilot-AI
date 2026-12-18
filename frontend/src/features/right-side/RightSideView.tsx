import { useState } from 'react'
import { analyzeRightSide, backtestRightSide } from './api'
import type {
  RightSideAnalysis,
  RightSideBacktest,
  RightSideChart,
  RightSideCheckStage,
  RightSideParams,
  RightSideTrade,
} from './types'
import { VolumePullbackPanel } from './VolumePullbackPanel'
import './right-side.css'

const ANALYSIS_STORAGE_KEY = 'quantpilot-ai.right-side-analysis'
const BACKTEST_STORAGE_KEY = 'quantpilot-ai.right-side-backtest'

const SIGNAL_ACTION_LABELS: Record<string, string> = {
  breakout: '突破观察',
  signal: '建仓信号',
  buy: '买入成交',
  sell: '卖出成交',
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isAnalysis(value: unknown): value is RightSideAnalysis {
  if (!isRecord(value)) return false
  const chart = value.chart
  return typeof value.as_of_date === 'string'
    && typeof value.bar_count === 'number'
    && isRecord(value.state)
    && typeof value.state.stage === 'string'
    && Array.isArray(value.checks)
    && isRecord(value.plan)
    && isRecord(value.signal)
    && isRecord(value.indicators)
    && isRecord(chart)
    && Array.isArray(chart.points)
}

function isBacktest(value: unknown): value is RightSideBacktest {
  if (!isRecord(value)) return false
  return typeof value.total_return_pct === 'number'
    && typeof value.ending_equity === 'number'
    && typeof value.trade_count === 'number'
    && Array.isArray(value.trades)
    && Array.isArray(value.equity_curve)
}

function loadSaved<T>(key: string, isResult: (value: unknown) => value is T): T | null {
  try {
    const raw = window.localStorage.getItem(key)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (isRecord(parsed) && isResult(parsed.result)) return parsed.result
  } catch {
    return null
  }
  return null
}

function saveResult<T>(key: string, symbol: string, result: T): void {
  try {
    window.localStorage.setItem(key, JSON.stringify({ symbol, result }))
  } catch {
    // 本地存储失败不影响结果展示
  }
}

function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return value.toLocaleString('zh-CN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

function formatMoney(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `${formatNumber(value)} 元`
}

function StatCard({ label, value, detail, tone }: { label: string; value: string; detail: string; tone?: 'positive' | 'negative' | 'neutral' }) {
  return (
    <article className={`rs-stat ${tone ?? 'neutral'}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </article>
  )
}

function PriceSketch({ chart }: { chart: RightSideChart }) {
  const points = chart.points
  const width = 920
  const height = 260
  const left = 46
  const right = 24
  const top = 18
  const bottom = 30
  if (points.length < 2) return null

  const values = points.flatMap((point) => [
    point.close,
    point.ma20 ?? point.close,
    point.boll_up ?? point.close,
    point.boll_dn ?? point.close,
  ])
  const min = Math.min(...values)
  const max = Math.max(...values)
  const range = max - min || 1
  const x = (index: number) => left + (index / (points.length - 1)) * (width - left - right)
  const y = (value: number) => top + ((max - value) / range) * (height - top - bottom)
  const indexByDate = new Map(points.map((point, index) => [point.trade_date, index]))

  const closeLine = points.map((point, index) => `${x(index)},${y(point.close)}`).join(' ')
  const ma20Points = points
    .map((point, index) => (point.ma20 === null ? null : `${x(index)},${y(point.ma20)}`))
    .filter((item): item is string => item !== null)
  const bandUpper = points
    .map((point, index) => (point.boll_up === null ? null : `${x(index)},${y(point.boll_up)}`))
    .filter((item): item is string => item !== null)
  const bandLower = points
    .map((point, index) => (point.boll_dn === null ? null : `${x(index)},${y(point.boll_dn)}`))
    .filter((item): item is string => item !== null)
    .reverse()
  const bandPath = bandUpper.length > 1 && bandLower.length > 1
    ? `M${bandUpper.join(' L')} L${bandLower.join(' L')} Z`
    : null

  return (
    <div className="rs-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="右侧交易走势草图">
        <defs>
          <linearGradient id="rs-area" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#5cc8ab" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#5cc8ab" stopOpacity="0" />
          </linearGradient>
        </defs>
        {bandPath && <path d={bandPath} className="rs-boll-band" />}
        <polyline className="rs-close-line" points={closeLine} />
        {ma20Points.length > 1 && <polyline className="rs-ma20-line" points={ma20Points.join(' ')} />}
        {chart.markers.map((marker) => {
          const pointIndex = indexByDate.get(marker.trade_date)
          if (pointIndex === undefined) return null
          const point = points[pointIndex]
          return (
            <g key={`${marker.kind}-${marker.trade_date}`}>
              <circle className={`rs-marker ${marker.kind}`} cx={x(pointIndex)} cy={y(point.close)} r="4.5" />
              <text className={`rs-marker-label ${marker.kind}`} x={x(pointIndex)} y={y(point.close) - 10} textAnchor="middle">
                {marker.label}
              </text>
            </g>
          )
        })}
        <circle className="rs-last-dot" cx={x(points.length - 1)} cy={y(points[points.length - 1].close)} r="3" />
        <text className="rs-axis-label" x={left} y={height - 8} textAnchor="start">{points[0].trade_date}</text>
        <text className="rs-axis-label" x={x(Math.floor((points.length - 1) / 2))} y={height - 8} textAnchor="middle">
          {points[Math.floor((points.length - 1) / 2)].trade_date}
        </text>
        <text className="rs-axis-label" x={x(points.length - 1)} y={height - 8} textAnchor="end">
          {points[points.length - 1].trade_date}
        </text>
      </svg>
      <div className="rs-legend">
        <span><i className="rs-legend-close" />收盘价</span>
        <span><i className="rs-legend-ma20" />MA20（BOLL 中轨）</span>
        <span><i className="rs-legend-band" />BOLL(20,2) 通道</span>
        <span><i className="rs-legend-breakout" />突破</span>
        <span><i className="rs-legend-trigger" />回踩买点</span>
      </div>
    </div>
  )
}

function EquitySketch({ points, initialCapital }: { points: { trade_date: string; equity: number }[]; initialCapital: number }) {
  const width = 920
  const height = 230
  const left = 46
  const right = 24
  const top = 18
  const bottom = 30
  if (points.length < 2) return null

  const values = points.map((point) => point.equity)
  const min = Math.min(initialCapital, ...values)
  const max = Math.max(initialCapital, ...values)
  const range = max - min || 1
  const x = (index: number) => left + (index / (points.length - 1)) * (width - left - right)
  const y = (value: number) => top + ((max - value) / range) * (height - top - bottom)
  const line = points.map((point, index) => `${x(index)},${y(point.equity)}`).join(' ')
  const area = `M${x(0)},${height - bottom} L${line.replace(/ /g, ' L')} L${x(points.length - 1)},${height - bottom} Z`
  const baseline = y(initialCapital)

  return (
    <div className="rs-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="回测资金曲线">
        <defs>
          <linearGradient id="rs-equity-area" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#74a9e6" stopOpacity="0.26" />
            <stop offset="100%" stopColor="#74a9e6" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={area} fill="url(#rs-equity-area)" />
        <line className="rs-baseline" x1={left} y1={baseline} x2={width - right} y2={baseline} />
        <polyline className="rs-equity-line" points={line} />
        <circle className="rs-last-dot" cx={x(points.length - 1)} cy={y(points[points.length - 1].equity)} r="3" />
        <text className="rs-axis-label" x={left} y={height - 8} textAnchor="start">{points[0].trade_date}</text>
        <text className="rs-axis-label" x={width - right} y={height - 8} textAnchor="end">{points[points.length - 1].trade_date}</text>
        <text className="rs-axis-label" x={left} y={baseline - 5} textAnchor="start">初始 {formatNumber(initialCapital, 0)}</text>
      </svg>
      <div className="rs-legend">
        <span><i className="rs-legend-equity" />每日收盘权益</span>
        <span><i className="rs-legend-baseline" />初始资金</span>
      </div>
    </div>
  )
}

function CheckStageCard({ stage }: { stage: RightSideCheckStage }) {
  const passed = stage.items.filter((item) => item.passed === true).length
  return (
    <article className={`rs-check-card ${stage.tone}`}>
      <header>
        <span>{stage.stage}</span>
        <strong>{passed}/{stage.items.length}</strong>
      </header>
      <ul>
        {stage.items.map((item) => (
          <li key={item.label} className={item.passed === true ? 'passed' : item.passed === false ? 'failed' : 'unknown'}>
            <span className="rs-check-flag">{item.passed === true ? '✓' : item.passed === false ? '×' : '—'}</span>
            <div>
              <strong>{item.label}</strong>
              <small>{item.detail}</small>
            </div>
          </li>
        ))}
      </ul>
    </article>
  )
}

function TradeRow({ trade }: { trade: RightSideTrade }) {
  return (
    <tr>
      <td className="rs-date">{trade.entry_date}</td>
      <td className="rs-date">{trade.exit_date}</td>
      <td>{formatNumber(trade.entry_price, 2)}</td>
      <td>{formatNumber(trade.exit_price, 2)}</td>
      <td>{formatNumber(trade.quantity, 0)}</td>
      <td>{trade.tranches}</td>
      <td className={trade.pnl >= 0 ? 'rs-positive' : 'rs-negative'}>{formatMoney(trade.pnl)}</td>
      <td className={trade.return_pct >= 0 ? 'rs-positive' : 'rs-negative'}>
        {trade.return_pct >= 0 ? '+' : ''}{formatNumber(trade.return_pct)}%
      </td>
      <td><span className="rs-reason">{trade.exit_reason}</span></td>
    </tr>
  )
}

export function RightSideView({ symbol, stockName }: { symbol: string; stockName: string | null }) {
  const [capital, setCapital] = useState('100000')
  const [stopLossPct, setStopLossPct] = useState('6.5')
  const [volExpand, setVolExpand] = useState('1.5')
  const [volShrink, setVolShrink] = useState('0.6')
  const [positionPct, setPositionPct] = useState('30')
  const [analysis, setAnalysis] = useState<RightSideAnalysis | null>(() => loadSaved(ANALYSIS_STORAGE_KEY, isAnalysis))
  const [backtest, setBacktest] = useState<RightSideBacktest | null>(() => loadSaved(BACKTEST_STORAGE_KEY, isBacktest))
  const [busy, setBusy] = useState<'analysis' | 'backtest' | null>(null)
  const [error, setError] = useState('')

  function collectParams(): RightSideParams | string {
    if (!symbol) return '请先在右上角选择标的'
    const capitalValue = Number(capital)
    const stopValue = Number(stopLossPct)
    const expandValue = Number(volExpand)
    const shrinkValue = Number(volShrink)
    const positionValue = Number(positionPct)
    if (!(capitalValue > 0)) return '初始资金必须为正数'
    if (!(stopValue >= 5 && stopValue <= 8)) return '硬止损需在 5% ~ 8% 之间'
    if (!(expandValue > 0 && expandValue <= 10)) return '放量倍数需在 0 ~ 10 之间'
    if (!(shrinkValue > 0 && shrinkValue <= 1)) return '缩量倍数需在 0 ~ 1 之间'
    if (!(positionValue > 0 && positionValue <= 100)) return '计划仓位需在 0 ~ 100% 之间'
    return {
      initialCapital: capitalValue,
      stopLossPct: stopValue / 100,
      volExpandRatio: expandValue,
      volShrinkRatio: shrinkValue,
      positionPct: positionValue / 100,
    }
  }

  async function runAnalysis() {
    const params = collectParams()
    if (typeof params === 'string') {
      setError(params)
      return
    }
    setBusy('analysis')
    setError('')
    try {
      const result = await analyzeRightSide(symbol, params)
      setAnalysis(result)
      saveResult(ANALYSIS_STORAGE_KEY, symbol, result)
    } catch (err) {
      setError(err instanceof Error ? err.message : '右侧交易分析失败')
    } finally {
      setBusy(null)
    }
  }

  async function runBacktest() {
    const params = collectParams()
    if (typeof params === 'string') {
      setError(params)
      return
    }
    setBusy('backtest')
    setError('')
    try {
      const result = await backtestRightSide(symbol, params)
      setBacktest(result)
      saveResult(BACKTEST_STORAGE_KEY, symbol, result)
    } catch (err) {
      setError(err instanceof Error ? err.message : '右侧交易回测失败')
    } finally {
      setBusy(null)
    }
  }

  const signalTone = analysis?.signal.action === 'buy_first' || analysis?.signal.action === 'buy_add' ? 'positive' : 'neutral'

  return (
    <>
      <VolumePullbackPanel />

      <section className="panel rs-controls">
        <div className="rs-controls-head">
          <div className="rs-heading">
            <h3>右侧突破后缩量回踩（第二买点）</h3>
            <p>{symbol ? `${symbol} ${stockName ?? ''} · 日线级别 · 目标持仓约 60 个交易日` : '请先在右上角选择标的'}</p>
          </div>
          <div className="rs-actions">
            <button className="button button-ghost" onClick={() => void runAnalysis()} disabled={busy !== null || !symbol}>
              {busy === 'analysis' ? '分析中…' : '运行分析'}
            </button>
            <button className="button button-primary" onClick={() => void runBacktest()} disabled={busy !== null || !symbol}>
              {busy === 'backtest' ? '回测中…' : '运行回测'}
            </button>
          </div>
        </div>
        <div className="rs-fields">
          <label>初始资金 <span className="rs-input"><i>¥</i><input type="number" min="1" value={capital} onChange={(event) => setCapital(event.target.value)} /></span></label>
          <label>硬止损 %<input type="number" min="5" max="8" step="0.5" value={stopLossPct} onChange={(event) => setStopLossPct(event.target.value)} /></label>
          <label>放量倍数<input type="number" min="0.1" max="10" step="0.1" value={volExpand} onChange={(event) => setVolExpand(event.target.value)} /></label>
          <label>缩量倍数<input type="number" min="0.1" max="1" step="0.05" value={volShrink} onChange={(event) => setVolShrink(event.target.value)} /></label>
          <label>计划仓位 %<input type="number" min="1" max="100" step="5" value={positionPct} onChange={(event) => setPositionPct(event.target.value)} /></label>
        </div>
        <div className="rs-note">
          <span>阶段一</span>放量上穿 MA20 + 阳线 + MACD 红柱 <i />
          <span>阶段二</span>T0 后 1~5 日缩量回踩 MA20 <i />
          <span>阶段三</span>止跌K线买 60%，站稳 MA5 补 40% <i />
          <span>风控</span>硬止损 / 保本 / 跌破 MA20 离场
        </div>
      </section>

      {error && (
        <div className="notice notice-error" role="alert">
          <strong>操作未完成</strong>
          <span>{error}</span>
          <button onClick={() => setError('')} aria-label="关闭错误">×</button>
        </div>
      )}

      {analysis && (
        <>
          <section className="rs-summary">
            <StatCard
              label="当前阶段"
              value={analysis.state.stage_label}
              detail={`${analysis.symbol ?? symbol} · ${analysis.bar_count} 根日线 · ${analysis.as_of_date}`}
              tone={signalTone === 'positive' ? 'positive' : 'neutral'}
            />
            <StatCard
              label="操作提示"
              value={analysis.signal.title}
              detail={analysis.signal.detail}
              tone={signalTone === 'positive' ? 'positive' : 'neutral'}
            />
            <StatCard
              label="突破日（T0）"
              value={analysis.state.breakout?.trade_date ?? '—'}
              detail={analysis.state.breakout
                ? `收盘 ${formatNumber(analysis.state.breakout.close, 2)} · 量比 ${formatNumber(analysis.state.breakout.volume_expand_ratio, 2)} 倍`
                : '最近 15 个交易日无有效突破'}
              tone="neutral"
            />
            <StatCard
              label="回踩日"
              value={analysis.state.pullback?.trade_date ?? '—'}
              detail={analysis.state.pullback
                ? `缩量至 T0 的 ${formatNumber((analysis.state.pullback.volume_ratio_to_t0 ?? 0) * 100, 1)}% · ${analysis.state.pullback.stop_fall ?? '未收止跌K线'}`
                : '尚未出现合规缩量回踩'}
              tone="neutral"
            />
            <StatCard
              label="收盘 / MA20"
              value={`${formatNumber(analysis.indicators.close, 2)} / ${formatNumber(analysis.indicators.ma20, 2)}`}
              detail={`MACD 柱 ${formatNumber(analysis.indicators.macd_bar, 3)}`}
              tone="neutral"
            />
            <StatCard
              label="量比"
              value={formatNumber(analysis.indicators.volume_ratio, 2)}
              detail="当日成交量 / 20 日平均成交量"
              tone="neutral"
            />
            <StatCard
              label="换手率"
              value={analysis.indicators.turnover_rate == null
                ? '—'
                : `${formatNumber(analysis.indicators.turnover_rate, 2)}%`}
              detail={analysis.indicators.turnover_rate == null ? '行情源未提供当日换手率' : '最新日线换手率'}
              tone="neutral"
            />
          </section>

          <section className="rs-checks">
            {analysis.checks.map((stage) => <CheckStageCard key={stage.stage} stage={stage} />)}
          </section>

          <section className="panel rs-chart-panel">
            <div className="rs-panel-head">
              <div>
                <h3>走势草图与买卖点标记</h3>
                <p>{analysis.state.note}</p>
              </div>
            </div>
            <PriceSketch chart={analysis.chart} />
          </section>

          <section className="panel rs-plan-panel">
            <div className="rs-panel-head">
              <div>
                <h3>分批建仓计划</h3>
                <p>{analysis.plan.execution}</p>
              </div>
            </div>
            <div className="rs-plan-grid">
              <div className="rs-plan-row">
                <span>首笔（60%）</span>
                <strong>{formatNumber(analysis.plan.first_quantity, 0)} 股</strong>
                <small>{formatMoney(analysis.plan.first_amount)} · 回踩日止跌K线后次日开盘</small>
              </div>
              <div className="rs-plan-row">
                <span>加仓（40%）</span>
                <strong>{formatNumber(analysis.plan.add_quantity, 0)} 股</strong>
                <small>{formatMoney(analysis.plan.add_amount)} · 首笔后 1~3 日站稳 MA5 且放量</small>
              </div>
              <div className="rs-plan-row">
                <span>计划总资金</span>
                <strong>{formatMoney(analysis.plan.planned_amount)}</strong>
                <small>占总资金 {formatNumber(analysis.plan.position_pct * 100, 0)}% · 参考价 {formatNumber(analysis.plan.reference_price, 2)}</small>
              </div>
              <div className="rs-plan-row risk">
                <span>硬止损</span>
                <strong>{formatNumber(analysis.plan.stop_price, 2)}</strong>
                <small>成本价下方 {formatNumber(analysis.plan.stop_loss_pct * 100, 1)}%</small>
              </div>
              <div className="rs-plan-row risk">
                <span>保本触发 / 保本止损</span>
                <strong>{formatNumber(analysis.plan.breakeven_trigger_price, 2)} / {formatNumber(analysis.plan.breakeven_stop_price, 2)}</strong>
                <small>浮盈曾达 10% 后止损上移至成本 +0.5%</small>
              </div>
              <div className="rs-plan-row risk">
                <span>持仓参考上限</span>
                <strong>{analysis.plan.max_hold_reference_days} 日</strong>
                <small>不强制到期卖出，以跌破 MA20 趋势破位为准</small>
              </div>
            </div>
          </section>
        </>
      )}

      {backtest && (
        <>
          <section className="rs-summary">
            <StatCard
              label="期末权益"
              value={formatMoney(backtest.ending_equity)}
              detail={`${formatMoney(backtest.initial_capital)} 起步 · ${backtest.symbol ?? symbol}`}
              tone="neutral"
            />
            <StatCard
              label="总收益"
              value={`${backtest.total_return_pct >= 0 ? '+' : ''}${formatNumber(backtest.total_return_pct)}%`}
              detail={`${backtest.trade_count} 笔已完成交易`}
              tone={backtest.total_return_pct >= 0 ? 'positive' : 'negative'}
            />
            <StatCard
              label="年化收益"
              value={`${backtest.annualized_return_pct >= 0 ? '+' : ''}${formatNumber(backtest.annualized_return_pct)}%`}
              detail="按自然日折算"
              tone={backtest.annualized_return_pct >= 0 ? 'positive' : 'negative'}
            />
            <StatCard
              label="最大回撤"
              value={`${formatNumber(backtest.max_drawdown_pct)}%`}
              detail="按每日收盘权益"
              tone="negative"
            />
            <StatCard
              label="胜率 / 盈亏比"
              value={`${backtest.win_rate_pct === null ? '—' : `${formatNumber(backtest.win_rate_pct)}%`} / ${backtest.profit_factor === null ? '—' : formatNumber(backtest.profit_factor)}`}
              detail={`止损 ${formatNumber(backtest.stop_loss_pct * 100, 1)}% · 仓位 ${formatNumber(backtest.position_pct * 100, 0)}%`}
              tone="neutral"
            />
          </section>

          {backtest.open_position && (
            <div className="rs-open-position">
              回测结束仍持仓：{backtest.open_position.entry_date} 建仓 {formatNumber(backtest.open_position.quantity, 0)} 股，
              均价 {formatNumber(backtest.open_position.avg_price, 2)}，浮动盈亏 {formatMoney(backtest.open_position.unrealised_pnl)}（未计入平仓交易）。
            </div>
          )}

          <section className="panel rs-chart-panel">
            <div className="rs-panel-head">
              <div>
                <h3>资金曲线</h3>
                <p>{backtest.execution}</p>
              </div>
            </div>
            <EquitySketch points={backtest.equity_curve} initialCapital={backtest.initial_capital} />
          </section>

          <section className="panel rs-trade-panel">
            <div className="rs-panel-head">
              <div>
                <h3>逐笔交易</h3>
                <p>分批建仓按加权平均成本聚合为一笔交易，同一交易日仅执行一次开盘委托。</p>
              </div>
            </div>
            <div className="rs-table-wrap">
              <table className="rs-table">
                <thead>
                  <tr>
                    <th>开仓日</th>
                    <th>平仓日</th>
                    <th>买入均价</th>
                    <th>卖出价</th>
                    <th>数量</th>
                    <th>加仓次数</th>
                    <th>盈亏</th>
                    <th>回报率</th>
                    <th>离场原因</th>
                  </tr>
                </thead>
                <tbody>
                  {backtest.trades.map((trade, index) => (
                    <TradeRow key={`${trade.entry_date}-${trade.exit_date}-${index}`} trade={trade} />
                  ))}
                  {backtest.trades.length === 0 && (
                    <tr>
                      <td colSpan={9} className="rs-empty-cell">回测期内没有完成交易，突破、回踩与止跌K线条件未同时触发。</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel rs-trade-panel">
            <div className="rs-panel-head">
              <div>
                <h3>信号与委托日志</h3>
                <p>收盘生成信号、次日开盘成交；成交价取实际开盘价，保留最近 40 条。</p>
              </div>
            </div>
            <div className="rs-table-wrap">
              <table className="rs-table">
                <thead><tr><th>日期</th><th>类型</th><th>成交价</th><th>触发原因</th></tr></thead>
                <tbody>
                  {[...backtest.signal_log].slice(-40).reverse().map((entry, index) => (
                    <tr key={`${entry.trade_date}-${entry.action}-${index}`}>
                      <td className="rs-date">{entry.trade_date}</td>
                      <td><span className={`rs-reason ${entry.action}`}>{SIGNAL_ACTION_LABELS[entry.action] ?? entry.action}</span></td>
                      <td>{formatNumber(entry.price, 2)}</td>
                      <td>{entry.detail}</td>
                    </tr>
                  ))}
                  {backtest.signal_log.length === 0 && (
                    <tr><td colSpan={4} className="rs-empty-cell">回测期内没有产生买卖信号。</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {!analysis && !backtest && (
        <div className="rs-empty">
          <h3>运行一次右侧交易分析</h3>
          <p>系统会先确认放量上穿 MA20 的右侧突破（T0），再跟踪其后 1~5 个交易日的缩量回踩与止跌K线，给出 60% + 40% 分批建仓计划与硬止损、保本、趋势止盈规则。</p>
        </div>
      )}
    </>
  )
}
