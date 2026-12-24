import { useState } from 'react'
import { analyzeLeftSide, backtestLeftSide } from './api'
import type {
  LeftSideAnalysis,
  LeftSideBacktest,
  LeftSideChart,
  LeftSideCheckStage,
  LeftSideParams,
  LeftSideTrade,
} from './types'
import './left-side.css'

const ANALYSIS_STORAGE_KEY = 'quantpilot-ai.left-side-analysis'
const BACKTEST_STORAGE_KEY = 'quantpilot-ai.left-side-backtest'

const SIGNAL_ACTION_LABELS: Record<string, string> = {
  buy: '首笔买入',
  add2: '加仓 40%',
  add3: '补仓 30%',
  sell: '卖出成交',
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isAnalysis(value: unknown): value is LeftSideAnalysis {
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

function isBacktest(value: unknown): value is LeftSideBacktest {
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

function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

function StatCard({ label, value, detail, tone }: { label: string; value: string; detail: string; tone?: 'positive' | 'negative' | 'neutral' }) {
  return (
    <article className={`ls-stat ${tone ?? 'neutral'}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </article>
  )
}

function PriceSketch({ chart }: { chart: LeftSideChart }) {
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
    point.ma60 ?? point.close,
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
  const series = (pick: (point: LeftSideChart['points'][number]) => number | null) => points
    .map((point, index) => {
      const value = pick(point)
      return value === null ? null : `${x(index)},${y(value)}`
    })
    .filter((item): item is string => item !== null)
  const ma20Points = series((point) => point.ma20)
  const ma60Points = series((point) => point.ma60)
  const bandUpper = series((point) => point.boll_up)
  const bandLower = series((point) => point.boll_dn).reverse()
  const bandPath = bandUpper.length > 1 && bandLower.length > 1
    ? `M${bandUpper.join(' L')} L${bandLower.join(' L')} Z`
    : null

  return (
    <div className="ls-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="左侧交易走势草图">
        {bandPath && <path d={bandPath} className="ls-boll-band" />}
        <polyline className="ls-close-line" points={closeLine} />
        {ma20Points.length > 1 && <polyline className="ls-ma20-line" points={ma20Points.join(' ')} />}
        {ma60Points.length > 1 && <polyline className="ls-ma60-line" points={ma60Points.join(' ')} />}
        {chart.markers.map((marker) => {
          const pointIndex = indexByDate.get(marker.trade_date)
          if (pointIndex === undefined) return null
          const point = points[pointIndex]
          return (
            <g key={`${marker.kind}-${marker.trade_date}`}>
              <circle className={`ls-marker ${marker.kind}`} cx={x(pointIndex)} cy={y(point.close)} r="4.5" />
              <text className={`ls-marker-label ${marker.kind}`} x={x(pointIndex)} y={y(point.close) - 10} textAnchor="middle">
                {marker.label}
              </text>
            </g>
          )
        })}
        <circle className="ls-last-dot" cx={x(points.length - 1)} cy={y(points[points.length - 1].close)} r="3" />
        <text className="ls-axis-label" x={left} y={height - 8} textAnchor="start">{points[0].trade_date}</text>
        <text className="ls-axis-label" x={x(Math.floor((points.length - 1) / 2))} y={height - 8} textAnchor="middle">
          {points[Math.floor((points.length - 1) / 2)].trade_date}
        </text>
        <text className="ls-axis-label" x={x(points.length - 1)} y={height - 8} textAnchor="end">
          {points[points.length - 1].trade_date}
        </text>
      </svg>
      <div className="ls-legend">
        <span><i className="ls-legend-close" />收盘价</span>
        <span><i className="ls-legend-ma20" />MA20（BOLL 中轨）</span>
        <span><i className="ls-legend-ma60" />MA60</span>
        <span><i className="ls-legend-band" />BOLL(20,2) 通道</span>
        <span><i className="ls-legend-entry" />建仓 / 加仓</span>
        <span><i className="ls-legend-exit" />止盈离场</span>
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
    <div className="ls-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="回测资金曲线">
        <path d={area} className="ls-equity-area" />
        <line className="ls-baseline" x1={left} y1={baseline} x2={width - right} y2={baseline} />
        <polyline className="ls-equity-line" points={line} />
        <circle className="ls-last-dot" cx={x(points.length - 1)} cy={y(points[points.length - 1].equity)} r="3" />
        <text className="ls-axis-label" x={left} y={height - 8} textAnchor="start">{points[0].trade_date}</text>
        <text className="ls-axis-label" x={width - right} y={height - 8} textAnchor="end">{points[points.length - 1].trade_date}</text>
        <text className="ls-axis-label" x={left} y={baseline - 5} textAnchor="start">初始 {formatNumber(initialCapital, 0)}</text>
      </svg>
      <div className="ls-legend">
        <span><i className="ls-legend-equity" />每日收盘权益</span>
        <span><i className="ls-legend-baseline" />初始资金</span>
      </div>
    </div>
  )
}

function CheckStageCard({ stage }: { stage: LeftSideCheckStage }) {
  const passed = stage.items.filter((item) => item.passed === true).length
  return (
    <article className={`ls-check-card ${stage.tone}`}>
      <header>
        <span>{stage.stage}</span>
        <strong>{passed}/{stage.items.length}</strong>
      </header>
      <ul>
        {stage.items.map((item) => (
          <li key={item.label} className={item.passed === true ? 'passed' : item.passed === false ? 'failed' : 'unknown'}>
            <span className="ls-check-flag">{item.passed === true ? '✓' : item.passed === false ? '×' : '—'}</span>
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

function TradeRow({ trade }: { trade: LeftSideTrade }) {
  return (
    <tr>
      <td className="ls-date">{trade.entry_date}</td>
      <td className="ls-date">{trade.exit_date}</td>
      <td>{formatNumber(trade.entry_price, 2)}</td>
      <td>{formatNumber(trade.exit_price, 2)}</td>
      <td>{formatNumber(trade.quantity, 0)}</td>
      <td>{trade.tranches}</td>
      <td className={trade.pnl >= 0 ? 'ls-positive' : 'ls-negative'}>{formatMoney(trade.pnl)}</td>
      <td className={trade.return_pct >= 0 ? 'ls-positive' : 'ls-negative'}>
        {trade.return_pct >= 0 ? '+' : ''}{formatNumber(trade.return_pct)}%
      </td>
      <td><span className="ls-reason">{trade.exit_reason}</span></td>
    </tr>
  )
}

export function LeftSideView({ symbol, stockName }: { symbol: string; stockName: string | null }) {
  const [capital, setCapital] = useState('100000')
  const [biasThreshold, setBiasThreshold] = useState('-8')
  const [rsiOversold, setRsiOversold] = useState('20')
  const [addDrop, setAddDrop] = useState('6')
  const [finalDrop, setFinalDrop] = useState('7')
  const [maxLoss, setMaxLoss] = useState('8')
  const [maxHoldDays, setMaxHoldDays] = useState('60')
  const [positionPct, setPositionPct] = useState('30')
  const [entryMode, setEntryMode] = useState<'combined' | 'boll' | 'bias'>('combined')
  const [analysis, setAnalysis] = useState<LeftSideAnalysis | null>(() => loadSaved(ANALYSIS_STORAGE_KEY, isAnalysis))
  const [backtest, setBacktest] = useState<LeftSideBacktest | null>(() => loadSaved(BACKTEST_STORAGE_KEY, isBacktest))
  const [busy, setBusy] = useState<'analysis' | 'backtest' | null>(null)
  const [error, setError] = useState('')

  function collectParams(): LeftSideParams | string {
    if (!symbol) return '请先在右上角选择标的'
    const capitalValue = Number(capital)
    const biasValue = Number(biasThreshold)
    const rsiValue = Number(rsiOversold)
    const addValue = Number(addDrop)
    const finalValue = Number(finalDrop)
    const lossValue = Number(maxLoss)
    const holdValue = Number(maxHoldDays)
    const positionValue = Number(positionPct)
    if (!(capitalValue > 0)) return '初始资金必须为正数'
    if (!(biasValue >= -20 && biasValue <= -2)) return '乖离阈值需在 -20% ~ -2% 之间'
    if (!(rsiValue >= 5 && rsiValue <= 40)) return 'RSI 超卖阈值需在 5 ~ 40 之间'
    if (!(addValue >= 2 && addValue <= 15)) return '第二笔回撤需在 2% ~ 15% 之间'
    if (!(finalValue >= 2 && finalValue <= 15)) return '第三笔回撤需在 2% ~ 15% 之间'
    if (!(lossValue >= 3 && lossValue <= 15)) return '最大亏损需在 3% ~ 15% 之间'
    if (!Number.isInteger(holdValue) || !(holdValue >= 20 && holdValue <= 120)) return '时间止损需为 20 ~ 120 的整数'
    if (!(positionValue > 0 && positionValue <= 100)) return '计划仓位需在 0 ~ 100% 之间'
    return {
      initialCapital: capitalValue,
      biasThreshold: biasValue / 100,
      rsiOversold: rsiValue,
      addDropPct: addValue / 100,
      finalDropPct: finalValue / 100,
      maxLossPct: lossValue / 100,
      maxHoldDays: holdValue,
      positionPct: positionValue / 100,
      entryMode,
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
      const result = await analyzeLeftSide(symbol, params)
      setAnalysis(result)
      saveResult(ANALYSIS_STORAGE_KEY, symbol, result)
    } catch (err) {
      setError(err instanceof Error ? err.message : '左侧交易分析失败')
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
      const result = await backtestLeftSide(symbol, params)
      setBacktest(result)
      saveResult(BACKTEST_STORAGE_KEY, symbol, result)
    } catch (err) {
      setError(err instanceof Error ? err.message : '左侧交易回测失败')
    } finally {
      setBusy(null)
    }
  }

  const buySignal = analysis?.signal.action === 'buy_first'
    || analysis?.signal.action === 'buy_add2'
    || analysis?.signal.action === 'buy_add3'

  return (
    <>
      <section className="panel ls-controls">
        <div className="ls-controls-head">
          <div className="ls-heading">
            <h3>左侧超跌共振 · 金字塔分批建仓</h3>
            <p>{symbol ? `${symbol} ${stockName ?? ''} · 日线级别 · 目标持仓约 60 个交易日` : '请先在右上角选择标的'}</p>
          </div>
          <div className="ls-actions">
            <button className="button button-ghost" onClick={() => void runAnalysis()} disabled={busy !== null || !symbol}>
              {busy === 'analysis' ? '分析中…' : '运行分析'}
            </button>
            <button className="button button-primary" onClick={() => void runBacktest()} disabled={busy !== null || !symbol}>
              {busy === 'backtest' ? '回测中…' : '运行回测'}
            </button>
          </div>
        </div>
        <div className="ls-fields">
          <label>初始资金 <span className="ls-input"><i>¥</i><input type="number" min="1" value={capital} onChange={(event) => setCapital(event.target.value)} /></span></label>
          <label>首笔触发口径
            <select value={entryMode} onChange={(event) => setEntryMode(event.target.value as 'combined' | 'boll' | 'bias')}>
              <option value="combined">BOLL / BIAS 组合共振</option>
              <option value="boll">仅 BOLL 突破下轨</option>
              <option value="bias">仅 BIAS 超跌</option>
            </select>
          </label>
          <label>乖离阈值 %<input type="number" min="-20" max="-2" step="0.5" value={biasThreshold} onChange={(event) => setBiasThreshold(event.target.value)} /></label>
          <label>RSI6 超卖<input type="number" min="5" max="40" step="1" value={rsiOversold} onChange={(event) => setRsiOversold(event.target.value)} /></label>
          <label>第二笔回撤 %<input type="number" min="2" max="15" step="0.5" value={addDrop} onChange={(event) => setAddDrop(event.target.value)} /></label>
          <label>第三笔回撤 %<input type="number" min="2" max="15" step="0.5" value={finalDrop} onChange={(event) => setFinalDrop(event.target.value)} /></label>
          <label>最大亏损 %<input type="number" min="3" max="15" step="0.5" value={maxLoss} onChange={(event) => setMaxLoss(event.target.value)} /></label>
          <label>时间止损（日）<input type="number" min="20" max="120" step="5" value={maxHoldDays} onChange={(event) => setMaxHoldDays(event.target.value)} /></label>
          <label>计划仓位 %<input type="number" min="1" max="100" step="5" value={positionPct} onChange={(event) => setPositionPct(event.target.value)} /></label>
        </div>
        <div className="ls-note">
          <span>第一笔</span>{entryMode === 'boll' ? '仅跌破BOLL下轨' : entryMode === 'bias' ? '仅BIAS超跌阈值' : 'BOLL下轨或BIAS超跌二选一'}，RSI6 ≤ 20 且 J ≤ 5，量能萎缩 <i />
          <span>第二笔</span>较首笔再跌 6%，RSI6 ≤ 15 或底背离 <i />
          <span>第三笔</span>较第二笔再跌 7%，长下影或缩量十字星 <i />
          <span>止盈</span>MA20 减半，上轨 / 盈利 15% 清仓 <i />
          <span>风控</span>满仓后亏 8% 止损，60 日未收回 MA20 离场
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
          <section className="ls-summary">
            <StatCard
              label="当前阶段"
              value={analysis.state.stage_label}
              detail={`${analysis.symbol ?? symbol} · ${analysis.bar_count} 根日线 · ${analysis.as_of_date}`}
              tone={buySignal ? 'positive' : 'neutral'}
            />
            <StatCard
              label="操作提示"
              value={analysis.signal.title}
              detail={analysis.signal.detail}
              tone={buySignal ? 'positive' : 'neutral'}
            />
            <StatCard
              label="建仓进度"
              value={`${analysis.state.tranche_count} / 3 笔`}
              detail={analysis.state.price_1
                ? `首笔 ${formatNumber(analysis.state.price_1, 2)} · 第二笔 ${formatNumber(analysis.state.price_2, 2)}`
                : '尚未建立首笔仓位'}
              tone="neutral"
            />
            <StatCard
              label="持仓均价 / 持仓天数"
              value={`${formatNumber(analysis.state.avg_cost, 2)} / ${analysis.state.hold_days} 日`}
              detail={analysis.state.first_tp_done ? '已执行第一止盈（减仓 50%）' : '未触发第一止盈'}
              tone="neutral"
            />
            <StatCard
              label="收盘 / BIAS20"
              value={`${formatNumber(analysis.indicators.close, 2)} / ${formatPct(analysis.indicators.bias20)}`}
              detail={`RSI6 ${formatNumber(analysis.indicators.rsi6, 1)} · J ${formatNumber(analysis.indicators.kdj_j, 1)} · 下轨 ${formatNumber(analysis.indicators.boll_dn, 2)}`}
              tone="neutral"
            />
          </section>

          <section className="ls-checks">
            {analysis.checks.map((stage) => <CheckStageCard key={stage.stage} stage={stage} />)}
          </section>

          <section className="panel ls-chart-panel">
            <div className="ls-panel-head">
              <div>
                <h3>走势草图与金字塔买卖点</h3>
                <p>{analysis.state.note}</p>
              </div>
            </div>
            <PriceSketch chart={analysis.chart} />
          </section>

          <section className="panel ls-plan-panel">
            <div className="ls-panel-head">
              <div>
                <h3>金字塔建仓与止盈计划</h3>
                <p>{analysis.plan.execution}</p>
              </div>
            </div>
            <div className="ls-plan-grid">
              <div className="ls-plan-row">
                <span>第一笔（30%）</span>
                <strong>{formatNumber(analysis.plan.tranche_quantities[0], 0)} 股</strong>
                <small>{formatMoney(analysis.plan.tranche_amounts[0])} · 超跌共振成立后次日开盘</small>
              </div>
              <div className="ls-plan-row">
                <span>第二笔（40%）</span>
                <strong>{formatNumber(analysis.plan.tranche_quantities[1], 0)} 股</strong>
                <small>{formatMoney(analysis.plan.tranche_amounts[1])} · 收盘 ≤ {formatNumber(analysis.plan.price_2_trigger, 2)}（较首笔 -6%）</small>
              </div>
              <div className="ls-plan-row">
                <span>第三笔（30%）</span>
                <strong>{formatNumber(analysis.plan.tranche_quantities[2], 0)} 股</strong>
                <small>{formatMoney(analysis.plan.tranche_amounts[2])} · 收盘 ≤ {formatNumber(analysis.plan.price_3_trigger, 2)}（较第二笔 -7%）</small>
              </div>
              <div className="ls-plan-row">
                <span>计划总资金</span>
                <strong>{formatMoney(analysis.plan.planned_amount)}</strong>
                <small>占总资金 {formatNumber(analysis.plan.position_pct * 100, 0)}% · 参考价 {formatNumber(analysis.plan.reference_price, 2)}</small>
              </div>
              <div className="ls-plan-row risk">
                <span>第一止盈（减仓 50%）</span>
                <strong>{formatNumber(analysis.plan.first_tp_price, 2)}</strong>
                <small>最高价触及 MA20 且收盘高于均价 3%</small>
              </div>
              <div className="ls-plan-row risk">
                <span>第二止盈（清仓）</span>
                <strong>{formatNumber(analysis.plan.second_tp_price, 2)}</strong>
                <small>触及布林上轨、RSI6 ≥ 80 或盈利 15%</small>
              </div>
              <div className="ls-plan-row risk">
                <span>硬止损 / 时间止损</span>
                <strong>{formatNumber(analysis.plan.stop_price, 2)} / {analysis.plan.max_hold_days} 日</strong>
                <small>满仓后跌破均价 {formatNumber(analysis.plan.max_loss_pct * 100, 0)}%，或到期未收回 MA20</small>
              </div>
            </div>
          </section>
        </>
      )}

      {backtest && (
        <>
          <section className="ls-summary">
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
              detail={`单笔平均持仓 ${backtest.avg_hold_days === null ? '—' : formatNumber(backtest.avg_hold_days, 1)} 个交易日`}
              tone="neutral"
            />
          </section>

          {backtest.open_position && (
            <div className="ls-open-position">
              回测结束仍持仓：{backtest.open_position.entry_date} 建仓 {formatNumber(backtest.open_position.quantity, 0)} 股，
              均价 {formatNumber(backtest.open_position.avg_price, 2)}，浮动盈亏 {formatMoney(backtest.open_position.unrealised_pnl)}（未计入平仓交易）。
            </div>
          )}

          <section className="panel ls-chart-panel">
            <div className="ls-panel-head">
              <div>
                <h3>资金曲线</h3>
                <p>{backtest.execution}</p>
              </div>
            </div>
            <EquitySketch points={backtest.equity_curve} initialCapital={backtest.initial_capital} />
          </section>

          <section className="panel ls-trade-panel">
            <div className="ls-panel-head">
              <div>
                <h3>逐笔交易</h3>
                <p>分批建仓按加权平均成本聚合；第一止盈卖出 50%，第二止盈清仓剩余部分。</p>
              </div>
            </div>
            <div className="ls-table-wrap">
              <table className="ls-table">
                <thead>
                  <tr>
                    <th>开仓日</th>
                    <th>平仓日</th>
                    <th>买入均价</th>
                    <th>卖出价</th>
                    <th>数量</th>
                    <th>建仓笔数</th>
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
                      <td colSpan={9} className="ls-empty-cell">回测期内没有完成交易，超跌共振、加仓与止盈条件未依次触发。</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel ls-trade-panel">
            <div className="ls-panel-head">
              <div>
                <h3>信号与委托日志</h3>
                <p>收盘生成信号、次日开盘成交；成交价取实际开盘价，保留最近 40 条。</p>
              </div>
            </div>
            <div className="ls-table-wrap">
              <table className="ls-table">
                <thead><tr><th>日期</th><th>类型</th><th>成交价</th><th>触发原因</th></tr></thead>
                <tbody>
                  {[...backtest.signal_log].slice(-40).reverse().map((entry, index) => (
                    <tr key={`${entry.trade_date}-${entry.action}-${index}`}>
                      <td className="ls-date">{entry.trade_date}</td>
                      <td><span className={`ls-reason ${entry.action}`}>{SIGNAL_ACTION_LABELS[entry.action] ?? entry.action}</span></td>
                      <td>{formatNumber(entry.price, 2)}</td>
                      <td>{entry.detail}</td>
                    </tr>
                  ))}
                  {backtest.signal_log.length === 0 && (
                    <tr><td colSpan={4} className="ls-empty-cell">回测期内没有产生买卖信号。</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {!analysis && !backtest && (
        <div className="ls-empty">
          <h3>运行一次左侧交易分析</h3>
          <p>系统会先检查超跌共振（跌破布林下轨或 BIAS ≤ -8%、RSI6 与 J 双超卖、成交量低于 VOL_MA10），再按 30% / 40% / 30% 金字塔建仓跟踪二次急跌与极端恐慌，并给出 MA20 减半、上轨清仓、8% 硬止损与时间止损规则。</p>
        </div>
      )}
    </>
  )
}
