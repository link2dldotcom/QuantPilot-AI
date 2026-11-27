import { useState } from 'react'
import { runPortfolioDiagnosis } from './api'
import type {
  PortfolioDiagnosisResult,
  PortfolioHolding,
  PortfolioTrend,
} from './types'
import './portfolio-diagnosis.css'

const STORAGE_KEY = 'quantpilot-ai.portfolio-diagnosis-result'

const SCORE_SIGNAL_LABELS: Record<string, string> = {
  strong_watch: '强势观察',
  watch: '观察',
  wait: '等待',
  avoid: '回避',
}

const TREND_LABELS: Record<PortfolioTrend, string> = {
  up: '向上',
  down: '向下',
  sideways: '震荡',
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function loadSavedResult(): PortfolioDiagnosisResult | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (isRecord(parsed) && Array.isArray(parsed.holdings) && typeof parsed.holding_count === 'number') {
      return parsed as unknown as PortfolioDiagnosisResult
    }
  } catch {
    return null
  }
  return null
}

function saveResult(result: PortfolioDiagnosisResult): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(result))
  } catch {
    // 本地存储失败不影响诊断结果展示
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
  return value === null || value === undefined ? '—' : `${formatNumber(value)} 元`
}

function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}%`
}

function pnlTone(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'neutral'
  if (value > 0) return 'positive'
  if (value < 0) return 'negative'
  return 'neutral'
}

function trendLabel(trend: PortfolioTrend | null): string {
  return trend ? TREND_LABELS[trend] ?? trend : '—'
}

function actionTone(action: string): string {
  if (action === 'buy') return 'pd-advice-positive'
  if (action === 'sell' || action === 'reduce') return 'pd-advice-negative'
  return ''
}

function HoldingRow({ holding }: { holding: PortfolioHolding }) {
  return (
    <tr className={holding.data_available ? '' : 'pd-row-muted'}>
      <td>
        <strong>{holding.symbol}</strong>
        <small>{holding.name ?? '—'}</small>
      </td>
      <td>{formatNumber(holding.quantity, 0)} 股</td>
      <td>
        {formatMoney(holding.cost_price)}
        <small>现价 {formatMoney(holding.close)}</small>
      </td>
      <td className={`pd-${pnlTone(holding.pnl)}`}>
        {formatMoney(holding.pnl)}
        <small>{formatPct(holding.pnl_pct)}</small>
      </td>
      <td>
        {holding.total_score === null ? '—' : `${formatNumber(holding.total_score, 1)} 分`}
        <small>{holding.score_signal ? SCORE_SIGNAL_LABELS[holding.score_signal] ?? holding.score_signal : '—'}</small>
      </td>
      <td>
        {trendLabel(holding.daily_trend)} / {trendLabel(holding.weekly_trend)}
        <small>日线 / 周线</small>
      </td>
      <td>{formatMoney(holding.stop_price)}</td>
      <td>
        {holding.strategy_advice.length === 0 && '—'}
        <div className="pd-advice-list">
          {holding.strategy_advice.map((advice) => (
            <span key={advice.strategy} className={`pd-advice ${actionTone(advice.action)}`}>
              {advice.label}：{advice.action_label}
            </span>
          ))}
        </div>
      </td>
      <td>
        {!holding.data_available && <span className="pd-warning">{holding.message ?? '数据不可用'}</span>}
        {holding.data_available && holding.risk_flags.length === 0 && <span className="pd-muted">无</span>}
        {holding.risk_flags.map((flag) => (
          <span key={flag} className="pd-flag">{flag}</span>
        ))}
      </td>
    </tr>
  )
}

export function PortfolioDiagnosisView() {
  const [includeLlm, setIncludeLlm] = useState(true)
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<PortfolioDiagnosisResult | null>(loadSavedResult)

  async function runDiagnosis() {
    setBusy(true)
    setError('')
    try {
      const data = await runPortfolioDiagnosis({
        include_llm: includeLlm,
        question: question.trim() || null,
      })
      setResult(data)
      saveResult(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : '持仓诊断失败')
    } finally {
      setBusy(false)
    }
  }

  const holdings = result
    ? [...result.holdings].sort((left, right) => (right.market_value ?? 0) - (left.market_value ?? 0))
    : []

  return (
    <>
      <section className="panel pd-controls">
        <div className="pd-controls-head">
          <div className="pd-heading">
            <h3>持仓股诊断</h3>
            <p>读取本地已同步行情与现有策略结果，不抓取实时行情；确定性信号与 AI 解读分开呈现。</p>
          </div>
          <div className="pd-actions">
            <label className="pd-checkbox">
              <input
                type="checkbox"
                checked={includeLlm}
                onChange={(event) => setIncludeLlm(event.target.checked)}
              />
              同时生成 AI 解读
            </label>
            <button className="button button-primary" onClick={() => void runDiagnosis()} disabled={busy}>
              {busy ? '诊断中…' : '开始诊断'}
            </button>
          </div>
        </div>
        <label className="pd-question">
          关注点（可选）
          <textarea
            rows={2}
            maxLength={1000}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="例如：哪些持仓需要优先减仓？止损位是否合理？"
          />
        </label>
        {result && (
          <div className="pd-meta">
            <span>数据截止 {result.as_of_date ?? '—'}</span>
            <span>{result.holding_count} 只持仓 · {result.available_count} 只有可用行情</span>
            <span>价格与成本：元 · 数量：股 · 比例：%</span>
          </div>
        )}
      </section>

      {error && (
        <div className="notice notice-error" role="alert">
          <strong>诊断未完成</strong>
          <span>{error}</span>
          <button onClick={() => setError('')} aria-label="关闭错误">×</button>
        </div>
      )}

      {result && (
        <>
          <section className="pd-summary">
            <article className="pd-stat">
              <span>持仓数量</span>
              <strong>{result.holding_count} 只</strong>
              <small>{result.available_count} 只有可用行情</small>
            </article>
            <article className="pd-stat">
              <span>总市值</span>
              <strong>{formatMoney(result.total_market_value)}</strong>
              <small>成本 {formatMoney(result.total_cost_value)}</small>
            </article>
            <article className={`pd-stat pd-${pnlTone(result.total_pnl)}`}>
              <span>浮动盈亏</span>
              <strong className={`text-${pnlTone(result.total_pnl)}`}>{formatMoney(result.total_pnl)}</strong>
              <small>{formatPct(result.total_pnl_pct)}</small>
            </article>
          </section>

          <section className="panel pd-panel">
            <div className="pd-panel-head">
              <div>
                <h3>确定性诊断</h3>
                <p>六因子评分、中长期趋势、超跌反弹与布林KDJ RSI 策略均为系统既存结果，未调整任何阈值。</p>
              </div>
            </div>
            <div className="pd-table-wrap">
              <table className="pd-table">
                <thead>
                  <tr>
                    <th>代码 / 名称</th>
                    <th>持仓</th>
                    <th>成本 / 现价</th>
                    <th>浮动盈亏</th>
                    <th>评分 / 信号</th>
                    <th>趋势</th>
                    <th>ATR止损参考</th>
                    <th>策略提示</th>
                    <th>风险标记</th>
                  </tr>
                </thead>
                <tbody>
                  {holdings.map((holding) => (
                    <HoldingRow key={holding.symbol} holding={holding} />
                  ))}
                </tbody>
              </table>
            </div>
            {result.unavailable_symbols.length > 0 && (
              <p className="pd-footnote">
                以下持仓本地行情不足，未参与 AI 解读：{result.unavailable_symbols.join('、')}
              </p>
            )}
          </section>

          <section className="panel pd-panel">
            <div className="pd-panel-head">
              <div>
                <h3>AI 组合解读</h3>
                <p>
                  {result.ai_summary
                    ? `${result.ai_provider ?? 'AI'} · ${result.ai_model ?? ''}，内容由大模型生成，仅供研究参考。`
                    : 'AI 解读仅基于上方确定性诊断数据生成，不构成投资建议。'}
                </p>
              </div>
            </div>
            {result.ai_error && <div className="pd-ai-error">{result.ai_error}</div>}
            {!result.ai_error && result.ai_summary && (
              <div className="pd-ai-text">{result.ai_summary}</div>
            )}
            {!result.ai_error && !result.ai_summary && (
              <div className="pd-muted pd-ai-empty">本次未请求 AI 解读。</div>
            )}
          </section>

          <p className="pd-footnote">{result.data_scope}</p>
        </>
      )}

      {!result && !busy && (
        <div className="pd-empty">
          <h3>运行一次持仓诊断</h3>
          <p>读取股票管理中数量大于 0 的持仓，汇总评分、趋势、形态与两个现有策略信号，可选生成 AI 组合解读。</p>
        </div>
      )}
    </>
  )
}
