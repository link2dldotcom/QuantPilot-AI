import { request } from '../../services/api'
import type { PortfolioDiagnosisResult } from './types'

export type PortfolioDiagnosisPayload = {
  include_llm: boolean
  question?: string | null
}

export function runPortfolioDiagnosis(
  payload: PortfolioDiagnosisPayload,
): Promise<PortfolioDiagnosisResult> {
  return request<PortfolioDiagnosisResult>('/api/portfolio-diagnosis', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}
