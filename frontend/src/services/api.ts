export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  })
  const data: unknown = await response.json().catch(() => null)

  if (!response.ok) {
    const body = typeof data === 'object' && data !== null ? data as Record<string, unknown> : null
    const detail = body?.detail
    const message = typeof detail === 'string'
      ? detail
      : detail
        ? JSON.stringify(detail)
        : `请求失败（HTTP ${response.status}）`
    throw new Error(message)
  }

  return data as T
}
