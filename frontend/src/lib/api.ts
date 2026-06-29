import type {
  AlgorithmDetail,
  AlgorithmSummary,
  DatasetInfo,
  ExperimentResult,
  RecommendItem,
} from './types'

const BASE = '/api'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const text = await res.text()
    throw new Error(text || res.statusText)
  }
  return res.json()
}

export const api = {
  health: () => fetchJson<{ status: string; sqlite_exists: boolean }>(`${BASE}/health`),

  listAlgorithms: (params?: Record<string, string>) => {
    const qs = params ? '?' + new URLSearchParams(params).toString() : ''
    return fetchJson<AlgorithmSummary[]>(`${BASE}/algorithms${qs}`)
  },

  getAlgorithm: (slug: string) => fetchJson<AlgorithmDetail>(`${BASE}/algorithms/${slug}`),

  listCategories: () =>
    fetchJson<{ id: string; count: number }[]>(`${BASE}/algorithms/categories`),

  listDatasets: () => fetchJson<DatasetInfo[]>(`${BASE}/datasets`),

  getDataset: (slug: string) => fetchJson<DatasetInfo>(`${BASE}/datasets/${slug}`),

  listDemoUsers: () => fetchJson<{ users: number[] }>(`${BASE}/recommend/users`),

  getUserHistory: (userId: number) =>
    fetchJson<{ user_id: number; history: { item_id: number; title: string; rating: number }[] }>(
      `${BASE}/recommend/users/${userId}/history`,
    ),

  recommend: (algorithm: string, userId: number, topK = 10) =>
    fetchJson<{ algorithm: string; user_id: number; items: RecommendItem[]; latency_ms: number; mode: string }>(
      `${BASE}/recommend/${algorithm}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, top_k: topK, exclude_seen: true }),
      },
    ),

  getExperiment: (algorithm: string) =>
    fetchJson<ExperimentResult>(`${BASE}/experiments/${algorithm}`),

  compare: (algorithms: string[], dataset = 'movielens-1m') =>
    fetchJson<{ dataset: string; algorithms: string[]; rows: Record<string, unknown>[] }>(
      `${BASE}/compare`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ algorithms, dataset }),
      },
    ),

  getMetrics: () => fetchJson<Record<string, unknown>>(`${BASE}/metrics`),

  getDatasetStats: () => fetchJson<Record<string, unknown>>(`${BASE}/metrics/dataset-stats`),
}
