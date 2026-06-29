export interface AlgorithmSummary {
  slug: string
  name: string
  name_en: string
  category: string
  difficulty: string
  datasets: string[]
  tags: string[]
  demo_mode: 'live' | 'precomputed' | 'concept'
  summary: string
}

export interface AlgorithmDetail extends AlgorithmSummary {
  intuition: string
  overview?: string
  chapters?: {
    step: number
    title: string
    body: string
    diagram?: string
    latex?: { title?: string; latex: string; explanation?: string }
    code?: { title: string; code: string; language?: string; file_ref?: string }
  }[]
  architecture_diagram?: string | null
  use_cases: string[]
  assumptions: string[]
  formulas: { title: string; latex: string; explanation: string }[]
  flow_steps: { id: string; label: string; description: string }[]
  mermaid_flow: string | null
  code_blocks: { language: string; title: string; code: string; file_ref?: string }[]
  related: string[]
  complexity: string | null
}

export interface DatasetInfo {
  slug: string
  name: string
  description: string
  source_url: string
  license_note: string
  fields: { name: string; type: string; description: string }[]
  applicable_algorithms: string[]
  available_locally: boolean
}

export interface RecommendItem {
  item_id: number
  title: string
  score: number
  reason?: string
}

export interface ExperimentResult {
  algorithm: string
  dataset: string
  split: string
  metrics: { name: string; value: number; higher_is_better: boolean }[]
  training_config: Record<string, unknown>
  training_curve: { epoch: number; loss: number }[]
  is_precomputed: boolean
}
