import { Link } from 'react-router-dom'
import { ArrowRight, Cpu, Database, Graph, StackSimple } from '@phosphor-icons/react'
import { Badge } from '@/components/ui/Badge'
import type { AlgorithmSummary } from '@/lib/types'
import { CATEGORY_LABELS, DIFFICULTY_LABELS } from '@/lib/utils'

const DEMO_BADGE: Record<string, string> = {
  live: '实时 Demo',
  precomputed: '预计算',
  concept: '概念',
}

const DEMO_TONE: Record<string, 'live' | 'trace' | 'neutral'> = {
  live: 'live',
  precomputed: 'trace',
  concept: 'neutral',
}

const WHY_LEARN: Record<string, string> = {
  'collaborative-filtering': '理解协同信号从行为矩阵里怎样出现',
  'matrix-factorization': '掌握隐向量、偏置与稀疏优化',
  'feature-crossing': '看懂 CTR 特征组合的主线',
  'ctr-ranking': '进入工业精排和点击率预估',
  sequential: '学习时间顺序如何改变兴趣表达',
  graph: '把用户物品关系放到二部图上推理',
  retrieval: '理解大规模召回的向量化入口',
  reranking: '把相关性、多样性和探索放到同一列表里',
  baselines: '建立所有复杂模型的对照组',
  'advanced-topics': '观察推荐系统的前沿系统形态',
  'neural-cf': '从点积走向非线性交互建模',
}

interface Props {
  algo: AlgorithmSummary
}

export function AlgorithmCard({ algo }: Props) {
  return (
    <Link
      to={`/algorithms/${algo.slug}`}
      className="group flex min-h-[190px] flex-col rounded-lg border border-border bg-card p-4 transition duration-200 hover:-translate-y-0.5 hover:border-primary/45 hover:shadow-[0_16px_36px_color-mix(in_oklch,var(--color-primary)_12%,transparent)]"
    >
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Badge tone="primary">{CATEGORY_LABELS[algo.category] ?? algo.category}</Badge>
        <Badge tone={DEMO_TONE[algo.demo_mode]}>{DEMO_BADGE[algo.demo_mode]}</Badge>
        <span className="ml-auto rounded-full border border-border px-2 py-0.5 text-xs text-muted-foreground">
          {DIFFICULTY_LABELS[algo.difficulty]}
        </span>
      </div>
      <div className="flex items-start gap-3">
        <span className="mt-1 flex size-9 shrink-0 items-center justify-center rounded-md bg-lab text-lab-foreground">
          {algo.demo_mode === 'live' ? <Cpu size={18} /> : <Graph size={18} />}
        </span>
        <div className="min-w-0">
          <h3 className="text-base font-semibold text-card-foreground group-hover:text-primary">{algo.name}</h3>
          <p className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">{algo.name_en}</p>
        </div>
      </div>
      <p className="mt-3 flex-1 text-sm leading-relaxed text-muted-foreground">{algo.summary}</p>
      <p className="mt-3 flex items-start gap-1.5 text-xs leading-relaxed text-lab-foreground">
        <StackSimple className="mt-0.5 shrink-0" size={14} aria-hidden />
        {WHY_LEARN[algo.category] ?? '补齐推荐系统知识图谱'}
      </p>
      <div className="mt-4 flex items-center justify-between gap-3 text-xs text-muted-foreground">
        <span className="inline-flex min-w-0 items-center gap-1">
          <Database size={14} aria-hidden />
          <span className="truncate">{algo.datasets[0]}</span>
        </span>
        <span className="inline-flex shrink-0 items-center gap-1 font-medium text-primary">
          进入学习
          <ArrowRight size={14} className="transition-transform group-hover:translate-x-0.5" aria-hidden />
        </span>
      </div>
    </Link>
  )
}
