import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, ChartBar, CheckCircle, Code, GraduationCap, StackSimple } from '@phosphor-icons/react'
import { AlgorithmSequenceNav } from '@/components/learning/AlgorithmSequenceNav'
import { ChapterReader } from '@/components/learning/ChapterReader'
import { CodeBlock } from '@/components/learning/CodeBlock'
import { DemoPanel } from '@/components/learning/DemoPanel'
import { MetricsChart } from '@/components/learning/MetricsChart'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { ErrorState } from '@/components/ui/State'
import { api } from '@/lib/api'
import type { AlgorithmDetail, AlgorithmSummary, ExperimentResult } from '@/lib/types'
import { CATEGORY_LABELS, DIFFICULTY_LABELS } from '@/lib/utils'

const DEMO_LABEL = {
  live: '实时推理',
  precomputed: '预计算样例',
  concept: '概念演示',
}

function learningGoals(algo: AlgorithmDetail) {
  const first = algo.chapters?.slice(0, 3).map((c) => `理解${c.title}`) ?? []
  const goals = first.length ? first : [algo.summary]
  return goals.slice(0, 3)
}

function prerequisites(algo: AlgorithmDetail) {
  const byCategory: Record<string, string[]> = {
    'collaborative-filtering': ['评分矩阵', '余弦相似度', 'Top-K 排序'],
    'matrix-factorization': ['线性代数', '梯度下降', '稀疏矩阵'],
    'feature-crossing': ['稀疏特征', 'CTR 二分类', '二阶交叉'],
    'ctr-ranking': ['LogLoss', 'AUC', 'Embedding'],
    sequential: ['用户行为序列', 'Next-Item 预测', '负采样'],
    graph: ['二部图', '消息传递', '链接预测'],
    retrieval: ['向量召回', '负采样', 'ANN 检索'],
    reranking: ['精排列表', '业务约束', '多目标排序'],
  }
  return byCategory[algo.category] ?? ['推荐系统基本链路', '离线评估', 'Top-K 推荐']
}

export function AlgorithmPage() {
  const { slug } = useParams<{ slug: string }>()
  const [algo, setAlgo] = useState<AlgorithmDetail | null>(null)
  const [allAlgorithms, setAllAlgorithms] = useState<AlgorithmSummary[]>([])
  const [related, setRelated] = useState<AlgorithmSummary[]>([])
  const [experiment, setExperiment] = useState<ExperimentResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!slug) return
    let ignore = false
    window.scrollTo(0, 0)

    Promise.resolve()
      .then(async () => {
        setError(null)
        setAlgo(null)
        const [detail, exp, all] = await Promise.all([
          api.getAlgorithm(slug),
          api.getExperiment(slug).catch(() => null),
          api.listAlgorithms(),
        ])
        if (ignore) return
        setAlgo(detail)
        setExperiment(exp)
        setAllAlgorithms(all)
        setRelated(all.filter((a) => detail.related.includes(a.slug)))
      })
      .catch((e) => {
        if (!ignore) setError(e instanceof Error ? e.message : '加载失败')
      })

    return () => {
      ignore = true
    }
  }, [slug])

  const goals = useMemo(() => (algo ? learningGoals(algo) : []), [algo])
  const prereq = useMemo(() => (algo ? prerequisites(algo) : []), [algo])

  if (error) {
    return <ErrorState message={error} />
  }

  if (!algo) {
    return <p className="text-muted-foreground">加载课程...</p>
  }

  const chapters = algo.chapters ?? []
  const hasChapterCode = chapters.some((c) => c.code)

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_280px]">
      <article className="min-w-0 space-y-6">
        <Panel>
          <Link to="/" className="inline-flex items-center gap-1 text-sm text-muted-foreground hover:text-primary">
            <ArrowLeft size={16} />
            返回算法地图
          </Link>

          <div className="mt-5 flex flex-wrap gap-2">
            <Badge tone="primary">{CATEGORY_LABELS[algo.category] ?? algo.category}</Badge>
            <Badge tone={algo.demo_mode === 'live' ? 'live' : algo.demo_mode === 'precomputed' ? 'trace' : 'neutral'}>
              {DEMO_LABEL[algo.demo_mode]}
            </Badge>
            <Badge tone="neutral">{DIFFICULTY_LABELS[algo.difficulty]}</Badge>
          </div>

          <div className="mt-4 grid gap-5 lg:grid-cols-[1fr_280px]">
            <div>
              <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">{algo.name}</h1>
              <p className="mt-1 font-mono text-sm text-muted-foreground">{algo.name_en}</p>
              <p className="mt-4 max-w-3xl text-base leading-8 text-muted-foreground">{algo.overview ?? algo.intuition}</p>
            </div>
            <div className="rounded-lg border border-border bg-lab/55 p-4">
              <p className="flex items-center gap-2 text-sm font-semibold">
                <GraduationCap size={18} aria-hidden />
                学完这一页
              </p>
              <ul className="mt-3 space-y-2 text-sm text-muted-foreground">
                {goals.map((goal) => (
                  <li key={goal} className="flex gap-2">
                    <CheckCircle className="mt-0.5 shrink-0 text-trace" size={16} weight="fill" aria-hidden />
                    <span>{goal}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="前置知识"
            description="先确认这些概念，读公式和代码时会顺很多。"
          />
          <div className="mt-4 flex flex-wrap gap-2">
            {prereq.map((item) => <Badge key={item} tone="neutral">{item}</Badge>)}
          </div>
        </Panel>

        {chapters.length > 0 && (
          <section>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-xl font-semibold">原理课程</h2>
                <p className="mt-1 text-sm text-muted-foreground">按章节连续阅读，公式、图和代码会在对应位置出现。</p>
              </div>
              <Button variant="outline" size="sm" icon={<ChartBar size={15} />} onClick={() => window.location.assign('/compare')}>
                效果对比
              </Button>
            </div>
            <ChapterReader chapters={chapters} slug={algo.slug} headerDiagram={algo.architecture_diagram} />
          </section>
        )}

        {!hasChapterCode && algo.code_blocks.length > 0 && (
          <Panel>
            <PanelHeader title="关键代码精读" description="这些片段是理解实现路径的最小闭环。" action={<Code size={20} className="text-muted-foreground" />} />
            <div className="mt-4 space-y-4">
              {algo.code_blocks.map((block) => (
                <CodeBlock
                  key={block.title}
                  title={block.title}
                  code={block.code}
                  language={block.language}
                  fileRef={block.file_ref ?? undefined}
                />
              ))}
            </div>
          </Panel>
        )}

        <DemoPanel algorithm={algo} />

        {experiment && (
          <Panel>
            <PanelHeader
              title="离线效果"
              description="MovieLens 1M 留一法评估。指标只回答模型在这个实验口径下的排序与预测表现。"
              action={<Button variant="outline" size="sm" onClick={() => window.location.assign('/metrics')}>指标说明</Button>}
            />
            <div className="mt-4">
              <MetricsChart experiment={experiment} />
            </div>
          </Panel>
        )}

        <AlgorithmSequenceNav currentSlug={algo.slug} algorithms={allAlgorithms} />
      </article>

      <aside className="space-y-4 lg:sticky lg:top-24 lg:self-start">
        <Panel as="aside" className="p-4">
          <p className="flex items-center gap-2 text-sm font-semibold">
            <StackSimple size={17} aria-hidden />
            课程信息
          </p>
          <dl className="mt-4 space-y-3 text-sm">
            <div>
              <dt className="text-muted-foreground">分类</dt>
              <dd className="mt-0.5 font-medium">{CATEGORY_LABELS[algo.category]}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">难度</dt>
              <dd className="mt-0.5 font-medium">{DIFFICULTY_LABELS[algo.difficulty]}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Demo</dt>
              <dd className="mt-0.5 font-medium">{DEMO_LABEL[algo.demo_mode]}</dd>
            </div>
            {algo.complexity && (
              <div>
                <dt className="text-muted-foreground">复杂度</dt>
                <dd className="mt-0.5 font-mono text-xs leading-5">{algo.complexity}</dd>
              </div>
            )}
          </dl>
        </Panel>

        {related.length > 0 && (
          <Panel as="aside" className="p-4">
            <h3 className="text-sm font-semibold">相关算法</h3>
            <ul className="mt-3 space-y-1">
              {related.map((r) => (
                <li key={r.slug}>
                  <Link
                    to={`/algorithms/${r.slug}`}
                    className="block rounded-md px-2 py-2 text-sm text-muted-foreground transition duration-200 hover:bg-muted hover:text-primary"
                  >
                    {r.name}
                  </Link>
                </li>
              ))}
            </ul>
          </Panel>
        )}
      </aside>
    </div>
  )
}
