import { useEffect, useMemo, useState } from 'react'
import {
  ArrowRight,
  Funnel,
  Graph,
  MagnifyingGlass,
  MatrixLogo,
  Path,
  SlidersHorizontal,
  Sparkle,
  Target,
} from '@phosphor-icons/react'
import { AlgorithmCard } from '@/components/learning/AlgorithmCard'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Panel } from '@/components/ui/Panel'
import { Select } from '@/components/ui/Select'
import { CardSkeleton } from '@/components/ui/Skeleton'
import { EmptyState, ErrorState } from '@/components/ui/State'
import { TextInput } from '@/components/ui/TextInput'
import { api } from '@/lib/api'
import type { AlgorithmSummary } from '@/lib/types'
import { CATEGORY_LABELS } from '@/lib/utils'

const LEARNING_PATH = [
  { id: 'collaborative-filtering', label: '协同过滤', desc: '从相似用户和相似物品开始', icon: Graph },
  { id: 'matrix-factorization', label: '矩阵分解', desc: '把稀疏评分压成隐向量', icon: MatrixLogo },
  { id: 'feature-crossing', label: '特征交叉', desc: '解释 FM 系列的二阶交互', icon: Sparkle },
  { id: 'ctr-ranking', label: 'CTR 排序', desc: '学习精排模型与点击率预估', icon: Target },
  { id: 'sequential', label: '序列推荐', desc: '处理兴趣随时间变化的问题', icon: Path },
  { id: 'graph', label: '图推荐', desc: '在用户物品图上传播协同信号', icon: Graph },
  { id: 'retrieval', label: '召回', desc: '从百万物品里先取候选集', icon: Funnel },
  { id: 'reranking', label: '重排与探索', desc: '控制多样性、新鲜度和探索', icon: SlidersHorizontal },
]

const PIPELINE = ['行为日志', '评分矩阵', '召回候选', '精排打分', '重排约束', '推荐列表']

function categoryProgress(items: AlgorithmSummary[], category: string) {
  const group = items.filter((a) => a.category === category)
  const live = group.filter((a) => a.demo_mode === 'live').length
  return { total: group.length, live }
}

export function HomePage() {
  const [algorithms, setAlgorithms] = useState<AlgorithmSummary[]>([])
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let ignore = false
    api
      .listAlgorithms()
      .then((items) => {
        if (!ignore) setAlgorithms(items)
      })
      .catch((err) => {
        if (!ignore) {
          setAlgorithms([])
          setError(
            `${err instanceof Error ? err.message : '无法连接推荐算法 API'}。请确认后端运行在 8123 端口：cd backend && uvicorn app.main:app --reload --port 8123`,
          )
        }
      })
      .finally(() => {
        if (!ignore) setLoading(false)
      })
    return () => {
      ignore = true
    }
  }, [])

  const stats = useMemo(() => {
    const live = algorithms.filter((a) => a.demo_mode === 'live').length
    const precomputed = algorithms.filter((a) => a.demo_mode === 'precomputed').length
    return [
      { label: '算法', value: algorithms.length },
      { label: '实时 Demo', value: live },
      { label: '预计算实验', value: precomputed },
      { label: '学习路径', value: LEARNING_PATH.length },
    ]
  }, [algorithms])

  const filtered = useMemo(() => {
    return algorithms.filter((a) => {
      if (category && a.category !== category) return false
      if (!query) return true
      const q = query.toLowerCase()
      return (
        a.name.toLowerCase().includes(q) ||
        a.name_en.toLowerCase().includes(q) ||
        a.summary.toLowerCase().includes(q)
      )
    })
  }, [algorithms, query, category])

  const grouped = useMemo(() => {
    const map = new Map<string, AlgorithmSummary[]>()
    for (const a of filtered) {
      const list = map.get(a.category) ?? []
      list.push(a)
      map.set(a.category, list)
    }
    return map
  }, [filtered])

  return (
    <div className="space-y-8">
      <section className="grid gap-4 lg:grid-cols-[minmax(0,0.95fr)_minmax(460px,1.05fr)]">
        <Panel className="relative overflow-hidden">
          <div className="relative z-10">
            <Badge tone="trace">Recommendation Lab</Badge>
            <h1 className="mt-4 max-w-3xl text-3xl font-semibold tracking-tight text-foreground md:text-4xl">
              用同一个工作台学完推荐算法主线
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-7 text-muted-foreground md:text-base">
              从用户行为、评分矩阵、候选召回到精排重排，把每个算法放回真实推荐系统链路里学习。
            </p>

            <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
              {stats.map((item) => (
                <div key={item.label} className="rounded-lg border border-border bg-background/65 p-3">
                  <p className="font-mono text-2xl font-semibold tabular-nums text-foreground">{item.value}</p>
                  <p className="mt-1 text-xs text-muted-foreground">{item.label}</p>
                </div>
              ))}
            </div>

            <div className="mt-6 flex flex-wrap gap-3">
              <Button
                onClick={() => document.getElementById('algorithm-workspace')?.scrollIntoView({ behavior: 'smooth' })}
                icon={<ArrowRight size={17} />}
              >
                进入算法地图
              </Button>
              <Button variant="outline" onClick={() => setCategory('collaborative-filtering')}>
                从协同过滤开始
              </Button>
            </div>
          </div>
        </Panel>

        <Panel className="lab-grid overflow-hidden" aria-label="推荐系统流程图">
          <div className="flex items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-semibold">推荐链路视图</h2>
              <p className="mt-1 text-sm text-muted-foreground">算法不是孤立清单，而是系统中的不同工位。</p>
            </div>
            <Badge tone="live">可运行</Badge>
          </div>

          <div className="mt-6 grid gap-3">
            {PIPELINE.map((step, index) => (
              <div key={step} className="grid grid-cols-[108px_1fr] items-center gap-3 sm:grid-cols-[120px_1fr]">
                <div className="rounded-md border border-border bg-card px-3 py-2">
                  <p className="font-mono text-[11px] text-primary">stage {index + 1}</p>
                  <p className="mt-0.5 text-sm font-medium">{step}</p>
                </div>
                <div className="relative h-12 overflow-hidden rounded-md border border-border bg-background/70">
                  <div className="absolute inset-y-0 left-0 bg-primary/12" style={{ width: `${22 + index * 12}%` }} />
                  <div className="absolute inset-0 flex items-center gap-2 px-3">
                    {Array.from({ length: 8 }).map((_, i) => (
                      <span
                        key={`${step}-${i}`}
                        className="h-2 rounded-full bg-trace/70"
                        style={{ width: `${10 + ((i + index) % 4) * 12}%` }}
                      />
                    ))}
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-5 grid gap-3 sm:grid-cols-3">
            {[
              ['召回', 'BPR / Two-Tower / EASE'],
              ['排序', 'LR / FM / DeepFM'],
              ['重排', 'MMR / UCB / 新鲜度'],
            ].map(([title, detail]) => (
              <div key={title} className="rounded-lg border border-border bg-card/85 p-3">
                <p className="text-sm font-semibold">{title}</p>
                <p className="mt-1 font-mono text-[11px] leading-5 text-muted-foreground">{detail}</p>
              </div>
            ))}
          </div>
        </Panel>
      </section>

      <section className="grid gap-4 lg:grid-cols-[280px_1fr]" id="algorithm-workspace">
        <Panel as="aside" className="lg:sticky lg:top-24 lg:self-start">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">学习路径</h2>
            {category && (
              <Button variant="ghost" size="sm" onClick={() => setCategory('')}>
                全部
              </Button>
            )}
          </div>
          <div className="mt-4 space-y-2">
            {LEARNING_PATH.map(({ id, label, desc, icon: Icon }) => {
              const progress = categoryProgress(algorithms, id)
              const selected = category === id
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setCategory(id)}
                  className={`flex min-h-16 w-full cursor-pointer items-center gap-3 rounded-lg border px-3 text-left transition duration-200 ${
                    selected
                      ? 'border-primary bg-primary/8 text-foreground'
                      : 'border-border bg-background/60 text-muted-foreground hover:border-primary/40 hover:text-foreground'
                  }`}
                >
                  <span className="flex size-9 shrink-0 items-center justify-center rounded-md bg-card text-primary">
                    <Icon size={18} aria-hidden />
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block text-sm font-semibold">{label}</span>
                    <span className="mt-0.5 block truncate text-xs">{desc}</span>
                  </span>
                  <span className="font-mono text-[11px] text-muted-foreground">
                    {progress.total}/{progress.live}
                  </span>
                </button>
              )
            })}
          </div>
        </Panel>

        <div className="min-w-0 space-y-5">
          <Panel padded={false} className="p-3">
            <div className="grid gap-3 md:grid-cols-[1fr_220px]">
              <label className="relative block">
                <span className="sr-only">搜索算法</span>
                <MagnifyingGlass
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground"
                  size={18}
                  aria-hidden
                />
                <TextInput
                  type="search"
                  placeholder="搜索算法、英文名或关键词"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  className="pl-10"
                />
              </label>
              <Select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="按分类筛选">
                <option value="">全部分类</option>
                {Object.entries(CATEGORY_LABELS).map(([id, label]) => (
                  <option key={id} value={id}>{label}</option>
                ))}
              </Select>
            </div>
          </Panel>

          {loading ? (
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {Array.from({ length: 6 }).map((_, i) => <CardSkeleton key={i} />)}
            </div>
          ) : error ? (
            <ErrorState
              message={error}
              onRetry={() => {
                setLoading(true)
                setError(null)
                api
                  .listAlgorithms()
                  .then(setAlgorithms)
                  .catch((err) => {
                    setAlgorithms([])
                    setError(err instanceof Error ? err.message : '无法连接推荐算法 API')
                  })
                  .finally(() => setLoading(false))
              }}
            />
          ) : grouped.size === 0 ? (
            <EmptyState title="没有匹配的算法" description="试试减少关键词，或切换到全部分类。" />
          ) : (
            <div className="space-y-8">
              {[...grouped.entries()].map(([cat, items]) => (
                <section key={cat} className="min-w-0">
                  <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
                    <div>
                      <h2 className="text-xl font-semibold">{CATEGORY_LABELS[cat] ?? cat}</h2>
                      <p className="mt-1 text-sm text-muted-foreground">
                        {items.length} 个算法，按学习顺序进入每个工作位。
                      </p>
                    </div>
                    <Badge tone="neutral">{cat}</Badge>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                    {items.map((algo) => (
                      <AlgorithmCard key={algo.slug} algo={algo} />
                    ))}
                  </div>
                </section>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
