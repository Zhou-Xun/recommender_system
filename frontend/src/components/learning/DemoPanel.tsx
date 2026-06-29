import { useEffect, useMemo, useState } from 'react'
import { Brain, ClockCounterClockwise, Lightning, Play, Spinner, TreeStructure } from '@phosphor-icons/react'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Select } from '@/components/ui/Select'
import { Skeleton } from '@/components/ui/Skeleton'
import { EmptyState } from '@/components/ui/State'
import { TextInput } from '@/components/ui/TextInput'
import { api } from '@/lib/api'
import type { AlgorithmSummary, RecommendItem } from '@/lib/types'

interface Props {
  algorithm: AlgorithmSummary
}

interface HistoryItem {
  item_id: number
  title: string
  rating: number
}

function explanationSteps(algorithm: AlgorithmSummary, mode: string, count: number) {
  if (algorithm.demo_mode === 'concept') {
    return ['阅读原理章节', '观察流程图', '对照离线指标']
  }
  if (algorithm.slug === 'usercf') return ['读取用户历史', '计算相似用户', '聚合邻居评分', '输出 Top-K']
  if (algorithm.slug === 'itemcf') return ['读取用户历史', '查找相似物品', '加权历史偏好', '过滤已看电影']
  if (algorithm.slug === 'funksvd') return ['载入隐向量', '加上用户和物品偏置', '内积打分', '排序未看电影']
  if (algorithm.slug === 'lr') return ['拼接稀疏特征', '线性权重求和', 'Sigmoid 转概率', '按 CTR 排序']
  if (algorithm.slug === 'fm') return ['拼接活跃特征', '计算一阶权重', '计算二阶交叉', '输出点击概率']
  if (mode === 'precomputed') return ['读取预计算样例', '解释候选来源', `展示 ${count || 0} 个推荐`, '对照离线指标']
  return ['加载模型', '计算候选分数', '过滤已交互物品', '返回推荐列表']
}

export function DemoPanel({ algorithm }: Props) {
  const [users, setUsers] = useState<number[]>([])
  const [userId, setUserId] = useState(1)
  const [topK, setTopK] = useState(10)
  const [items, setItems] = useState<RecommendItem[]>([])
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [loading, setLoading] = useState(false)
  const [usersLoading, setUsersLoading] = useState(true)
  const [latency, setLatency] = useState<number | null>(null)
  const [mode, setMode] = useState<string>('')
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let ignore = false
    api.listDemoUsers()
      .then((r) => {
        if (ignore) return
        setUsers(r.users)
        if (r.users.length) setUserId(r.users[0])
      })
      .catch(() => setError('后端未启动或数据库未构建'))
      .finally(() => {
        if (!ignore) setUsersLoading(false)
      })
    return () => {
      ignore = true
    }
  }, [])

  useEffect(() => {
    if (!userId) return
    let ignore = false
    api.getUserHistory(userId)
      .then((r) => {
        if (!ignore) setHistory(r.history)
      })
      .catch(() => {})
    return () => {
      ignore = true
    }
  }, [userId])

  const runDemo = async () => {
    setLoading(true)
    setError(null)
    try {
      const safeTopK = Math.max(1, Math.min(20, topK))
      const res = await api.recommend(algorithm.slug, userId, safeTopK)
      setItems(res.items)
      setLatency(res.latency_ms)
      setMode(res.mode)
    } catch (e) {
      setError(e instanceof Error ? e.message : '推荐失败')
    } finally {
      setLoading(false)
    }
  }

  const canDemo = algorithm.demo_mode !== 'concept'
  const steps = useMemo(() => explanationSteps(algorithm, mode, items.length), [algorithm, items.length, mode])

  return (
    <Panel aria-labelledby="demo-heading" className="overflow-hidden">
      <PanelHeader
        title="可解释 Demo"
        description={
          canDemo
            ? `基于 MovieLens Demo 数据，${algorithm.demo_mode === 'live' ? '本地 CPU 实时推理' : '展示预计算推荐样例'}。`
            : '本页保留概念演示，用流程 trace 说明模型进入推荐链路的位置。'
        }
        action={<Badge tone={canDemo ? 'live' : 'neutral'}>{canDemo ? '可运行' : '概念演示'}</Badge>}
      />

      <div className="mt-5 grid gap-5 xl:grid-cols-[300px_1fr]">
        <div className="space-y-4">
          <div className="rounded-lg border border-border bg-background/70 p-4">
            <h3 id="demo-heading" className="flex items-center gap-2 text-sm font-semibold">
              <Lightning size={17} aria-hidden />
              演示参数
            </h3>
            {canDemo ? (
              <div className="mt-4 space-y-3">
                <label className="block text-sm">
                  <span className="mb-1.5 block font-medium">用户 ID</span>
                  <Select value={userId} onChange={(e) => setUserId(Number(e.target.value))} disabled={usersLoading}>
                    {users.map((u) => (
                      <option key={u} value={u}>用户 {u}</option>
                    ))}
                  </Select>
                </label>
                <label className="block text-sm">
                  <span className="mb-1.5 block font-medium">Top-K</span>
                  <TextInput
                    type="number"
                    min={1}
                    max={20}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                  />
                </label>
                <Button className="w-full" onClick={runDemo} disabled={loading || usersLoading} icon={loading ? <Spinner className="animate-spin" size={18} /> : <Play size={18} weight="fill" />}>
                  生成推荐
                </Button>
              </div>
            ) : (
              <EmptyState title="暂无实时推理" description="先阅读章节里的公式、流程和关键代码，再对照离线指标理解适用边界。" />
            )}
          </div>

          <div className="rounded-lg border border-border bg-lab/55 p-4">
            <h3 className="flex items-center gap-2 text-sm font-semibold">
              <TreeStructure size={17} aria-hidden />
              推理 Trace
            </h3>
            <ol className="mt-3 space-y-2">
              {steps.map((step, index) => (
                <li key={step} className="grid grid-cols-[26px_1fr] gap-2 text-sm">
                  <span className="flex size-6 items-center justify-center rounded-md bg-card font-mono text-[11px] text-primary">
                    {index + 1}
                  </span>
                  <span className="leading-6 text-muted-foreground">{step}</span>
                </li>
              ))}
            </ol>
          </div>
        </div>

        <div className="min-w-0 space-y-4">
          {history.length > 0 && (
            <div className="rounded-lg border border-border bg-background/70 p-4">
              <h3 className="flex items-center gap-2 text-sm font-semibold">
                <ClockCounterClockwise size={17} aria-hidden />
                用户最近历史
              </h3>
              <ul className="mt-3 flex flex-wrap gap-2">
                {history.map((h) => (
                  <li key={h.item_id} className="rounded-full border border-border bg-card px-3 py-1.5 text-xs">
                    <span className="font-medium">{h.title}</span>
                    <span className="ml-2 text-muted-foreground">{h.rating} 分</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {error && <p className="rounded-md border border-danger/30 bg-danger/10 px-4 py-3 text-sm text-danger" role="alert">{error}</p>}

          {loading ? (
            <div className="rounded-lg border border-border bg-background/70 p-4">
              <Skeleton className="h-5 w-36" />
              <div className="mt-4 space-y-2">
                {Array.from({ length: 5 }).map((_, i) => <Skeleton key={i} className="h-12 w-full" />)}
              </div>
            </div>
          ) : items.length > 0 ? (
            <div className="rounded-lg border border-border bg-background/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h3 className="flex items-center gap-2 text-sm font-semibold">
                  <Brain size={17} aria-hidden />
                  推荐结果与分数拆解
                </h3>
                <div className="flex flex-wrap gap-2">
                  {latency != null && <Badge tone="neutral">{latency.toFixed(1)} ms</Badge>}
                  {mode && <Badge tone={mode === 'live' ? 'live' : 'trace'}>{mode === 'live' ? '实时' : '预计算'}</Badge>}
                </div>
              </div>
              <ol className="mt-4 space-y-2">
                {items.map((item, i) => (
                  <li
                    key={item.item_id}
                    className="grid gap-3 rounded-md border border-border bg-card px-3 py-3 sm:grid-cols-[34px_1fr_86px]"
                  >
                    <span className="flex size-8 items-center justify-center rounded-md bg-primary/10 font-mono text-sm font-semibold text-primary">
                      {i + 1}
                    </span>
                    <div className="min-w-0">
                      <p className="truncate font-medium">{item.title}</p>
                      <p className="mt-1 text-xs text-muted-foreground">{item.reason ?? '模型预测分数较高'}</p>
                    </div>
                    <div className="sm:text-right">
                      <p className="font-mono text-sm font-semibold tabular-nums text-foreground">{item.score.toFixed(3)}</p>
                      <p className="text-[11px] text-muted-foreground">score</p>
                    </div>
                  </li>
                ))}
              </ol>
            </div>
          ) : (
            <EmptyState
              tone="data"
              title={canDemo ? '等待生成推荐' : '概念算法页面'}
              description={canDemo ? '选择用户和 Top-K 后运行 Demo，这里会展示结果、分数和推理过程。' : '该算法更适合用结构图和伪代码讲清原理。'}
            />
          )}
        </div>
      </div>
    </Panel>
  )
}
