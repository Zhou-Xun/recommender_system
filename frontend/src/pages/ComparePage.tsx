import { useCallback, useEffect, useMemo, useState } from 'react'
import { SlidersHorizontal } from '@phosphor-icons/react'
import { MetricsChart } from '@/components/learning/MetricsChart'
import { Badge } from '@/components/ui/Badge'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Skeleton } from '@/components/ui/Skeleton'
import { EmptyState } from '@/components/ui/State'
import { api } from '@/lib/api'
import type { AlgorithmSummary } from '@/lib/types'
import { CATEGORY_LABELS } from '@/lib/utils'

const DEFAULT_COMPARE = ['popular', 'usercf', 'itemcf', 'funksvd', 'fm', 'lightgcn', 'din', 'wide-deep']

export function ComparePage() {
  const [algorithms, setAlgorithms] = useState<AlgorithmSummary[]>([])
  const [selected, setSelected] = useState<string[]>(DEFAULT_COMPARE)
  const [rows, setRows] = useState<Record<string, unknown>[]>([])
  const [loading, setLoading] = useState(false)

  const runCompare = useCallback(async (algos: string[]) => {
    setLoading(true)
    try {
      const res = await api.compare(algos)
      setRows(res.rows)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let ignore = false
    api.listAlgorithms().then((items) => {
      if (!ignore) setAlgorithms(items)
    })
    Promise.resolve().then(() => {
      if (!ignore) runCompare(DEFAULT_COMPARE)
    })
    return () => {
      ignore = true
    }
  }, [runCompare])

  const toggle = (slug: string) => {
    setSelected((prev) => {
      const next = prev.includes(slug) ? prev.filter((s) => s !== slug) : [...prev, slug]
      if (next.length) runCompare(next)
      else setRows([])
      return next
    })
  }

  const byCategory = useMemo(() => {
    return algorithms.reduce<Record<string, AlgorithmSummary[]>>((acc, item) => {
      const list = acc[item.category] ?? []
      list.push(item)
      acc[item.category] = list
      return acc
    }, {})
  }, [algorithms])

  const metricKeys = rows[0]
    ? Object.keys(rows[0]).filter((k) => !['algorithm', 'algorithm_name'].includes(k))
    : []

  return (
    <div className="space-y-6">
      <Panel>
        <Badge tone="trace">Evaluation Bench</Badge>
        <h1 className="mt-4 text-3xl font-semibold tracking-tight">效果对比</h1>
        <p className="mt-2 max-w-3xl text-sm leading-7 text-muted-foreground">
          选择多个算法，在同一 MovieLens 实验口径下对比 Recall、NDCG、AUC 等指标。深度模型展示预计算结果。
        </p>
      </Panel>

      <div className="grid gap-5 lg:grid-cols-[320px_1fr]">
        <Panel as="aside" className="max-h-[76vh] overflow-y-auto p-4 lg:sticky lg:top-24 lg:self-start">
          <p className="flex items-center gap-2 text-sm font-semibold">
            <SlidersHorizontal size={17} aria-hidden />
            选择算法
          </p>
          {Object.entries(byCategory).map(([cat, items]) => (
            <div key={cat} className="mt-5">
              <p className="mb-2 text-xs font-semibold text-muted-foreground">{CATEGORY_LABELS[cat]}</p>
              <ul className="space-y-1">
                {items.map((algo) => (
                  <li key={algo.slug}>
                    <label className="flex min-h-10 cursor-pointer items-center gap-2 rounded-md px-2 text-sm transition duration-200 hover:bg-muted">
                      <input
                        type="checkbox"
                        checked={selected.includes(algo.slug)}
                        onChange={() => toggle(algo.slug)}
                        className="size-4 rounded border-border accent-primary"
                      />
                      <span className="min-w-0 flex-1 truncate">{algo.name}</span>
                      <span className="font-mono text-[10px] text-muted-foreground">{algo.demo_mode}</span>
                    </label>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </Panel>

        <Panel>
          <PanelHeader
            title="指标工作台"
            description="图表用于快速扫差异，表格保留精确数值。不同指标不能直接混成一个总分。"
            action={<Badge tone="neutral">{selected.length} selected</Badge>}
          />
          {loading ? (
            <div className="mt-6 space-y-4">
              <Skeleton className="h-72 w-full" />
              <Skeleton className="h-28 w-full" />
            </div>
          ) : rows.length ? (
            <>
              <div className="mt-5">
                <MetricsChart compareRows={rows} />
              </div>
              <div className="mt-6 overflow-x-auto rounded-lg border border-border">
                <table className="w-full min-w-[560px] text-left text-sm">
                  <thead className="bg-muted/65">
                    <tr>
                      <th className="px-4 py-3">算法</th>
                      {metricKeys.map((key) => (
                        <th key={key} className="px-4 py-3 font-mono text-xs">{key}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row) => (
                      <tr key={String(row.algorithm)} className="border-t border-border/70">
                        <td className="px-4 py-3 font-medium">{String(row.algorithm_name)}</td>
                        {metricKeys.map((key) => (
                          <td key={key} className="px-4 py-3 font-mono tabular-nums">
                            {Number(row[key]).toFixed(4)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="mt-5">
              <EmptyState title="请选择至少一个算法" description="勾选左侧算法后，这里会展示图表和指标表。" />
            </div>
          )}
        </Panel>
      </div>
    </div>
  )
}
