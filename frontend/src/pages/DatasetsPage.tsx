import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { CheckCircle, Database, XCircle } from '@phosphor-icons/react'
import { Badge } from '@/components/ui/Badge'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Skeleton } from '@/components/ui/Skeleton'
import { api } from '@/lib/api'
import type { DatasetInfo } from '@/lib/types'

interface DatasetStats {
  dataset: string
  name: string
  summary: {
    users: number
    items: number
    ratings: number
    avg_rating: number
    sparsity: number
    density_pct: number
  }
  rating_histogram: { rating: number; count: number }[]
  user_activity_buckets: Record<string, number>
  top_movies: { title: string; cnt: number; avg_r: number }[]
  top_genres: { genre: string; count: number }[]
  teaching_notes: string[]
}

export function DatasetsPage() {
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [stats, setStats] = useState<DatasetStats | null>(null)

  useEffect(() => {
    let ignore = false
    api.listDatasets().then((items) => {
      if (!ignore) setDatasets(items)
    })
    api.getDatasetStats().then((data) => {
      if (!ignore) setStats(data as unknown as DatasetStats)
    })
    return () => {
      ignore = true
    }
  }, [])

  const ml = datasets.find((d) => d.slug === 'movielens-1m')
  const ordered = ml ? [ml, ...datasets.filter((d) => d.slug !== 'movielens-1m')] : datasets

  return (
    <div className="space-y-6">
      <Panel>
        <Badge tone="trace">Dataset Bench</Badge>
        <h1 className="mt-4 text-3xl font-semibold tracking-tight">数据集</h1>
        <p className="mt-2 max-w-3xl text-sm leading-7 text-muted-foreground">
          主线数据集为 MovieLens 1M。所有可运行算法的离线实验都应回到数据规模、稀疏度和评分分布上理解。
          <Link to="/metrics" className="ml-1 font-medium text-primary hover:underline">查看评价指标</Link>
        </p>
      </Panel>

      {!stats?.summary ? (
        <div className="space-y-4">
          <Skeleton className="h-40 w-full" />
          <Skeleton className="h-80 w-full" />
        </div>
      ) : (
        <Panel>
          <PanelHeader
            title={`${stats.name}: 数据剖面`}
            description="推荐算法的难点通常不是公式本身，而是稀疏、高基数和长尾分布。"
            action={<Badge tone="live">本地数据已构建</Badge>}
          />
          <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
            {[
              { label: '用户数', value: stats.summary.users.toLocaleString() },
              { label: '电影数', value: stats.summary.items.toLocaleString() },
              { label: '评分数', value: stats.summary.ratings.toLocaleString() },
              { label: '平均评分', value: stats.summary.avg_rating.toFixed(2) },
              { label: '稀疏度', value: `${(stats.summary.sparsity * 100).toFixed(1)}%` },
              { label: '矩阵密度', value: `${stats.summary.density_pct}%` },
            ].map((item) => (
              <div key={item.label} className="rounded-lg border border-border bg-background/70 p-4">
                <p className="text-xs text-muted-foreground">{item.label}</p>
                <p className="mt-1 font-mono text-xl font-semibold tabular-nums">{item.value}</p>
              </div>
            ))}
          </div>

          <div className="mt-8 grid gap-6 xl:grid-cols-2">
            <div className="rounded-lg border border-border bg-background/70 p-4">
              <h3 className="text-sm font-semibold">评分分布</h3>
              <div className="mt-3 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stats.rating_histogram}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
                    <XAxis dataKey="rating" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="var(--color-primary)" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="rounded-lg border border-border bg-background/70 p-4">
              <h3 className="text-sm font-semibold">用户活跃度分布</h3>
              <div className="mt-3 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={Object.entries(stats.user_activity_buckets).map(([bucket, count]) => ({ bucket, count }))}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
                    <XAxis dataKey="bucket" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="var(--color-trace)" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="mt-8 grid gap-6 xl:grid-cols-3">
            <div className="rounded-lg border border-border bg-background/70 p-4 xl:col-span-2">
              <h3 className="text-sm font-semibold">热门电影 Top 10</h3>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full min-w-[520px] text-left text-sm">
                  <thead className="text-xs text-muted-foreground">
                    <tr>
                      <th className="py-2 pr-4">电影</th>
                      <th className="py-2 pr-4">评分数</th>
                      <th className="py-2 pr-4">均分</th>
                    </tr>
                  </thead>
                  <tbody>
                    {stats.top_movies.slice(0, 10).map((movie) => (
                      <tr key={movie.title} className="border-t border-border/70">
                        <td className="max-w-[320px] truncate py-2 pr-4 font-medium">{movie.title}</td>
                        <td className="py-2 pr-4 font-mono tabular-nums">{movie.cnt}</td>
                        <td className="py-2 pr-4 font-mono tabular-nums">{movie.avg_r}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div className="rounded-lg border border-border bg-lab/55 p-4">
              <h3 className="text-sm font-semibold">教学要点</h3>
              <ul className="mt-3 space-y-2 text-sm leading-6 text-muted-foreground">
                {stats.teaching_notes.map((note) => (
                  <li key={note} className="flex gap-2">
                    <Database className="mt-0.5 shrink-0 text-trace" size={16} aria-hidden />
                    <span>{note}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </Panel>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        {ordered.map((dataset) => (
          <Panel key={dataset.slug} as="article">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="text-xl font-semibold">{dataset.name}</h2>
                <p className="mt-1 font-mono text-xs text-muted-foreground">{dataset.slug}</p>
              </div>
              {dataset.available_locally ? (
                <Badge tone="live"><CheckCircle size={14} weight="fill" /> 本地可用</Badge>
              ) : (
                <Badge tone="neutral"><XCircle size={14} /> 需下载</Badge>
              )}
            </div>
            <p className="mt-4 text-sm leading-7 text-muted-foreground">{dataset.description}</p>
            <p className="mt-3 text-xs leading-5 text-muted-foreground">
              <span className="font-medium text-foreground">许可：</span>{dataset.license_note}
            </p>
            <a
              href={dataset.source_url}
              target="_blank"
              rel="noopener noreferrer"
              className="mt-3 inline-flex min-h-10 items-center rounded-md border border-border px-3 text-sm font-medium text-primary transition duration-200 hover:border-primary/45 hover:bg-primary/5"
            >
              官方下载地址
            </a>
            <h3 className="mt-5 text-sm font-semibold">字段结构</h3>
            <ul className="mt-3 grid gap-2 text-sm text-muted-foreground">
              {dataset.fields.map((field) => (
                <li key={field.name} className="rounded-md border border-border bg-background/70 p-3">
                  <code className="font-mono text-xs text-primary">{field.name}</code>
                  <span className="ml-2 text-xs">({field.type})</span>
                  <p className="mt-1 leading-6">{field.description}</p>
                </li>
              ))}
            </ul>
          </Panel>
        ))}
      </div>
    </div>
  )
}
