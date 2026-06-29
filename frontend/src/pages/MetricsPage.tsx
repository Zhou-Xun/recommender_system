import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { FormulaCard } from '@/components/learning/MathBlock'
import { Badge } from '@/components/ui/Badge'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Skeleton } from '@/components/ui/Skeleton'
import { api } from '@/lib/api'

interface MetricDef {
  id: string
  name: string
  formula: string
  intuition: string
  when_to_use: string
}

interface MetricGroup {
  id: string
  name: string
  description: string
  metrics: MetricDef[]
}

interface MetricsGuide {
  title: string
  introduction: string
  groups: MetricGroup[]
  eval_protocol?: { name: string; description: string; steps: string[] }
}

export function MetricsPage() {
  const [guide, setGuide] = useState<MetricsGuide | null>(null)

  useEffect(() => {
    let ignore = false
    api.getMetrics().then((data) => {
      if (!ignore) setGuide(data as unknown as MetricsGuide)
    })
    return () => {
      ignore = true
    }
  }, [])

  if (!guide) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-36 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <Panel>
        <Badge tone="trace">Metric Guide</Badge>
        <h1 className="mt-4 text-3xl font-semibold tracking-tight">{guide.title}</h1>
        <p className="mt-3 max-w-3xl leading-7 text-muted-foreground">{guide.introduction}</p>
        <p className="mt-3 text-sm text-muted-foreground">
          各算法页的效果展示均使用本页定义的指标口径。详见{' '}
          <Link to="/datasets" className="font-medium text-primary hover:underline">数据集分析</Link>。
        </p>
      </Panel>

      <div className="space-y-6">
        {guide.groups.map((group) => (
          <Panel key={group.id}>
            <PanelHeader title={group.name} description={group.description} />
            <div className="mt-4 grid gap-4 lg:grid-cols-2">
              {group.metrics.map((metric) => (
                <FormulaCard
                  key={metric.id}
                  title={metric.name}
                  latex={metric.formula}
                  explanation={`${metric.intuition} 适用：${metric.when_to_use}`}
                />
              ))}
            </div>
          </Panel>
        ))}
      </div>

      {guide.eval_protocol && (
        <Panel>
          <PanelHeader title={guide.eval_protocol.name} description={guide.eval_protocol.description} />
          <ol className="mt-4 grid gap-3 sm:grid-cols-2">
            {guide.eval_protocol.steps.map((step, index) => (
              <li key={step} className="rounded-lg border border-border bg-background/70 p-4 text-sm leading-7">
                <span className="mb-2 inline-flex rounded-md bg-primary/10 px-2 py-1 font-mono text-xs text-primary">
                  step {index + 1}
                </span>
                <p>{step}</p>
              </li>
            ))}
          </ol>
        </Panel>
      )}
    </div>
  )
}
