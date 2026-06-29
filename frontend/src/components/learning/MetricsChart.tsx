import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ExperimentResult } from '@/lib/types'

interface Props {
  experiment?: ExperimentResult | null
  compareRows?: Record<string, unknown>[]
}

export function MetricsChart({ experiment, compareRows }: Props) {
  const chartColors = ['var(--color-primary)', 'var(--color-trace)', 'var(--color-accent)', 'oklch(58% 0.14 35)']

  if (compareRows && compareRows.length > 0) {
    const metricKeys = Object.keys(compareRows[0]).filter(
      (k) => !['algorithm', 'algorithm_name'].includes(k),
    )
    const data = compareRows.map((row) => ({
      name: String(row.algorithm_name ?? row.algorithm),
      ...Object.fromEntries(metricKeys.map((k) => [k, Number(row[k] ?? 0)])),
    }))
    return (
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
            <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} angle={-20} textAnchor="end" height={60} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip />
            <Legend />
            {metricKeys.map((key, i) => (
              <Bar key={key} dataKey={key} fill={chartColors[i % chartColors.length]} radius={[4, 4, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    )
  }

  if (!experiment) return null

  const metricCards = experiment.metrics.map((m) => (
    <div key={m.name} className="rounded-lg border border-border bg-background/75 p-4">
      <p className="text-xs text-muted-foreground">{m.name}</p>
      <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">{m.value.toFixed(4)}</p>
    </div>
  ))

  const curve = experiment.training_curve

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">{metricCards}</div>
      {experiment.is_precomputed && (
        <p className="text-xs text-muted-foreground">指标来自预计算实验（本地 CPU 演示数据集）</p>
      )}
      {curve.length > 0 && (
        <div className="h-56 w-full">
          <p className="mb-2 text-sm font-medium">训练曲线</p>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={curve}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
              <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Line type="monotone" dataKey="loss" stroke="var(--color-primary)" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  )
}
