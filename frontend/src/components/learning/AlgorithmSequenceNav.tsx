import { Link } from 'react-router-dom'
import { CaretLeft, CaretRight } from '@phosphor-icons/react'
import type { AlgorithmSummary } from '@/lib/types'

interface Props {
  currentSlug: string
  algorithms: AlgorithmSummary[]
}

export function AlgorithmSequenceNav({ currentSlug, algorithms }: Props) {
  const idx = algorithms.findIndex((a) => a.slug === currentSlug)
  if (idx < 0) return null

  const prev = idx > 0 ? algorithms[idx - 1] : null
  const next = idx < algorithms.length - 1 ? algorithms[idx + 1] : null

  if (!prev && !next) return null

  return (
    <nav
      className="grid gap-3 border-t border-border pt-6 sm:grid-cols-2"
      aria-label="算法学习顺序导航"
    >
      {prev ? (
        <Link
          to={`/algorithms/${prev.slug}`}
          className="group flex min-h-16 items-center gap-2 rounded-lg border border-border bg-card px-4 py-3 transition-colors duration-200 hover:border-primary/40 hover:bg-muted/50"
        >
          <CaretLeft size={18} className="shrink-0 text-muted-foreground group-hover:text-primary" />
          <div className="min-w-0">
            <p className="text-xs text-muted-foreground">上一个算法</p>
            <p className="truncate font-medium">{prev.name}</p>
          </div>
        </Link>
      ) : (
        <div className="hidden sm:block" />
      )}
      {next ? (
        <Link
          to={`/algorithms/${next.slug}`}
          className="group flex min-h-16 items-center justify-end gap-2 rounded-lg border border-border bg-card px-4 py-3 text-right transition-colors duration-200 hover:border-primary/40 hover:bg-muted/50"
        >
          <div className="min-w-0">
            <p className="text-xs text-muted-foreground">下一个算法</p>
            <p className="truncate font-medium">{next.name}</p>
          </div>
          <CaretRight size={18} className="shrink-0 text-muted-foreground group-hover:text-primary" />
        </Link>
      ) : (
        <div className="flex-1" />
      )}
    </nav>
  )
}
