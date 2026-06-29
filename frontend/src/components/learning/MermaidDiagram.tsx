import { useEffect, useId, useRef } from 'react'
import mermaid from 'mermaid'
import { cn } from '@/lib/utils'

interface Props {
  chart: string
  title?: string
  caption?: string
  variant?: 'flow' | 'architecture'
  className?: string
}

export function MermaidDiagram({ chart, title, caption, variant = 'flow', className }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const uid = useId().replace(/:/g, '')

  useEffect(() => {
    const isDark = document.documentElement.classList.contains('dark')
    mermaid.initialize({
      startOnLoad: false,
      theme: isDark ? 'dark' : 'default',
      securityLevel: 'loose',
      flowchart: { htmlLabels: true, curve: 'basis' },
    })
    const id = `mmd-${uid}-${Date.now()}`
    if (!ref.current) return
    ref.current.innerHTML = ''
    mermaid.render(id, chart).then(({ svg }) => {
      if (ref.current) ref.current.innerHTML = svg
    })
  }, [chart, uid])

  return (
    <figure className={cn('space-y-2', className)}>
      {title && (
        <figcaption className="text-sm font-medium text-foreground">
          {variant === 'architecture' ? '模型架构' : '流程'}：{title}
        </figcaption>
      )}
      <div
        ref={ref}
        className={cn(
          'overflow-x-auto rounded-lg border p-4',
          variant === 'architecture'
            ? 'border-primary/25 bg-lab/55'
            : 'border-border bg-background/70',
        )}
        role="img"
      />
      {caption && <p className="text-xs leading-relaxed text-muted-foreground">{caption}</p>}
    </figure>
  )
}
