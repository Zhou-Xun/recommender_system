import { useEffect, useRef } from 'react'
import mermaid from 'mermaid'

interface Props {
  chart: string
}

export function FlowDiagram({ chart }: Props) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    mermaid.initialize({
      startOnLoad: false,
      theme: document.documentElement.classList.contains('dark') ? 'dark' : 'default',
      securityLevel: 'loose',
    })
    const id = `mermaid-${Math.random().toString(36).slice(2)}`
    if (ref.current) {
      mermaid.render(id, chart).then(({ svg }) => {
        if (ref.current) ref.current.innerHTML = svg
      })
    }
  }, [chart])

  return (
    <div
      ref={ref}
      className="overflow-x-auto rounded-lg border border-border bg-muted/30 p-4"
      role="img"
      aria-label="算法流程图"
    />
  )
}
