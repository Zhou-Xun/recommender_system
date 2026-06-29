import { useMemo } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { cn } from '@/lib/utils'

interface MathBlockProps {
  latex: string
  display?: boolean
  className?: string
}

export function MathBlock({ latex, display = true, className }: MathBlockProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        displayMode: display,
        throwOnError: false,
        strict: 'ignore',
        trust: true,
        output: 'html',
      })
    } catch {
      return `<span class="text-red-600">${latex}</span>`
    }
  }, [latex, display])

  return (
    <div
      className={cn(
        'math-preview overflow-x-auto rounded-lg border border-border bg-background/80 px-5 py-4 text-center',
        display && 'min-h-[3.5rem] flex items-center justify-center',
        className,
      )}
      dangerouslySetInnerHTML={{ __html: html }}
      aria-label="数学公式"
    />
  )
}

interface FormulaCardProps {
  title: string
  latex: string
  explanation: string
}

export function FormulaCard({ title, latex, explanation }: FormulaCardProps) {
  return (
    <article className="rounded-lg border border-border bg-lab/60 p-4">
      <h3 className="text-sm font-semibold text-lab-foreground">{title}</h3>
      <div className="mt-4">
        <MathBlock latex={latex} />
      </div>
      <p className="mt-4 text-sm leading-relaxed text-muted-foreground">{explanation}</p>
    </article>
  )
}
