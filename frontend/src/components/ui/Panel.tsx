import type { HTMLAttributes, ReactNode } from 'react'
import { cn } from '@/lib/utils'

interface PanelProps extends HTMLAttributes<HTMLElement> {
  as?: 'section' | 'article' | 'aside' | 'div'
  children: ReactNode
  padded?: boolean
}

export function Panel({ as: Comp = 'section', className, children, padded = true, ...props }: PanelProps) {
  return (
    <Comp className={cn('lab-surface rounded-lg', padded && 'p-5 md:p-6', className)} {...props}>
      {children}
    </Comp>
  )
}

export function PanelHeader({
  className,
  title,
  description,
  action,
}: {
  className?: string
  title: string
  description?: string
  action?: ReactNode
}) {
  return (
    <div className={cn('flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between', className)}>
      <div className="min-w-0">
        <h2 className="text-lg font-semibold tracking-tight text-foreground">{title}</h2>
        {description && <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted-foreground">{description}</p>}
      </div>
      {action}
    </div>
  )
}
