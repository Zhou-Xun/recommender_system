import type { ReactNode } from 'react'
import { WarningCircle, Database, MagnifyingGlass } from '@phosphor-icons/react'
import { Button } from './Button'

interface StateProps {
  title: string
  description?: string
  action?: ReactNode
  tone?: 'empty' | 'error' | 'data'
}

export function EmptyState({ title, description, action, tone = 'empty' }: StateProps) {
  const Icon = tone === 'error' ? WarningCircle : tone === 'data' ? Database : MagnifyingGlass
  return (
    <div className="rounded-lg border border-dashed border-border bg-muted/35 px-5 py-8 text-center">
      <Icon className="mx-auto text-muted-foreground" size={28} aria-hidden />
      <h3 className="mt-3 text-sm font-semibold text-foreground">{title}</h3>
      {description && <p className="mx-auto mt-1 max-w-md text-sm leading-relaxed text-muted-foreground">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <EmptyState
      tone="error"
      title="加载失败"
      description={message}
      action={onRetry ? <Button variant="outline" onClick={onRetry}>重试</Button> : undefined}
    />
  )
}
