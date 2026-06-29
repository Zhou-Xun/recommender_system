import { useState } from 'react'
import { Check, ClipboardText } from '@phosphor-icons/react'
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter'
import { oneDark, oneLight } from 'react-syntax-highlighter/dist/esm/styles/prism'
import { Button } from '@/components/ui/Button'
import { useTheme } from '@/hooks/useTheme'

interface Props {
  title: string
  code: string
  language?: string
  fileRef?: string
}

export function CodeBlock({ title, code, language = 'python', fileRef }: Props) {
  const { theme } = useTheme()
  const [copied, setCopied] = useState(false)

  const copy = async () => {
    await navigator.clipboard.writeText(code)
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1200)
  }

  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border bg-muted/55 px-4 py-2.5">
        <div className="min-w-0">
          <span className="text-sm font-semibold">{title}</span>
          {fileRef && <p className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">{fileRef}</p>}
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={copy}
          icon={copied ? <Check size={15} /> : <ClipboardText size={15} />}
        >
          {copied ? '已复制' : '复制'}
        </Button>
      </div>
      <SyntaxHighlighter
        language={language}
        style={theme === 'dark' ? oneDark : oneLight}
        customStyle={{ margin: 0, padding: '1rem', fontSize: '0.8125rem', background: 'transparent' }}
        codeTagProps={{ style: { fontFamily: 'var(--font-mono)' } }}
        showLineNumbers
      >
        {code}
      </SyntaxHighlighter>
    </div>
  )
}
