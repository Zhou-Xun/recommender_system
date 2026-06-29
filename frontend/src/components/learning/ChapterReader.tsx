import { BookOpen, Code, ListChecks } from '@phosphor-icons/react'
import { CodeBlock } from '@/components/learning/CodeBlock'
import { FormulaCard } from '@/components/learning/MathBlock'
import { MermaidDiagram } from '@/components/learning/MermaidDiagram'
import { Badge } from '@/components/ui/Badge'
import { Panel } from '@/components/ui/Panel'

export interface ChapterFormula {
  title?: string
  latex: string
  explanation?: string
}

export interface ChapterCode {
  title: string
  code: string
  language?: string
  file_ref?: string
}

export interface Chapter {
  step: number
  title: string
  body: string
  diagram?: string
  latex?: ChapterFormula
  code?: ChapterCode
}

interface Props {
  chapters: Chapter[]
  slug: string
  headerDiagram?: string | null
}

export function ChapterReader({ chapters, slug, headerDiagram }: Props) {
  if (!chapters.length) return null

  return (
    <div className="space-y-5">
      {headerDiagram && (
        <Panel className="overflow-hidden">
          <MermaidDiagram chart={headerDiagram} title="整体结构" variant="architecture" />
        </Panel>
      )}

      <div className="grid gap-5 lg:grid-cols-[230px_1fr]">
        <nav className="lg:sticky lg:top-24 lg:self-start" aria-label="章节目录">
          <Panel as="aside" className="p-4">
            <p className="mb-3 flex items-center gap-2 text-sm font-semibold">
              <ListChecks size={17} aria-hidden />
              章节目录
            </p>
            <ol className="space-y-1">
              {chapters.map((ch) => (
                <li key={ch.step}>
                  <a
                    href={`#${slug}-step-${ch.step}`}
                    className="block rounded-md px-3 py-2 text-sm leading-snug text-muted-foreground transition duration-200 hover:bg-muted hover:text-foreground"
                  >
                    <span className="font-mono text-[11px] text-primary">step {ch.step}</span>
                    <span className="mt-0.5 block">{ch.title}</span>
                  </a>
                </li>
              ))}
            </ol>
          </Panel>
        </nav>

        <div className="min-w-0 space-y-5">
          {chapters.map((chapter) => (
            <Panel
              key={chapter.step}
              as="article"
              id={`${slug}-step-${chapter.step}`}
              className="scroll-mt-28"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <Badge tone="primary">step {chapter.step}</Badge>
                  <h3 className="mt-3 text-xl font-semibold tracking-tight">{chapter.title}</h3>
                </div>
                <BookOpen className="text-muted-foreground" size={22} aria-hidden />
              </div>

              <div className="mt-4 space-y-4 text-sm leading-7 text-muted-foreground">
                {chapter.body.split('\n\n').map((para) => (
                  <p key={para.slice(0, 48)}>{para}</p>
                ))}
              </div>

              {chapter.latex && (
                <div className="mt-5">
                  <FormulaCard
                    title={chapter.latex.title ?? chapter.title}
                    latex={chapter.latex.latex}
                    explanation={chapter.latex.explanation ?? ''}
                  />
                </div>
              )}

              {chapter.diagram && (
                <div className="mt-5">
                  <MermaidDiagram chart={chapter.diagram} title={chapter.title} variant="flow" />
                </div>
              )}

              {chapter.code && (
                <div className="mt-5">
                  <div className="mb-2 flex items-center gap-2 text-sm font-semibold">
                    <Code size={17} aria-hidden />
                    关键代码精读
                  </div>
                  <CodeBlock
                    title={chapter.code.title}
                    code={chapter.code.code}
                    language={chapter.code.language}
                    fileRef={chapter.code.file_ref}
                  />
                </div>
              )}
            </Panel>
          ))}
        </div>
      </div>
    </div>
  )
}
