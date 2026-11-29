import type { KeyboardEvent, MouseEvent, ReactNode } from 'react'
import { useTranslation } from 'react-i18next'

import { doiUrl, isPlainClick, openPaper } from '@/lib/openPaper'
import { cn } from '@/lib/utils'

/**
 * A paper as a link: a click opens the library's PDF of it, or its DOI page when the library has
 * none (see openPaper). The link's address is the DOI page, so a modifier click (new tab, copy
 * link) and a middle click do what a browser does with a link. `isolate` keeps the click from
 * reaching a list option the link sits in.
 */
const PaperLink = ({
  paper,
  doi,
  keys,
  children,
  className,
  title,
  isolate = false
}: {
  paper?: string
  doi?: string | null
  keys?: string[]
  children?: ReactNode
  className?: string
  title?: string
  isolate?: boolean
}) => {
  const { t } = useTranslation()
  const text = children ?? doi ?? paper
  if (!doi && !paper && !keys?.length) return <span className={className}>{text}</span>

  const open = () => void openPaper({ paper, doi, keys }, t)
  const onClick = (event: MouseEvent) => {
    if (isolate) event.stopPropagation()
    if (!isPlainClick(event)) return
    event.preventDefault()
    event.stopPropagation()
    open()
  }
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== 'Enter') return
    event.preventDefault()
    event.stopPropagation()
    open()
  }
  const stop = isolate ? (event: { stopPropagation: () => void }) => event.stopPropagation() : undefined

  return (
    <a
      className={cn('text-blue-600 hover:underline dark:text-blue-400', className)}
      href={doi ? doiUrl(doi) : undefined}
      target="_blank"
      rel="noreferrer"
      // without an address a link is neither focusable nor a link to a screen reader
      role={doi ? undefined : 'link'}
      tabIndex={doi ? undefined : 0}
      title={title ?? t('citationGraph.paperLink.tooltip')}
      onClick={onClick}
      onKeyDown={doi ? undefined : onKeyDown}
      onPointerDown={stop}
      onMouseDown={stop}
    >
      {text}
    </a>
  )
}

export default PaperLink
