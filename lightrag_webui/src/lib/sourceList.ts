import type { SourceLabel } from '@/api/lightrag'

const KEY_RE = /^[A-Z0-9]{8}$/

/** The Zotero storage key a corpus file path starts with (`<KEY>__slug.md`), or undefined. */
export const zoteroKeyOfPath = (path: string): string | undefined => {
  const name = (path.split(/[\\/]/).pop() ?? '').replace(/\.md$/, '')
  const key = name.split('__')[0]
  return KEY_RE.test(key) ? key : undefined
}

/**
 * A `...truncated...(KEEP 75/100)` entry of a source list, which stands for the sources the
 * server left out: how many (null when the entry does not say, as in `(KEEP Old)` or `(FIFO)`),
 * or undefined for a real path.
 */
export const omittedSources = (path: string): number | null | undefined => {
  const match = /^\.\.\..+\.\.\.\(\w+(?: (?:(\d+)\/(\d+)|\w+))?\)$/.exec(path)
  if (!match) return undefined
  return match[1] === undefined ? null : Math.max(0, Number(match[2]) - Number(match[1]))
}

/** "Short authors Year · Title": a source without its DOI. */
export const sourceHead = (entry: SourceLabel): string =>
  [[entry.short_authors, entry.year].filter(Boolean).join(' '), entry.title].filter(Boolean).join(' · ')
