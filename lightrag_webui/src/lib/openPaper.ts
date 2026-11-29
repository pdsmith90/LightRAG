import { toast } from 'sonner'
import type { TFunction } from 'i18next'

import { getPaperFile } from '@/api/lightrag'
import { isAuthenticationRequiredError } from '@/api/errors'

// A paper as the server names it: a DOI, an attachment key or a parent item key, and attachment keys.
export type PaperTarget = { paper?: string; doi?: string | null; keys?: string[] }

// The PDF's object URL lives this long: the browser's PDF viewer reads it again when the
// reader downloads or prints, so it is not revoked as soon as the viewer has it.
const OBJECT_URL_TTL_MS = 10 * 60 * 1000

/** The DOI's page on doi.org, each segment of the DOI escaped. */
export const doiUrl = (doi: string): string =>
  'https://doi.org/' +
  doi
    .trim()
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/')

/** The DOI a doi.org link points to (as the answer's references write it), or undefined. */
export const doiFromUrl = (href: string | undefined): string | undefined => {
  const match = /^https?:\/\/(?:dx\.)?doi\.org\/(10\..+)$/i.exec(href ?? '')
  if (!match) return undefined
  try {
    return decodeURIComponent(match[1])
  } catch {
    return match[1]
  }
}

/** Whether the click was a plain left click: modifier and middle clicks keep the browser's default. */
export const isPlainClick = (event: {
  button: number
  ctrlKey: boolean
  metaKey: boolean
  shiftKey: boolean
  altKey: boolean
}): boolean => event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey

// Targets being opened now: a second click on the same paper meanwhile opens nothing.
const inFlight = new Set<string>()

/**
 * Open a paper in a new tab: the library's own PDF when the server holds one, else the DOI page.
 *
 * The tab opens at once (a pop-up opened after the request would no longer count as the click's
 * doing), says it is opening, and is then sent to the PDF, or to doi.org when the library has no
 * PDF or cannot be reached. With no PDF and no DOI the tab closes and a toast says so. While a
 * paper is being opened, another call for the same paper does nothing.
 */
export const openPaper = async (target: PaperTarget, t: TFunction): Promise<void> => {
  const doi = target.doi?.trim() || ''
  const id = JSON.stringify([target.paper ?? '', doi, target.keys ?? []])
  if (inFlight.has(id)) return
  inFlight.add(id)
  try {
    await openInNewTab(target, doi, t)
  } finally {
    inFlight.delete(id)
  }
}

const openInNewTab = async (target: PaperTarget, doi: string, t: TFunction): Promise<void> => {
  const win = window.open('', '_blank')
  if (!win) {
    toast.error(t('citationGraph.paperLink.popupBlocked'))
    return
  }
  try {
    win.document.title = t('citationGraph.paperLink.opening')
    win.document.body.textContent = t('citationGraph.paperLink.opening')
  } catch {
    // the tab only shows a note while it waits
  }
  try {
    const blob = await getPaperFile(target.paper || doi, target.keys ?? [])
    // The PDF viewer's own download names the file after this blob URL, not after the PDF.
    const url = URL.createObjectURL(blob)
    setTimeout(() => URL.revokeObjectURL(url), OBJECT_URL_TTL_MS)
    win.location.href = url
  } catch (error) {
    if (isAuthenticationRequiredError(error)) {
      win.close()
    } else if (doi) {
      // A link clicked in the new tab's own document leaves with no Referer and cannot reach
      // back into this page; setting the tab's location from here would send this page as referrer.
      win.opener = null
      const link = win.document.createElement('a')
      link.rel = 'noreferrer noopener'
      link.href = doiUrl(doi)
      win.document.body.appendChild(link)
      link.click()
    } else {
      win.close()
      toast.error(t('citationGraph.paperLink.nothing'))
    }
  }
}
