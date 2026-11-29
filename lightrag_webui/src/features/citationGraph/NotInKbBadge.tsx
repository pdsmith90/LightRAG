import { useCallback, useRef, useState, type ChangeEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'

import {
  getPaperKbStatus,
  ingestPaperNext,
  uploadDocument,
  type PaperKbState
} from '@/api/lightrag'
import Button from '@/components/ui/Button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/Popover'
import { doiUrl } from '@/lib/openPaper'
import { errorMessage } from '@/lib/utils'
import { useFetched } from './useFetched'

// What a PDF the user adds is filed under: the server answers with the DOI of the Zotero item.
const sameDoi = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase()

/**
 * "Not in the knowledge base" as a button: it opens what the server knows about the paper
 * (waiting for ingest, queued, no PDF, ...), a link to its DOI, and the action that fits:
 * release a held paper ahead of the next wave, or upload a PDF Zotero lacks.
 */
const NotInKbBadge = ({
  paper,
  doi,
  keys
}: {
  paper: string
  doi?: string | null
  keys?: string[]
}) => {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const [queued, setQueued] = useState(false)
  const [uploaded, setUploaded] = useState(false)
  const [busy, setBusy] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const keyList = keys?.join(',') ?? ''
  const load = useCallback(
    () => getPaperKbStatus(paper, keyList ? keyList.split(',') : []),
    [paper, keyList]
  )
  const { data, error, loading } = useFetched(open ? load : null)

  const state: PaperKbState | undefined = queued ? 'queued' : data?.state
  const knownDoi = doi || data?.doi || null

  const ingestNext = async () => {
    setBusy(true)
    try {
      await ingestPaperNext(paper, keyList ? keyList.split(',') : [])
      setQueued(true)
      toast.success(t('citationGraph.kb.queuedToast'))
    } catch (err) {
      toast.error(t('citationGraph.kb.actionError', { message: errorMessage(err) }))
    } finally {
      setBusy(false)
    }
  }

  const upload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    setBusy(true)
    try {
      const result = await uploadDocument(file)
      setUploaded(true)
      toast.success(result.message)
      // A Zotero upload that made a new item (a stub or a CrossRef record) did not attach the PDF to
      // this paper's item.
      if ('metadata' in result && result.metadata !== 'existing') {
        toast.warning(t('citationGraph.kb.separateItem'))
      }
      const filedUnder = 'doi' in result ? result.doi : ''
      if (filedUnder && knownDoi && !sameDoi(filedUnder, knownDoi)) {
        toast.warning(t('citationGraph.kb.otherDoi', { doi: filedUnder, expected: knownDoi }))
      }
    } catch (err) {
      toast.error(t('citationGraph.kb.actionError', { message: errorMessage(err) }))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" className="h-5 rounded-md px-1.5 py-0 text-xs font-normal">
          {t('citationGraph.notInKb')}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" avoidCollisions collisionPadding={8} className="flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2 p-3 text-sm">
        {loading && <p className="text-muted-foreground">{t('citationGraph.loading')}</p>}
        {!!error && !loading && (
          <p className="text-destructive">
            {t('citationGraph.kb.statusError', { message: errorMessage(error) })}
          </p>
        )}
        {state && <p>{t(`citationGraph.kb.state.${state}`)}</p>}
        {knownDoi && (
          <a
            className="w-fit text-blue-600 hover:underline dark:text-blue-400"
            href={doiUrl(knownDoi)}
            target="_blank"
            rel="noreferrer"
          >
            {t('citationGraph.kb.openDoi')}
          </a>
        )}
        {state === 'held' && data?.can_queue && (
          <Button size="sm" className="w-fit" disabled={busy} onClick={ingestNext}>
            {t('citationGraph.kb.ingestNext')}
          </Button>
        )}
        {state === 'no_pdf' && data?.upload && !uploaded && (
          <>
            <Button size="sm" className="w-fit" disabled={busy} onClick={() => fileInput.current?.click()}>
              {t('citationGraph.kb.upload')}
            </Button>
            <input
              ref={fileInput}
              type="file"
              accept="application/pdf,.pdf"
              className="hidden"
              onChange={upload}
            />
          </>
        )}
      </PopoverContent>
    </Popover>
  )
}

export default NotInKbBadge
