import { useTranslation } from 'react-i18next'

import type { CitationFacts } from '@/api/lightrag'
import Badge from '@/components/ui/Badge'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/Tooltip'

/**
 * The "Influential" badge of a citation, with what Semantic Scholar means by it and, when the
 * library knows them, how many citing sentences it holds for this citation and their intents.
 */
const InfluentialBadge = ({ facts }: { facts?: CitationFacts | null }) => {
  const { t } = useTranslation()
  const parts = [
    facts?.n_contexts ? t('citationGraph.influentialTip.sentences', { count: facts.n_contexts }) : '',
    facts?.intents?.length ? t('citationGraph.influentialTip.intents', { list: facts.intents.join(', ') }) : ''
  ].filter(Boolean)
  const tip = [
    t('citationGraph.influentialTip.explain'),
    parts.length ? t('citationGraph.influentialTip.here', { parts: parts.join('; ') }) : ''
  ]
    .filter(Boolean)
    .join('\n\n')
  return (
    <TooltipProvider delayDuration={200}>
      <Tooltip>
        <TooltipTrigger asChild>
          <Badge variant="secondary" className="font-normal" tabIndex={0}>
            {t('citationGraph.influential')}
          </Badge>
        </TooltipTrigger>
        <TooltipContent side="top" className="max-w-[min(24rem,calc(100vw-2rem))]">
          {tip}
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )
}

export default InfluentialBadge
