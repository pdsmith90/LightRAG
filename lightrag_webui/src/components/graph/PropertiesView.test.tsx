/// <reference types="bun" />
import { afterEach, beforeEach, describe, expect, mock, test } from 'bun:test'
import { act, fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { UndirectedGraph } from 'graphology'

import { __setAxiosAdapterForTests } from '@/api/lightrag'
import { renderWithProviders } from '@/test/render'
import { RawGraph, useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'
import { useBackendState } from '@/stores/state'
import PropertiesView from './PropertiesView'

/**
 * Whether the properties panel offers editing follows the graph on screen: a paper map is
 * read-only, an entity graph is editable, whatever the query label says.
 */
const show = (isPaperMap: boolean) => {
  const raw = new RawGraph()
  raw.isPaperMap = isPaperMap
  raw.nodes = [
    {
      id: 'N1',
      labels: ['N1'],
      properties: { entity_type: 'Field', title: 'A title' },
      size: 10,
      x: 0,
      y: 0,
      color: '#fff',
      degree: 0
    }
  ] as any
  raw.nodeIdMap = { N1: 0 }
  const sigma = new UndirectedGraph()
  sigma.addNode('N1', { label: 'N1', x: 0, y: 0, size: 10, color: '#fff' })
  const state = useGraphStore.getState()
  state.setSigmaGraph(sigma)
  state.setRawGraph(raw)
  state.setSelectedNode('N1')
}

const pencils = (container: HTMLElement) => container.querySelectorAll('svg.lucide-pencil').length

beforeEach(() => {
  // editing is hidden while the pipeline writes; these tests are about the graph
  useBackendState.setState({ pipelineBusy: false })
  useGraphStore.getState().reset()
  // no fetch: the graph below is the one on screen
  useGraphStore.getState().setGraphDataFetchAttempted(true)
})

// A selected link between two papers of a map (or of an entity graph).
const showLink = (isPaperMap: boolean, properties: Record<string, unknown>) => {
  const raw = new RawGraph()
  raw.isPaperMap = isPaperMap
  raw.nodes = ['A', 'B'].map((id) => ({
    id,
    labels: [id === 'A' ? 'Okafor 2010' : 'Varga 2014'],
    properties: { entity_type: 'Field' },
    size: 10,
    x: 0,
    y: 0,
    color: '#fff',
    degree: 1
  })) as any
  raw.nodeIdMap = { A: 0, B: 1 }
  const sigma = new UndirectedGraph()
  sigma.addNode('A', { label: 'A', x: 0, y: 0, size: 10, color: '#fff' })
  sigma.addNode('B', { label: 'B', x: 0, y: 0, size: 10, color: '#fff' })
  const dynamicId = sigma.addEdge('A', 'B', {})
  raw.edges = [
    { id: 'A-B', dynamicId, type: 'DIRECTED', source: 'A', target: 'B', properties }
  ] as any
  raw.edgeIdMap = { 'A-B': 0 }
  raw.edgeDynamicIdMap = { [dynamicId]: 0 }
  const state = useGraphStore.getState()
  state.setSigmaGraph(sigma)
  state.setRawGraph(raw)
  state.setSelectedEdge(dynamicId)
  useSettingsStore.getState().setQueryLabel(isPaperMap ? 'paper+map:10.1/a' : 'GRACE')
}

describe('PropertiesView on a selected paper-map link', () => {
  test('a citation says its kind and its direction in words', () => {
    showLink(true, { keywords: 'cites', direction: 'source cites target', weight: 1 })
    const { getByText, queryByText } = renderWithProviders(<PropertiesView />)
    expect(getByText('Citation')).toBeTruthy()
    expect(getByText('Okafor 2010 cites Varga 2014')).toBeTruthy()
    expect(queryByText('Common references')).toBeNull()
  })

  test('citations in both directions are named as such', () => {
    showLink(true, { keywords: 'cite each other', direction: 'both' })
    const { getByText } = renderWithProviders(<PropertiesView />)
    expect(getByText('Citation both ways')).toBeTruthy()
    expect(getByText('Okafor 2010 and Varga 2014 cite each other')).toBeTruthy()
  })

  test('shared references have no direction and say how many are shared', () => {
    showLink(true, { keywords: 'coupled', shared_refs: 7, coupling_score: 0.4 })
    const { getByText, getAllByText } = renderWithProviders(<PropertiesView />)
    expect(getAllByText('Shared references').length).toBeGreaterThan(0)
    expect(getByText(/^None: the two papers cite some of the same references/)).toBeTruthy()
    expect(getByText('Common references')).toBeTruthy()
    expect(getByText('Common references').parentElement?.textContent).toContain('7')
  })

  test('a citation that is also coupling shows both kinds', () => {
    showLink(true, { keywords: 'cites, coupled', direction: 'source cites target', shared_refs: 3 })
    const { getByText } = renderWithProviders(<PropertiesView />)
    expect(getByText('Citation · Shared references')).toBeTruthy()
    expect(getByText('Okafor 2010 cites Varga 2014')).toBeTruthy()
  })

  test('an entity graph relationship gets no link rows', () => {
    showLink(false, { keywords: 'cites', direction: 'source cites target' })
    const { queryByText } = renderWithProviders(<PropertiesView />)
    expect(queryByText('Okafor 2010 cites Varga 2014')).toBeNull()
    expect(queryByText('Direction')).toBeNull()
  })
})

describe('PropertiesView on a paper map', () => {
  test('a paper map is read-only', () => {
    show(true)
    useSettingsStore.getState().setQueryLabel('paper+map:10.1/a')
    const { container, getByText } = renderWithProviders(<PropertiesView />)
    expect(getByText('A title')).toBeTruthy()
    expect(pencils(container)).toBe(0)
  })

  test('an entity graph stays editable under a map label', () => {
    // the map fetch failed: the label names a map, an entity graph is on screen
    show(false)
    useSettingsStore.getState().setQueryLabel('paper+map:10.1/a')
    const { container } = renderWithProviders(<PropertiesView />)
    expect(pencils(container)).toBe(1) // entity_type
  })

  test('a map stays read-only while its label changes to an entity', () => {
    show(true)
    useSettingsStore.getState().setQueryLabel('GRACE')
    const { container } = renderWithProviders(<PropertiesView />)
    expect(pencils(container)).toBe(0)
  })
})

// A node whose properties are `properties`, selected, on an entity graph.
const showNode = (properties: Record<string, unknown>) => {
  show(false)
  const raw = useGraphStore.getState().rawGraph!
  raw.nodes[0].properties = { entity_type: 'Field', ...properties }
}

describe('PropertiesView source and DOI rows', () => {
  const entries: Record<string, Record<string, unknown>> = {
    'AAAA0001__mascon.md': {
      short_authors: 'Okafor et al.',
      title: 'Mascon leakage',
      year: '2019',
      doi: '10.1/mascon',
      label: 'Okafor et al. 2019 · Mascon leakage · 10.1/mascon'
    },
    'BBBB0002__no_doi.md': {
      short_authors: 'Varga',
      title: 'No DOI here',
      year: '2014',
      doi: null,
      label: 'Varga 2014 · No DOI here'
    }
  }
  const paths = [
    'AAAA0001__mascon.md',
    'BBBB0002__no_doi.md',
    'notes.md',
    '...truncated...(KEEP 2/5)'
  ]
  let requested: string[][]
  let fileRequests: string[]

  beforeEach(() => {
    requested = []
    fileRequests = []
    __setAxiosAdapterForTests(async (config: any) => {
      if (String(config.url).startsWith('/graph/papers/file')) {
        fileRequests.push(config.url)
        throw { response: { status: 404, statusText: 'Not Found', data: { detail: 'no_pdf' } }, config }
      }
      const asked: string[] = JSON.parse(config.data).file_paths
      requested.push(asked)
      const labels = asked.map((file_path) => ({
        file_path,
        authors: null,
        title: null,
        year: null,
        doi: null,
        label: null,
        short_authors: null,
        ...entries[file_path]
      }))
      return { data: { labels }, status: 200, statusText: 'OK', headers: {}, config }
    })
  })

  afterEach(() => {
    __setAxiosAdapterForTests(undefined)
  })

  const oneLine =
    'Okafor et al. 2019 · Mascon leakage · 10.1/mascon; Varga 2014 · No DOI here; notes.md; ... and 3 more sources not kept'

  test('the source row is one line of labels, with the filename only where there is none', async () => {
    showNode({ file_path: paths.join('<SEP>') })
    renderWithProviders(<PropertiesView />)
    expect(await screen.findByText(oneLine)).toBeTruthy()
    expect(requested.flat()).toContain('AAAA0001__mascon.md')
    expect(screen.queryByText(/AAAA0001__mascon\.md/)).toBeNull()
  })

  test('its tooltip lists one label per line, without the filename of a labelled source', async () => {
    showNode({ file_path: paths.join('<SEP>') })
    const user = userEvent.setup()
    renderWithProviders(<PropertiesView />)
    await user.hover(await screen.findByText(oneLine))
    await waitFor(() => expect(screen.queryAllByRole('tooltip')).toHaveLength(1))
    await act(async () => {})
    expect(screen.getByRole('tooltip').textContent).toBe(
      [
        'Okafor et al. 2019 · Mascon leakage · 10.1/mascon',
        'Varga 2014 · No DOI here',
        'notes.md',
        '... and 3 more sources not kept'
      ].join('\n')
    )
  })

  test('a click opens the list: each source with its DOI as a link, the filename as its title', async () => {
    showNode({ file_path: paths.join('<SEP>') })
    renderWithProviders(<PropertiesView />)
    fireEvent.click(await screen.findByText(oneLine))

    const link = await screen.findByRole('link', { name: '10.1/mascon' })
    expect(link.getAttribute('href')).toBe('https://doi.org/10.1/mascon')
    expect(link.closest('li')?.getAttribute('title')).toBe('AAAA0001__mascon.md')
    expect(link.closest('li')?.textContent).toBe('Okafor et al. 2019 · Mascon leakage · 10.1/mascon')
    // no DOI: the library's PDF by the file's key, with no address
    const pdf = screen.getByRole('link', { name: 'PDF' })
    expect(pdf.getAttribute('href')).toBeNull()
    expect(pdf.closest('li')?.textContent).toBe('Varga 2014 · No DOI here · PDF')
    expect(screen.getByText('notes.md').closest('li')?.getAttribute('title')).toBe('notes.md')
    expect(screen.getAllByText('... and 3 more sources not kept').length).toBeGreaterThan(0)

    fireEvent.click(screen.getByText(oneLine))
    expect(screen.queryByRole('link', { name: '10.1/mascon' })).toBeNull()
  })

  test('a labelled source with a key but no DOI opens the library PDF by that key', async () => {
    const tab = { document: { body: {} }, location: {}, close: () => {} }
    const opened = mock(() => tab)
    const realOpen = window.open
    window.open = opened as any
    try {
      showNode({ file_path: paths.join('<SEP>') })
      renderWithProviders(<PropertiesView />)
      fireEvent.click(await screen.findByText(oneLine))
      fireEvent.click(await screen.findByRole('link', { name: 'PDF' }))
      expect(opened).toHaveBeenCalledWith('', '_blank')
      await waitFor(() => expect(fileRequests).toEqual(['/graph/papers/file?key=BBBB0002']))
    } finally {
      window.open = realOpen
    }
  })

  test('the opened list closes when another node is selected', async () => {
    showNode({ file_path: 'AAAA0001__mascon.md' })
    const raw = useGraphStore.getState().rawGraph!
    raw.nodes.push({
      ...(raw.nodes[0] as any),
      id: 'N2',
      labels: ['N2'],
      properties: { entity_type: 'Field', file_path: 'BBBB0002__no_doi.md' }
    })
    raw.nodeIdMap = { N1: 0, N2: 1 }
    useGraphStore.getState().sigmaGraph!.addNode('N2', { label: 'N2', x: 0, y: 0, size: 10, color: '#fff' })
    renderWithProviders(<PropertiesView />)
    fireEvent.click(await screen.findByText('Okafor et al. 2019 · Mascon leakage · 10.1/mascon'))
    expect(await screen.findByRole('link', { name: '10.1/mascon' })).toBeTruthy()

    act(() => useGraphStore.getState().setSelectedNode('N2'))
    expect(await screen.findByText('Varga 2014 · No DOI here')).toBeTruthy()
    expect(screen.queryByRole('link', { name: 'PDF' })).toBeNull()
    fireEvent.click(screen.getByText('Varga 2014 · No DOI here'))
    expect(screen.getByRole('link', { name: 'PDF' })).toBeTruthy()
  })

  test('an entry that says no count still reads as sources not kept', async () => {
    showNode({ file_path: 'notes.md<SEP>...truncated...(KEEP Old)' })
    renderWithProviders(<PropertiesView />)
    expect(await screen.findByText('notes.md; ... and more sources not kept')).toBeTruthy()
  })

  test('a doi property is a link that opens the paper', async () => {
    const opened = mock(() => null)
    const realOpen = window.open
    window.open = opened as any
    try {
      showNode({ doi: '10.1/mascon' })
      renderWithProviders(<PropertiesView />)
      const link = screen.getByRole('link', { name: '10.1/mascon' })
      expect(link.getAttribute('href')).toBe('https://doi.org/10.1/mascon')
      fireEvent.click(link)
      expect(opened).toHaveBeenCalledWith('', '_blank')
    } finally {
      window.open = realOpen
    }
  })
})
