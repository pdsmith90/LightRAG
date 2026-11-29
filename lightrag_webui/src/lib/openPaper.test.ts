/// <reference types="bun" />
import { afterEach, beforeEach, describe, expect, mock, test } from 'bun:test'
import { toast } from 'sonner'

import { __setAxiosAdapterForTests } from '@/api/lightrag'
import { doiFromUrl, doiUrl, isPlainClick, openPaper } from './openPaper'

const t = ((key: string) => key) as any

describe('doiUrl', () => {
  test('escapes each segment of the DOI and keeps the slashes', () => {
    expect(doiUrl('10.1002/abc')).toBe('https://doi.org/10.1002/abc')
    expect(doiUrl(' 10.1002/(SICI)1097 #x?y ')).toBe('https://doi.org/10.1002/(SICI)1097%20%23x%3Fy')
    expect(doiUrl('10.1016/S0é/1')).toBe('https://doi.org/10.1016/S0%C3%A9/1')
  })
})

describe('doiFromUrl', () => {
  test('reads the DOI of a doi.org link, decoded', () => {
    expect(doiFromUrl('https://doi.org/10.1/abc')).toBe('10.1/abc')
    expect(doiFromUrl('http://dx.doi.org/10.1/a%20b')).toBe('10.1/a b')
    expect(doiFromUrl('https://doi.org/10.1/%E0%A4%A')).toBe('10.1/%E0%A4%A')
  })

  test('is undefined for any other address', () => {
    expect(doiFromUrl(undefined)).toBeUndefined()
    expect(doiFromUrl('#fn1')).toBeUndefined()
    expect(doiFromUrl('https://example.org/https://doi.org/10.1/a')).toBeUndefined()
    expect(doiFromUrl('https://doi.org/about')).toBeUndefined()
  })
})

describe('isPlainClick', () => {
  const click = { button: 0, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false }
  test('only a left click without a modifier is plain', () => {
    expect(isPlainClick(click)).toBe(true)
    expect(isPlainClick({ ...click, ctrlKey: true })).toBe(false)
    expect(isPlainClick({ ...click, metaKey: true })).toBe(false)
    expect(isPlainClick({ ...click, shiftKey: true })).toBe(false)
    expect(isPlainClick({ ...click, button: 1 })).toBe(false)
  })
})

describe('openPaper', () => {
  const realOpen = window.open
  const realCreate = URL.createObjectURL
  const realRevoke = URL.revokeObjectURL
  let requests: string[]
  let tab: { document: any; location: { href: string }; opener: unknown; close: ReturnType<typeof mock> }
  let link: { rel: string; href: string; click: ReturnType<typeof mock> }
  let toasts: string[]

  const answer = (status: number) =>
    __setAxiosAdapterForTests(async (config: any) => {
      requests.push(config.url)
      if (status !== 200) {
        throw {
          response: { status, statusText: 'x', data: { detail: 'no_pdf' } },
          config: { url: config.url }
        }
      }
      return { data: new Blob(['%PDF']), status, statusText: 'OK', headers: {}, config }
    })

  beforeEach(() => {
    requests = []
    toasts = []
    link = { rel: '', href: '', click: mock(() => {}) }
    tab = {
      document: {
        title: '',
        body: { textContent: '', appendChild: mock(() => {}) },
        createElement: mock(() => link)
      },
      location: { href: '' },
      opener: 'page',
      close: mock(() => {})
    }
    window.open = mock(() => tab) as any
    URL.createObjectURL = mock(() => 'blob:pdf-1') as any
    URL.revokeObjectURL = mock(() => {}) as any
    toast.error = mock((message: any) => {
      toasts.push(String(message))
      return 1
    }) as any
  })

  afterEach(() => {
    window.open = realOpen
    URL.createObjectURL = realCreate
    URL.revokeObjectURL = realRevoke
    __setAxiosAdapterForTests(undefined)
  })

  test('opens the tab before asking, then shows the PDF in it', async () => {
    answer(200)
    await openPaper({ paper: 'doi:10.1/a', doi: '10.1/a', keys: ['AAAA0001', 'BBBB0002'] }, t)
    expect((window.open as any).mock.calls[0]).toEqual(['', '_blank'])
    expect(tab.document.body.textContent).toBe('citationGraph.paperLink.opening')
    expect(requests).toEqual(['/graph/papers/file?paper=doi%3A10.1%2Fa&key=AAAA0001&key=BBBB0002'])
    expect(tab.location.href).toBe('blob:pdf-1')
    expect(URL.revokeObjectURL).not.toHaveBeenCalled() // the viewer's own download still needs it
    expect(tab.opener).toBe('page')
  })

  test('a DOI alone is the paper asked for', async () => {
    answer(200)
    await openPaper({ doi: '10.1/a' }, t)
    expect(requests).toEqual(['/graph/papers/file?paper=10.1%2Fa'])
  })

  test.each([404, 501, 500])('a %d answer sends the tab to the DOI page, cut off from this page', async (status) => {
    answer(status)
    await openPaper({ doi: '10.1/a b' }, t)
    // a link clicked in the tab's own document, so doi.org gets no Referer from this page
    expect(tab.location.href).toBe('')
    expect(tab.opener).toBeNull()
    expect(link.href).toBe('https://doi.org/10.1/a%20b')
    expect(link.rel).toBe('noreferrer noopener')
    expect(link.click).toHaveBeenCalledTimes(1)
    expect(tab.close).not.toHaveBeenCalled()
  })

  test('a network failure also falls back to the DOI page', async () => {
    __setAxiosAdapterForTests(async () => {
      throw new Error('Network Error')
    })
    await openPaper({ doi: '10.1/a' }, t)
    expect(link.href).toBe('https://doi.org/10.1/a')
    expect(link.click).toHaveBeenCalledTimes(1)
  })

  test('a second call for the same paper while one is opening opens nothing', async () => {
    let release: () => void = () => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    __setAxiosAdapterForTests(async (config: any) => {
      requests.push(config.url)
      await gate
      return { data: new Blob(['%PDF']), status: 200, statusText: 'OK', headers: {}, config }
    })
    const target = { paper: '10.1/a', doi: '10.1/a', keys: ['AAAA0001'] }
    const first = openPaper(target, t)
    await openPaper({ ...target, keys: ['AAAA0001'] }, t)
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect((window.open as any).mock.calls.length).toBe(1)
    expect(requests.length).toBe(1)
    // another paper is not held up by it
    const other = openPaper({ doi: '10.1/other' }, t)
    expect((window.open as any).mock.calls.length).toBe(2)

    release()
    await Promise.all([first, other])
    // done: the same paper can be opened again
    await openPaper(target, t)
    expect((window.open as any).mock.calls.length).toBe(3)
    expect(requests.length).toBe(3)
  })

  test('a failed open releases the paper too', async () => {
    answer(404)
    await openPaper({ doi: '10.1/again' }, t)
    await openPaper({ doi: '10.1/again' }, t)
    expect((window.open as any).mock.calls.length).toBe(2)
  })

  test('with no PDF and no DOI the tab closes and a toast says so', async () => {
    answer(404)
    await openPaper({ paper: 'AAAA0001', keys: ['AAAA0001'] }, t)
    expect(tab.close).toHaveBeenCalled()
    expect(toasts).toEqual(['citationGraph.paperLink.nothing'])
  })

  test('a blocked pop-up asks for permission and sends no request', async () => {
    window.open = mock(() => null) as any
    answer(200)
    await openPaper({ doi: '10.1/a' }, t)
    expect(requests).toEqual([])
    expect(toasts).toEqual(['citationGraph.paperLink.popupBlocked'])
  })
})
