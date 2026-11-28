/// <reference types="bun" />
import { describe, expect, test } from 'bun:test'

import { omittedSources, sourceHead, zoteroKeyOfPath } from './sourceList'

describe('zoteroKeyOfPath', () => {
  test('is the 8-character key a corpus file starts with', () => {
    expect(zoteroKeyOfPath('AAAA0001__mascon_leakage.md')).toBe('AAAA0001')
    expect(zoteroKeyOfPath('rag_corpus/AB12CD34__x.md')).toBe('AB12CD34')
    expect(zoteroKeyOfPath('AB12CD34.md')).toBe('AB12CD34')
  })

  test('is undefined for any other path', () => {
    expect(zoteroKeyOfPath('notes.md')).toBeUndefined()
    expect(zoteroKeyOfPath('aaaa0001__x.md')).toBeUndefined()
    expect(zoteroKeyOfPath('unknown_source')).toBeUndefined()
    expect(zoteroKeyOfPath('')).toBeUndefined()
  })
})

describe('omittedSources', () => {
  test('counts the sources a limit left out', () => {
    expect(omittedSources('...truncated...(KEEP 75/100)')).toBe(25)
    expect(omittedSources('...truncated...(FIFO 3/3)')).toBe(0)
  })

  test('has no count for the older entries', () => {
    expect(omittedSources('...truncated...(KEEP Old)')).toBeNull()
    expect(omittedSources('...truncated...(FIFO)')).toBeNull()
  })

  test('is undefined for a real path', () => {
    expect(omittedSources('AAAA0001__x.md')).toBeUndefined()
    expect(omittedSources('notes (copy).md')).toBeUndefined()
  })
})

describe('sourceHead', () => {
  const entry = { file_path: 'x', authors: null, doi: null, label: null }
  test('joins short authors, year and title, leaving out what is missing', () => {
    expect(sourceHead({ ...entry, short_authors: 'Okafor et al.', year: '2019', title: 'T' })).toBe(
      'Okafor et al. 2019 · T'
    )
    expect(sourceHead({ ...entry, short_authors: null, year: '2019', title: 'T' })).toBe('2019 · T')
    expect(sourceHead({ ...entry, short_authors: 'Varga', year: null, title: null })).toBe('Varga')
  })
})
