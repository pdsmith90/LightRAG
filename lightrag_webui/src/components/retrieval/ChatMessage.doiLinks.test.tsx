/// <reference types="bun" />
import { describe, expect, mock, test } from 'bun:test'
import { fireEvent, screen } from '@testing-library/react'

import { renderWithProviders } from '@/test/render'
import type { MessageWithError } from '@/types/retrieval'
import { ChatMessage } from './ChatMessage'

/**
 * The DOI links in an answer (the `### Sources` block writes them as doi.org links) open the
 * paper through the library: its own PDF, or the DOI page when it has none.
 */
const answer = (content: string): MessageWithError =>
  ({ id: 'a1', role: 'assistant', content, mermaidRendered: false }) as MessageWithError

describe('DOI links in an answer', () => {
  const content = 'See [Okafor 2019](https://doi.org/10.1/mascon) and [the site](https://example.org/x).'

  const withOpenStub = async (body: (opened: ReturnType<typeof mock>) => void) => {
    const opened = mock(() => null)
    const realOpen = window.open
    window.open = opened as any
    try {
      renderWithProviders(<ChatMessage message={answer(content)} />)
      await screen.findByRole('link', { name: 'Okafor 2019' })
      body(opened)
    } finally {
      window.open = realOpen
    }
  }

  test('a plain click opens the paper through the library', async () => {
    await withOpenStub((opened) => {
      fireEvent.click(screen.getByRole('link', { name: 'Okafor 2019' }))
      expect(opened).toHaveBeenCalledWith('', '_blank')
    })
  })

  test('a modifier click is left to the browser', async () => {
    await withOpenStub((opened) => {
      fireEvent.click(screen.getByRole('link', { name: 'Okafor 2019' }), { ctrlKey: true })
      fireEvent.click(screen.getByRole('link', { name: 'Okafor 2019' }), { button: 1 })
      expect(opened).not.toHaveBeenCalled()
    })
  })

  test('the link keeps its address, and other links are untouched', async () => {
    await withOpenStub((opened) => {
      expect(screen.getByRole('link', { name: 'Okafor 2019' }).getAttribute('href')).toBe('https://doi.org/10.1/mascon')
      const other = screen.getByRole('link', { name: 'the site' })
      expect(other.getAttribute('href')).toBe('https://example.org/x')
      fireEvent.click(other)
      expect(opened).not.toHaveBeenCalled()
    })
  })
})
