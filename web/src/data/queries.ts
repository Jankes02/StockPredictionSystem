import { useQuery } from '@tanstack/react-query'
import type { z } from 'zod'

import { Live, Meta, Paper, Registry, UsResearch } from './schemas'

async function fetchJson<T>(file: string, schema: z.ZodType<T>): Promise<T> {
  const res = await fetch(`/data/${file}`)
  if (!res.ok) throw new Error(`Could not load ${file} (HTTP ${res.status})`)
  return schema.parse(await res.json())
}

export const usePaper = (market: 'wig20' | 'ftse') =>
  useQuery({ queryKey: ['paper', market], queryFn: () => fetchJson(`paper_${market}.json`, Paper) })

export const useUsResearch = (enabled = true) =>
  useQuery({ queryKey: ['us_research'], queryFn: () => fetchJson('us_research.json', UsResearch), enabled })

export const useRegistry = () =>
  useQuery({ queryKey: ['registry'], queryFn: () => fetchJson('registry.json', Registry) })

export const useMeta = () => useQuery({ queryKey: ['meta'], queryFn: () => fetchJson('meta.json', Meta) })

/** The bot's snapshot; null until the first one has been published. */
export const useLive = () =>
  useQuery({
    queryKey: ['live'],
    queryFn: async () => {
      const res = await fetch('/data/live.json')
      // a missing file is a 404, or the SPA fallback page on static hosts
      if (res.status === 404 || !res.headers.get('content-type')?.includes('json')) return null
      if (!res.ok) throw new Error(`Could not load live.json (HTTP ${res.status})`)
      return Live.parse(await res.json())
    },
  })
