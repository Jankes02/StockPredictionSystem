import { useQuery } from '@tanstack/react-query'
import type { z } from 'zod'

import { Meta, Paper, Registry, UsResearch } from './schemas'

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
