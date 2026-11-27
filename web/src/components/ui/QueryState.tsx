import type { UseQueryResult } from '@tanstack/react-query'
import type { ReactNode } from 'react'

/** Loading and error frame around a dataset; renders children once data is there. */
export function QueryState<T>({
  query,
  children,
}: {
  query: UseQueryResult<T>
  children: (data: T) => ReactNode
}) {
  if (query.isPending) {
    return (
      <p role="status" className="text-slate-500">
        Loading data…
      </p>
    )
  }
  if (query.isError) {
    return (
      <p
        role="alert"
        className="rounded-lg border border-red-300 p-4 text-red-700 dark:border-red-900 dark:text-red-300"
      >
        The data for this page could not be loaded. {query.error.message}
      </p>
    )
  }
  return <>{children(query.data)}</>
}
