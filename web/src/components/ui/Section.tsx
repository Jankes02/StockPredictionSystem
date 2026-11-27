import { slug } from '../../lib/format'
import type { ReactNode } from 'react'

export function Section({
  title,
  description,
  children,
}: {
  title: string
  description?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="mt-12" aria-labelledby={slug(title)}>
      <h2 id={slug(title)} className="text-xl font-semibold">
        {title}
      </h2>
      {description && <div className="mt-2 max-w-3xl">{description}</div>}
      <div className="mt-5">{children}</div>
    </section>
  )
}
