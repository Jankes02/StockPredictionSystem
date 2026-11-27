import { Link } from 'react-router'

import { PageHeader } from '../components/PageHeader'

export default function NotFound() {
  return (
    <>
      <PageHeader title="Page not found">The page you are looking for does not exist.</PageHeader>
      <Link className="underline" to="/">
        Back to the overview
      </Link>
    </>
  )
}
