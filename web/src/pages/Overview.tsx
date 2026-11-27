import { ComingSoon, PageHeader } from '../components/PageHeader'

export default function Overview() {
  return (
    <>
      <PageHeader title="Stock Prediction System">
        A multi-agent trading system: five technical signal agents and a decision agent that turns their votes
        into trades. Published in IEEE Access, extended to US large caps and forward-tested with a
        paper-trading bot.
      </PageHeader>
      <ComingSoon />
    </>
  )
}
