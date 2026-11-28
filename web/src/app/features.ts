/**
 * Build-time feature flags.
 *
 * US results and the live bot rely on Alpaca data, which may not be shown to
 * third parties without Alpaca's written approval. No public build turns them
 * on; set VITE_ENABLE_US_DATA=true locally (web/.env.local) to see them.
 */
export const features = {
  usData: import.meta.env.VITE_ENABLE_US_DATA === 'true',
} as const
