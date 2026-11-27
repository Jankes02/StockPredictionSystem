/**
 * Build-time feature flags.
 *
 * US results and the live bot rely on Alpaca data. They stay off on the
 * public production build until Alpaca has given written consent; preview
 * builds turn them on with VITE_ENABLE_US_DATA=true.
 */
export const features = {
  usData: import.meta.env.VITE_ENABLE_US_DATA === 'true',
} as const
