import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '@playwright/test'

import { visibleRoutes } from '../src/app/routes'

// The build under test decides whether the Alpaca-based pages exist.
const usData = process.env.VITE_ENABLE_US_DATA === 'true'

for (const route of visibleRoutes(usData)) {
  test(`${route.label} renders without accessibility violations`, async ({ page }) => {
    await page.goto(route.path)
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
    const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()
    expect(results.violations).toEqual([])
  })
}

test('unknown paths fall back to the not-found page', async ({ page }) => {
  await page.goto('/does-not-exist')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Page not found')
})
