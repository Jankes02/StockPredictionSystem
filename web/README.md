# Web frontend

Public site for the Stock Prediction System: React 19, TypeScript (strict), Vite, React Router, TanStack Query, zod, Tailwind CSS v4 and Recharts. It is a static single-page app, hosted on Cloudflare Pages.

## Develop

```bash
npm ci
npm run dev            # http://localhost:5173
```

Set `VITE_ENABLE_US_DATA=true` to show the pages built on Alpaca data (US research, Live bot). Production builds from `main` keep them off until Alpaca has given written consent. Builds from other branches turn them on.

## Check

```bash
npm run lint           # oxlint
npm run format:check   # prettier
npm run typecheck      # tsc -b (app, tooling, tests)
npm test               # vitest + Testing Library
npm run build
npm run e2e            # playwright: every page on desktop and mobile, axe (WCAG 2 A/AA)
```

## Data

Pages read JSON from `/data/*.json`. CI generates these files with `scripts/export_web_data.py`, which is not written yet. They are never committed, so `public/data/` is git-ignored. The site shows only derived output that cannot be used to recover market data:

- normalised strategy equity curves;
- metrics;
- signals and decisions;
- rounded portfolio weights.

It never shows prices, dollar amounts or the return series of a single instrument. See the "Data" section of the root README.

`live.json` (the Live bot page) comes from the bot's machine. `scripts/publish_site_data.ps1` pushes it to the `site-data` branch. A workflow on that branch then dispatches `web.yml`, which re-checks the file with `export_web_data.py --check` and adds it to preview builds. Until the first snapshot exists, the page shows an empty state.

## Deploy

`.github/workflows/web.yml` runs the checks above. It then deploys `dist/` with `wrangler pages deploy`: `main` goes to production, and every other branch or pull request gets a preview URL. The deploy job starts once the repository has:

- variable `CF_PAGES_PROJECT`: the Cloudflare Pages project name (a Direct Upload project with production branch `main`);
- secrets `CLOUDFLARE_API_TOKEN` (permission _Account → Cloudflare Pages → Edit_) and `CLOUDFLARE_ACCOUNT_ID`.
