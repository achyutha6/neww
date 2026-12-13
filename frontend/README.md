# HBU client (React)

The user interface of HBU Assistive Monitor: React 19 + TypeScript, built with Vite. No UI
framework, no router, no state library: about 84 kB of JavaScript (gzipped).

The build goes to `../src/hbu/app/web`, which the local API serves at `http://localhost:8000/app/`.
The installer packages that folder, so the client PC needs no Node.js and no internet.

```powershell
npm install          # once, on the development PC (downloads React and Vite)
npm run dev          # http://localhost:5173/app/ with the API proxied from 127.0.0.1:8000
npm run build        # type-check, then build into src/hbu/app/web (commit the result)
npm test             # unit tests of the presentation logic (src/status.test.ts)
```

On Windows, run the commands from a path with an upper-case drive letter
(`C:\Users\...`, not `c:\Users\...`): with a lower-case drive letter Vitest loads its runner twice
and every test fails with "Cannot read properties of undefined (reading 'config')".

Layout: `src/App.tsx` (header, tabs), `src/components/*` (one file per tab), `src/status.ts`
(pure logic shared with the tests, mirrors `hbu/app/dashboard.py`), `src/api.ts` (fetch and
polling), `src/icons.tsx` (inline SVG icons), `src/markdown.tsx` (safe renderer for the guides).
