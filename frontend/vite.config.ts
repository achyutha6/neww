import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Built files go to the Python package, which serves them at /app/ (no Node.js on the client PC).
// `npm run dev` proxies the API on 127.0.0.1:8000.
const api = "http://127.0.0.1:8000";
const proxied = ["/live", "/task", "/behaviour", "/setup", "/settings", "/samples", "/guides", "/analyze", "/jobs", "/health", "/version"];

export default defineConfig({
  base: "/app/",
  plugins: [react()],
  build: { outDir: "../src/hbu/app/web", emptyOutDir: true, sourcemap: false, chunkSizeWarningLimit: 800 },
  server: { port: 5173, proxy: Object.fromEntries(proxied.map((p) => [p, api])) },
});
