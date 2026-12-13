import { defineConfig } from "vitest/config";

// unit tests of the pure presentation logic (no browser needed)
export default defineConfig({ test: { environment: "node", include: ["src/**/*.test.ts"] } });
