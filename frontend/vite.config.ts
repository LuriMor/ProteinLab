import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    // Discover lazy Mol* dependencies before the first draft can trigger a dev reload.
    entries: ["index.html", "src/ui/preview-molstar.ts", "src/ui/residue-molstar.ts"],
    include: ["molstar/lib/mol-model/structure/model/types.js"],
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: true,
    proxy: {
      "/api/": {
        target: process.env.PROTEINLAB_API_TARGET || "http://127.0.0.1:8000",
        rewrite: (path) => path.slice("/api".length),
      },
    },
  },
});
