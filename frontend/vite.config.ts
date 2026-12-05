import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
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
