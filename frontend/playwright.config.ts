import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  use: { baseURL: process.env.PROTEINLAB_FRONTEND_URL || "http://127.0.0.1:5174" },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1280, height: 720 } } },
    { name: "narrow", use: { ...devices["Pixel 7"], defaultBrowserType: "chromium" } },
  ],
});
