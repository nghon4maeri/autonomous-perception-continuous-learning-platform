import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // `npm run dev` shows the page on another port than scripts/serve_dashboard.py, which has the data
  server: { host: '127.0.0.1', port: 5173, proxy: { '/api': { target: 'http://127.0.0.1:8090', changeOrigin: true } } },
  build: { assetsInlineLimit: 0 }, // the page may only load files, no data: addresses
  test: { environment: 'jsdom', setupFiles: './src/setup.ts' },
})
