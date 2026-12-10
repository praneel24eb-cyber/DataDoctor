import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// `npm run build` writes the production app into the Python package (DD14):
// `datadoctor serve` then serves it, so running the product never needs Node.
export default defineConfig(({ command, mode }) => ({
  plugins: [react(), tailwindcss()],
  // The MSW service worker lives in public/ and is only served by `npm run dev:mock`.
  publicDir: command === 'serve' && mode === 'mock' ? 'public' : false,
  build: {
    outDir: '../datadoctor/api/static',
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes('node_modules/echarts') || id.includes('node_modules/zrender')) return 'echarts'
          if (id.includes('node_modules')) return 'vendor'
          return undefined
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: mode === 'mock' ? undefined : { '/api': 'http://127.0.0.1:8000' },
  },
}))
