import { defineConfig } from 'vite';

// The browser talks to /api/...; Vite forwards it to the Flask server, so there are no
// CORS problems and the frontend never hard-codes the backend address.
const proxy = {
  '/api': {
    target: 'http://127.0.0.1:5000',
    changeOrigin: true,
    rewrite: (p) => p.replace(/^\/api/, ''),
  },
};

export default defineConfig({
  server: { proxy },
  preview: { proxy },
});
