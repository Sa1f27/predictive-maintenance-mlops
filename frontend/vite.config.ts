import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The dashboard talks to the platform API and the AAS repository through the dev server, so the browser sees one
// origin. In a deployment a reverse proxy does the same.
const api = process.env.PREDMAINT_API ?? "http://localhost:8010";
const aas = process.env.PREDMAINT_AAS ?? "http://localhost:8081";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: api, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
      "/aas": { target: aas, changeOrigin: true, rewrite: (p) => p.replace(/^\/aas/, "") },
    },
  },
  preview: { port: 4173 },
});
