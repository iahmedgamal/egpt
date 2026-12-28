import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5174,
    // Same path the production nginx uses, so the app never needs to know
    // whether it is talking to vite or to a container.
    proxy: { "/api": { target: "http://localhost:8000", changeOrigin: true } },
  },
});
