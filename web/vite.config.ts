import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The API's port is configurable so a second backend can run beside a first --
// useful when comparing two checkpoints, since each loads one model in-process.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.EGPT_API ?? "http://localhost:8000";
  return {
    plugins: [react(), tailwindcss()],
    server: {
      port: Number(env.EGPT_WEB_PORT ?? 5174),
      // Same path the production nginx uses, so the app never needs to know
      // whether it is talking to vite or to a container.
      proxy: { "/api": { target, changeOrigin: true } },
    },
  };
});
