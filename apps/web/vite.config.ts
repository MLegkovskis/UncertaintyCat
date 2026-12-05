import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [
    react(),
    {
      name: "static-public-home",
      configureServer(server) {
        server.middlewares.use((request, _response, next) => {
          const url = new URL(request.url ?? "/", "http://vite.local");
          if (url.pathname === "/") request.url = `/home.html${url.search}`;
          next();
        });
      },
      transformIndexHtml: {
        order: "pre",
        handler(html) {
          if (!html.includes("<!-- public-home -->")) return html;
          const landing = readFileSync(new URL("./src/landing.html", import.meta.url), "utf8");
          return html.replace("<!-- public-home -->", () => landing);
        },
      },
    },
  ],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8787",
      "/health": "http://127.0.0.1:8787",
    },
  },
  build: {
    rollupOptions: {
      input: {
        app: fileURLToPath(new URL("./index.html", import.meta.url)),
        home: fileURLToPath(new URL("./home.html", import.meta.url)),
      },
      output: {
        manualChunks(id) {
          if (
            id.includes("/node_modules/react/") ||
            id.includes("/node_modules/react-dom/") ||
            id.includes("/node_modules/react-router-dom/")
          ) {
            return "react";
          }
          if (id.includes("/node_modules/@tanstack/react-query/")) {
            return "query";
          }
        },
      },
    },
  },
});
