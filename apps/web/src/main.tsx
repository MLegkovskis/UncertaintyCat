import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";

import { App } from "./App";
import { ThemeProvider } from "./components/Theme";
import "./styles.css";
import "katex/dist/katex.min.css";

window.addEventListener("vite:preloadError", (event) => {
  const failure = (event as Event & { payload?: Error }).payload;
  const route = window.location.pathname;
  const retainedPage = /^\/(?:runs|reports|shared|operator\/reports)\/[^/]+\/?$/.test(route);
  const assetFailure = /failed to fetch dynamically imported module|error loading dynamically imported module|importing a module script failed|unable to preload css/i.test(failure?.message ?? "");
  if (!navigator.onLine || !retainedPage || !assetFailure)
    return;
  // Revalidate the HTML once when a deployment retired a lazy report or run page.
  try {
    const key = "uncertaintycat:route-chunk-reload";
    const previous = Number(sessionStorage.getItem(key) ?? 0);
    if (Date.now() - previous < 30_000) return;
    sessionStorage.setItem(key, String(Date.now()));
  } catch {
    return;
  }
  event.preventDefault();
  window.location.reload();
});

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { staleTime: 15_000, retry: 1, refetchOnWindowFocus: false },
    mutations: { retry: 0 },
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </ThemeProvider>
    </QueryClientProvider>
  </StrictMode>,
);
