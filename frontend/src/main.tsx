import "./index.css";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode, Suspense, lazy, type ComponentType } from "react";
import { createRoot } from "react-dom/client";
import { RouterProvider, createBrowserRouter } from "react-router";
import { Shell } from "./components/Shell";
import { Fleet } from "./pages/Fleet";
import { NotFound } from "./pages/NotFound";

// The fleet view loads first; the other pages (and the chart library) load when they are opened.
const page = <K extends string>(load: () => Promise<Record<K, ComponentType>>, name: K) => {
  const Component = lazy<ComponentType>(() => load().then((m) => ({ default: m[name] })));
  return (
    <Suspense fallback={<div className="h-64 animate-pulse rounded-lg bg-panel" />}>
      <Component />
    </Suspense>
  );
};

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 2000 } },
});

const router = createBrowserRouter([
  {
    element: <Shell />,
    children: [
      { path: "/", element: <Fleet /> },
      { path: "/trucks/:id", element: page(() => import("./pages/Truck"), "Truck") },
      { path: "/workshop", element: page(() => import("./pages/Workshop"), "Workshop") },
      { path: "/upload", element: page(() => import("./pages/Upload"), "UploadPage") },
      { path: "/models", element: page(() => import("./pages/Models"), "Models") },
      { path: "/copilot", element: page(() => import("./pages/Copilot"), "Copilot") },
      { path: "*", element: <NotFound /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
