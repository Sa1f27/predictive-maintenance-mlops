import { useQuery } from "@tanstack/react-query";
import { Activity, Boxes, Bot, Gauge, GitCompareArrows, Upload, Wrench } from "lucide-react";
import type { ReactNode } from "react";
import { NavLink, Outlet } from "react-router";
import { api } from "../api";
import { num } from "../lib/format";
import { StatusDot } from "./ui";

const NAV = [
  { to: "/", label: "Fleet", icon: Gauge, end: true },
  { to: "/workshop", label: "Workshop plan", icon: Wrench },
  { to: "/upload", label: "Score a file", icon: Upload },
  { to: "/models", label: "Models and drift", icon: GitCompareArrows },
  { to: "/copilot", label: "Copilot", icon: Bot },
];

const DRIFT_TONE: Record<string, string> = {
  stable: "var(--color-ok)",
  "feature shift": "var(--color-plan)",
  drift: "var(--color-act)",
  "insufficient data": "var(--color-faint)",
};

function LiveStatus() {
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 3000 });
  const drift = useQuery({ queryKey: ["drift"], queryFn: api.drift, refetchInterval: 10000 });
  const online = health.isSuccess;
  return (
    <div className="space-y-2.5 border-t border-line px-4 py-4 text-xs">
      <Row label="Platform">
        <StatusDot tone={online ? "var(--color-ok)" : "var(--color-urgent)"} pulse={online} />
        <span>{online ? "live" : health.isLoading ? "connecting" : "offline"}</span>
      </Row>
      <Row label="Champion">
        <span className="num">{health.data ? `v${health.data.model_version}` : "·"}</span>
      </Row>
      <Row label="Assessed">
        <span className="num">{health.data ? num(health.data.scored, 0) : "·"}</span>
      </Row>
      <Row label="Drift">
        <StatusDot tone={DRIFT_TONE[drift.data?.status ?? ""] ?? "var(--color-faint)"} />
        <span>{drift.data?.status ?? "·"}</span>
      </Row>
    </div>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-muted">{label}</span>
      <span className="flex items-center gap-2">{children}</span>
    </div>
  );
}

export function Shell() {
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-line bg-panel md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <Activity className="size-5 text-accent" strokeWidth={2.2} />
          <div>
            <div className="text-sm font-semibold tracking-wide">Fleet Health</div>
            <div className="text-[11px] text-muted">SCANIA Component X</div>
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 px-2">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-md px-3 py-2 text-sm transition ${
                  isActive ? "bg-raised text-text" : "text-muted hover:bg-raised/60 hover:text-text"
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <Icon className={`size-4 ${isActive ? "text-accent" : ""}`} />
                  {label}
                </>
              )}
            </NavLink>
          ))}
        </nav>
        <div className="px-4 pb-3">
          <a
            href="http://localhost:3001"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2 rounded-md px-3 py-2 text-xs text-muted hover:text-text"
          >
            <Boxes className="size-3.5" /> Grafana and Prometheus
          </a>
        </div>
        <LiveStatus />
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <nav className="flex gap-1 overflow-x-auto border-b border-line bg-panel px-3 py-2 md:hidden">
          {NAV.map(({ to, label, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `shrink-0 rounded-md px-3 py-1.5 text-sm ${isActive ? "bg-raised text-text" : "text-muted"}`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 md:px-8 md:py-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

export function PageHeader({ title, lead, aside }: { title: string; lead?: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight md:text-2xl">{title}</h1>
        {lead && <p className="mt-1 max-w-3xl text-sm text-muted">{lead}</p>}
      </div>
      {aside}
    </div>
  );
}
