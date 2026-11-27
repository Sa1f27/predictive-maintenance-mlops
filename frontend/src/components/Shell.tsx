import { useQuery } from "@tanstack/react-query";
import { Activity, Bot, Gauge, GitCompareArrows, LineChart, Upload, Wrench } from "lucide-react";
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
    <div className="m-3 space-y-2.5 rounded-xl bg-raised px-3.5 py-3.5 text-xs">
      <Row label="Platform">
        <StatusDot tone={online ? "var(--color-ok)" : "var(--color-urgent)"} pulse={online} />
        <span className="font-medium">{online ? "Live" : health.isLoading ? "Connecting" : "Offline"}</span>
      </Row>
      <Row label="Champion">
        <span className="num font-medium">{health.data ? `v${health.data.model_version}` : "·"}</span>
      </Row>
      <Row label="Assessed">
        <span className="num font-medium">{health.data ? num(health.data.scored, 0) : "·"}</span>
      </Row>
      <Row label="Drift">
        <StatusDot tone={DRIFT_TONE[drift.data?.status ?? ""] ?? "var(--color-faint)"} />
        <span className="font-medium">{drift.data?.status ?? "·"}</span>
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
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 p-3 md:block">
        <div className="flex h-full flex-col rounded-2xl border border-line bg-panel">
          <div className="flex items-center gap-3 px-4 py-5">
            <span className="grid size-9 place-items-center rounded-xl bg-night">
              <Activity className="size-[18px] text-accent" strokeWidth={2.4} />
            </span>
            <div>
              <div className="font-display text-[17px] leading-tight font-semibold">Fleet Health</div>
              <div className="text-xs text-muted">SCANIA Component X</div>
            </div>
          </div>
          <nav className="flex-1 space-y-1 px-3 pt-1">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition-colors ${
                    isActive ? "bg-accent font-medium text-text" : "text-muted hover:bg-raised hover:text-text"
                  }`
                }
              >
                <Icon className="size-[18px]" />
                {label}
              </NavLink>
            ))}
          </nav>
          <a
            href="http://localhost:3001"
            target="_blank"
            rel="noreferrer"
            className="mx-3 flex items-center gap-3 rounded-xl px-3 py-2 text-sm text-muted hover:bg-raised hover:text-text"
          >
            <LineChart className="size-[18px]" /> Grafana
          </a>
          <LiveStatus />
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <nav className="flex gap-1 overflow-x-auto border-b border-line bg-panel px-3 py-2 md:hidden">
          {NAV.map(({ to, label, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `shrink-0 rounded-full px-3.5 py-1.5 text-sm ${isActive ? "bg-accent font-medium text-text" : "text-muted"}`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 md:px-6 md:py-7">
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
        <h1 className="text-3xl font-semibold tracking-[-0.02em] md:text-[40px] md:leading-[1.1]">{title}</h1>
        {lead && <p className="mt-2 max-w-2xl text-[15px] leading-relaxed text-muted">{lead}</p>}
      </div>
      {aside}
    </div>
  );
}
