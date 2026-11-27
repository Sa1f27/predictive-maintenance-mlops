import type { ReactNode } from "react";
import { ACTION_COLOUR, ACTION_SHORT, WINDOW_SHORT, pct, riskColour } from "../lib/format";

export function Panel({
  title,
  aside,
  children,
  className = "",
}: {
  title?: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-2xl border border-line bg-panel ${className}`}>
      {(title || aside) && (
        <header className="flex flex-wrap items-center justify-between gap-3 px-5 pt-4 pb-1">
          <h2 className="font-sans text-[15px] font-semibold text-text">{title}</h2>
          {aside && <div className="text-xs text-muted">{aside}</div>}
        </header>
      )}
      <div className="p-5 pt-3">{children}</div>
    </section>
  );
}

export function Kpi({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: string }) {
  return (
    <div className="rounded-2xl border border-line bg-panel px-5 py-4">
      <div className="flex items-center gap-2 text-[13px] text-muted">
        {tone && <span className="size-2 rounded-full" style={{ background: tone }} />}
        {label}
      </div>
      <div className="num mt-2 font-display text-[32px] leading-none font-semibold tracking-[-0.02em]">{value}</div>
      {hint && <div className="mt-2 text-xs text-muted">{hint}</div>}
    </div>
  );
}

export function ActionBadge({ window }: { window: number | null | undefined }) {
  if (window === null || window === undefined) return <span className="text-faint">·</span>;
  const colour = ACTION_COLOUR[window];
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium whitespace-nowrap"
      style={{ color: `color-mix(in srgb, ${colour} 70%, black)`, background: `color-mix(in srgb, ${colour} 13%, white)` }}
    >
      <span className="size-1.5 rounded-full" style={{ background: colour }} />
      {ACTION_SHORT[window]}
    </span>
  );
}

export function RiskBar({ risk, width = 120 }: { risk: number | null | undefined; width?: number }) {
  if (risk === null || risk === undefined) return <span className="text-faint">·</span>;
  return (
    <div className="flex items-center gap-2.5">
      <div className="h-1.5 overflow-hidden rounded-full bg-raised" style={{ width }}>
        <div className="h-full rounded-full" style={{ width: `${Math.max(2, risk * 100)}%`, background: riskColour(risk) }} />
      </div>
      <span className="num w-10 text-right text-[13px] font-medium">{pct(risk)}</span>
    </div>
  );
}

// The five warning windows as cells; filled cells are the 90% conformal set, the ringed one is the alert.
export function WindowCells({ set, alert }: { set: number[] | null | undefined; alert?: number | null }) {
  if (!set) return <span className="text-faint">·</span>;
  return (
    <div className="flex gap-1" title="90% conformal set of failure windows">
      {WINDOW_SHORT.map((label, k) => {
        const inSet = set.includes(k);
        return (
          <span
            key={label}
            className="num flex h-6 w-10 items-center justify-center rounded-md text-[10.5px] font-medium"
            style={{
              background: inSet ? `color-mix(in srgb, ${ACTION_COLOUR[k]} 18%, white)` : "var(--color-raised)",
              color: inSet ? `color-mix(in srgb, ${ACTION_COLOUR[k]} 65%, black)` : "var(--color-faint)",
              boxShadow: alert === k ? `inset 0 0 0 1.5px ${ACTION_COLOUR[k]}` : undefined,
            }}
          >
            {label}
          </span>
        );
      })}
    </div>
  );
}

export function StatusDot({ tone, pulse = false }: { tone: string; pulse?: boolean }) {
  return (
    <span className="relative inline-flex size-2">
      {pulse && <span className="absolute inline-flex size-full animate-ping rounded-full opacity-60" style={{ background: tone }} />}
      <span className="relative inline-flex size-2 rounded-full" style={{ background: tone }} />
    </span>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border border-dashed border-line-strong px-4 py-10 text-center text-sm text-muted">{children}</div>;
}

export function ErrorNote({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="mb-4 rounded-xl border border-act/30 bg-act/5 px-4 py-3 text-sm text-text">
      <span className="font-medium text-act">Could not load.</span> {message}
    </div>
  );
}

export function Button({
  children,
  onClick,
  disabled,
  variant = "primary",
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  variant?: "primary" | "ghost";
  type?: "button" | "submit";
}) {
  const style =
    variant === "primary"
      ? "bg-night text-white hover:bg-night/85 disabled:bg-line disabled:text-faint"
      : "border border-line-strong bg-panel text-text hover:bg-raised disabled:text-faint";
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed ${style}`}
    >
      {children}
    </button>
  );
}
