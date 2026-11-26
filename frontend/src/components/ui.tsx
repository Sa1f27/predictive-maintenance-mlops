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
    <section className={`rounded-lg border border-line bg-panel ${className}`}>
      {(title || aside) && (
        <header className="flex items-center justify-between gap-3 border-b border-line px-4 py-3">
          <h2 className="text-[13px] font-medium tracking-wide text-text">{title}</h2>
          {aside && <div className="text-xs text-muted">{aside}</div>}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Kpi({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: string }) {
  return (
    <div className="rounded-lg border border-line bg-panel px-4 py-3">
      <div className="label">{label}</div>
      <div className="num mt-1 text-2xl font-medium" style={tone ? { color: tone } : undefined}>
        {value}
      </div>
      {hint && <div className="mt-1 text-xs text-muted">{hint}</div>}
    </div>
  );
}

export function ActionBadge({ window }: { window: number | null | undefined }) {
  if (window === null || window === undefined) return <span className="text-faint">·</span>;
  const colour = ACTION_COLOUR[window];
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded px-2 py-0.5 text-xs font-medium whitespace-nowrap"
      style={{ color: colour, background: `color-mix(in srgb, ${colour} 14%, transparent)` }}
    >
      <span className="size-1.5 rounded-full" style={{ background: colour }} />
      {ACTION_SHORT[window]}
    </span>
  );
}

export function RiskBar({ risk, width = 120 }: { risk: number | null | undefined; width?: number }) {
  if (risk === null || risk === undefined) return <span className="text-faint">·</span>;
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 overflow-hidden rounded-full bg-line" style={{ width }}>
        <div className="h-full rounded-full" style={{ width: `${Math.max(2, risk * 100)}%`, background: riskColour(risk) }} />
      </div>
      <span className="num w-10 text-right text-[13px]">{pct(risk)}</span>
    </div>
  );
}

// The five warning windows as cells; filled cells are the 90% conformal set, the outlined one is the alert.
export function WindowCells({ set, alert }: { set: number[] | null | undefined; alert?: number | null }) {
  if (!set) return <span className="text-faint">·</span>;
  return (
    <div className="flex gap-0.5" title="90% conformal set of failure windows">
      {WINDOW_SHORT.map((label, k) => {
        const inSet = set.includes(k);
        return (
          <span
            key={label}
            className="num flex h-5 w-9 items-center justify-center rounded-sm text-[10px]"
            style={{
              background: inSet ? `color-mix(in srgb, ${ACTION_COLOUR[k]} 22%, transparent)` : "var(--color-raised)",
              color: inSet ? "var(--color-text)" : "var(--color-faint)",
              outline: alert === k ? `1px solid ${ACTION_COLOUR[k]}` : undefined,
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
  return <div className="rounded-lg border border-dashed border-line px-4 py-10 text-center text-sm text-muted">{children}</div>;
}

export function ErrorNote({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="rounded-lg border border-act/40 bg-act/10 px-4 py-3 text-sm text-text">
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
      ? "bg-accent text-ink hover:brightness-110 disabled:bg-line disabled:text-faint"
      : "border border-line-strong text-text hover:bg-raised disabled:text-faint";
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium transition disabled:cursor-not-allowed ${style}`}
    >
      {children}
    </button>
  );
}
