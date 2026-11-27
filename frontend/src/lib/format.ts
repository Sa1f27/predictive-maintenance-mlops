// Labels and colours shared by every page. Window k is the alert class 0..4 from the cost-optimal decision.

export const ACTION_SHORT = ["No action", "Within 24 to 48", "Within 12 to 24", "Within 6 to 12", "Now"] as const;
export const ACTION_LONG = [
  "No action",
  "Plan a workshop visit within 24 to 48 steps",
  "Plan a workshop visit within 12 to 24 steps",
  "Book a workshop visit within 6 to 12 steps",
  "Send to the workshop now",
] as const;
export const WINDOW_SHORT = [">48", "24-48", "12-24", "6-12", "0-6"] as const;
export const WINDOW_LONG = [
  "No failure within 48 steps",
  "Failure in 24 to 48 steps",
  "Failure in 12 to 24 steps",
  "Failure in 6 to 12 steps",
  "Failure within 6 steps",
] as const;

// One colour per action, from calm to urgent; used for badges, bars and chart series.
export const ACTION_COLOUR = ["var(--color-ok)", "var(--color-watch)", "var(--color-plan)", "var(--color-act)", "var(--color-urgent)"];

export function riskColour(risk: number): string {
  if (risk >= 0.6) return "var(--color-urgent)";
  if (risk >= 0.35) return "var(--color-act)";
  if (risk >= 0.15) return "var(--color-plan)";
  if (risk >= 0.05) return "var(--color-watch)";
  return "var(--color-ok)";
}

export const pct = (x: number | null | undefined, digits = 0) =>
  x === null || x === undefined || Number.isNaN(x) ? "·" : `${(x * 100).toFixed(digits)}%`;

export const num = (x: number | null | undefined, digits = 1) =>
  x === null || x === undefined || Number.isNaN(x)
    ? "·"
    : x.toLocaleString("en-GB", { maximumFractionDigits: digits, minimumFractionDigits: 0 });

export function ago(iso: string | null | undefined): string {
  if (!iso) return "·";
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return `${Math.round(seconds)} s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  return `${Math.round(seconds / 86400)} d ago`;
}

// Plain words for model features; SCANIA anonymises sensors, so only their kind and number are known.
const PARTS: Record<string, string> = {
  rate: "lifetime growth rate",
  rate_recent: "growth over the last 5 readouts",
  accel: "recent against lifetime growth",
  life_mean: "lifetime average load bin",
  life_spread: "lifetime load spread",
  life_top_share: "lifetime share in the highest load bins",
  recent_mean: "recent average load bin",
  recent_spread: "recent load spread",
  recent_top_share: "recent share in the highest load bins",
  mean_shift: "recent load shifted above its lifetime pattern",
};

export function describeFeature(name: string): string {
  if (name === "age") return "Operating age";
  if (name === "n_readouts") return "Readouts so far";
  if (name.startsWith("Spec_")) return `Specification ${name.slice(5)}`;
  const [kind = "", ...rest] = name.split("_");
  const sensor = `${kind.startsWith("c") ? "Counter" : "Load histogram"} ${kind.slice(1)}`;
  const part = rest.join("_");
  return `${sensor}, ${PARTS[part] ?? part.replace(/_/g, " ")}`;
}
