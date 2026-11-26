"""A self-contained HTML drift report: no scripts, no external assets, readable in any browser or as a screenshot."""

from datetime import UTC, datetime
from html import escape

from predmaint.monitoring.drift import MODERATE, PREDICTION, SIGNIFICANT, DriftMonitor, level

_COLOURS = {"stable": "#3f8f5f", "moderate": "#c08a1e", "significant": "#c0392b"}

_CSS = """
:root { color-scheme: light dark; --bg: #fafaf8; --fg: #1d1d1b; --muted: #6b6b66; --line: #deded8;
        --ref: #8c8c86; --live: #2f6db5; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #151514; --fg: #ecece8; --muted: #9a9a94; --line: #2e2e2b; --ref: #77776f; --live: #6ea2e0; }
}
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.5 system-ui, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 32px 0 12px; }
.muted { color: var(--muted); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 24px 0; }
.kpi { border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.kpi b { display: block; font-size: 22px; font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: middle; }
th { font-weight: 600; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px; color: #fff; font-size: 12px; }
.legend span { display: inline-block; width: 10px; height: 10px; margin: 0 4px 0 12px; border-radius: 2px; }
svg { display: block; }
"""


def _bars(reference: list[float], live: list[float], width: int = 260, height: int = 44) -> str:
    """Reference and live share per bin, side by side; the last bin is 'missing'."""
    n = len(reference)
    top = max(max(reference, default=0), max(live, default=0), 1e-9)
    slot = width / n
    bar = max(slot / 2 - 1, 1)
    rects = []
    for i, (r, c) in enumerate(zip(reference, live, strict=True)):
        for j, (value, colour) in enumerate(((r, "var(--ref)"), (c, "var(--live)"))):
            h = value / top * (height - 2)
            x = i * slot + j * bar
            rects.append(f'<rect x="{x:.1f}" y="{height - h:.1f}" width="{bar:.1f}" height="{h:.1f}" fill="{colour}"/>')
    return f'<svg width="{width}" height="{height}" role="img" aria-label="bin shares">{"".join(rects)}</svg>'


def render(monitor: DriftMonitor, model_version: str, top: int = 20) -> str:
    status = monitor.status()
    rows = []
    for name, value in [(PREDICTION, status.prediction_psi), *status.features[:top]]:
        _, ref, live = monitor.comparison(name)
        lvl = level(value)
        label = "Model output: risk within 48 steps" if name == PREDICTION else name
        rows.append(
            f"<tr><td>{escape(label)}</td><td>{value:.3f}</td>"
            f'<td><span class="pill" style="background:{_COLOURS[lvl]}">{lvl}</span></td>'
            f"<td>{_bars(ref, live)}</td></tr>"
        )
    significant = sum(v >= SIGNIFICANT for _, v in status.features)
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drift report</title><style>{_CSS}</style></head>
<body><main>
<h1>Drift report</h1>
<div class="muted">Model version {escape(model_version)} · {when} · live window of the last {status.samples} scored
rows against the training holdout</div>
<div class="kpis">
  <div class="kpi"><span class="muted">Status</span><b>{escape(status.status)}</b></div>
  <div class="kpi"><span class="muted">Features shifted significantly</span>
    <b>{significant} of {len(status.features)}</b></div>
  <div class="kpi"><span class="muted">Share of features shifted</span><b>{status.drift_share:.0%}</b></div>
  <div class="kpi"><span class="muted">Model output PSI</span><b>{status.prediction_psi:.3f}</b></div>
</div>
<h2>Largest shifts</h2>
<p class="muted">Population stability index per variable: below {MODERATE} stable, {MODERATE} to {SIGNIFICANT} moderate,
above {SIGNIFICANT} significant. Bars compare the share of rows in each reference decile; the last bin is missing
values.<span class="legend"><span style="background:var(--ref)"></span>reference
<span style="background:var(--live)"></span>live</span></p>
<table><thead><tr><th>Variable</th><th>PSI</th><th>Level</th><th>Distribution</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
</main></body></html>"""
