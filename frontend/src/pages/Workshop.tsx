import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../api";
import { PageHeader } from "../components/Shell";
import { ActionBadge, Empty, ErrorNote, Kpi, Panel, RiskBar } from "../components/ui";
import { num, pct } from "../lib/format";

export function Workshop() {
  const [slots, setSlots] = useState(10);
  const plan = useQuery({ queryKey: ["plan", slots], queryFn: () => api.plan(slots), refetchInterval: 5000, placeholderData: keepPreviousData });
  const p = plan.data;
  const total = p ? p.expected_saving_planned + p.expected_saving_left_uncovered : 0;

  return (
    <>
      <PageHeader
        title="Workshop plan"
        lead="With a limited number of workshop slots, which trucks should come in? Each truck is ranked by the expected cost it saves when acted on now instead of left alone, from the model's probabilities and SCANIA's cost matrix."
      />
      {plan.isError && <ErrorNote error={plan.error} />}

      <Panel title="Capacity">
        <div className="flex flex-wrap items-center gap-6">
          <label className="flex flex-1 items-center gap-4">
            <span className="label w-28">Free slots</span>
            <input
              type="range"
              min={0}
              max={Math.max(40, p?.trucks_worth_acting_on ?? 40)}
              value={slots}
              onChange={(e) => setSlots(Number(e.target.value))}
              className="flex-1 accent-[var(--color-night)]"
            />
            <span className="num w-10 text-right text-xl">{slots}</span>
          </label>
        </div>
        {p && total > 0 && (
          <div className="mt-5">
            <div className="flex h-3 overflow-hidden rounded-full bg-raised">
              <div className="h-full rounded-full bg-accent" style={{ width: `${(p.expected_saving_planned / total) * 100}%` }} />
            </div>
            <div className="mt-2 flex justify-between text-xs text-muted">
              <span>
                Covered by the plan: <span className="num text-text">{pct(p.expected_saving_planned / total)}</span> of the expected saving
              </span>
              <span>{p.trucks_worth_acting_on} trucks are worth acting on</span>
            </div>
          </div>
        )}
      </Panel>

      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Kpi label="Expected saving, planned" value={p ? num(p.expected_saving_planned, 0) : "·"} tone="var(--color-accent)" hint="SCANIA cost units" />
        <Kpi label="Left uncovered" value={p ? num(p.expected_saving_left_uncovered, 0) : "·"} hint="Expected saving of trucks without a slot" />
        <Kpi label="Slots that pay off" value={p ? num(Math.min(slots, p.trucks_worth_acting_on), 0) : "·"} hint="Extra slots would save nothing more" />
      </div>

      <Panel title="Trucks to bring in, in order" className="mt-4">
        {!p ? (
          <div className="h-40 animate-pulse rounded bg-raised" />
        ) : p.plan.length === 0 ? (
          <Empty>{slots === 0 ? "No slots." : "No truck currently saves anything by coming in early."}</Empty>
        ) : (
          <div className="-mx-5 -mb-5 overflow-x-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead>
                <tr className="border-y border-line bg-raised/60 text-left">
                  {["Slot", "Truck", "Expected saving", "Risk within 48 steps", "Recommended action"].map((h) => (
                    <th key={h} className="px-5 py-2.5 text-xs font-medium text-muted">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {p.plan.map((t, i) => (
                  <tr key={t.vehicle_id} className="border-b border-line/60 hover:bg-raised">
                    <td className="num px-4 py-2.5 text-muted">{i + 1}</td>
                    <td className="num px-4 py-2.5">
                      <Link to={`/trucks/${t.vehicle_id}`} className="hover:underline">
                        {t.vehicle_id}
                      </Link>
                    </td>
                    <td className="num px-4 py-2.5">{num(t.expected_saving, 1)}</td>
                    <td className="px-4 py-2.5">
                      <RiskBar risk={t.risk_within_48_steps} />
                    </td>
                    <td className="px-4 py-2.5">
                      <ActionBadge window={t.alert_window} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      <p className="mt-3 text-xs text-muted">{p?.unit}</p>
    </>
  );
}
