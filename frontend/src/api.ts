// Typed access to the platform API (proxied at /api) and the AAS repository (proxied at /aas).

export type Driver = { feature: string; value: number | null; contribution: number };

export type FleetRow = {
  vehicle_id: number;
  specs: Record<string, string>;
  last_seen: string;
  time_step: number | null;
  scored_at: string | null;
  model_version: string | null;
  window_probs: number[] | null;
  alert_window: number | null;
  window_set: number[] | null;
  risk_48: number | null;
};

export type Prediction = {
  time_step: number;
  scored_at: string;
  model_version: string;
  window_probs: number[];
  alert_window: number;
  window_set: number[];
  risk_48: number;
  drivers: Driver[];
};

export type Vehicle = {
  vehicle_id: number;
  specs: Record<string, string>;
  first_seen: string;
  last_seen: string;
  predictions: Prediction[];
};

export type Decision = {
  vehicle_id: number;
  decisions: { window: number; action: string; expected_cost: number }[];
  recommended: string;
  recommended_window: number;
  runner_up: string;
  margin_over_runner_up: number;
  expected_saving_against_no_action: number;
};

export type Plan = {
  slots: number;
  trucks_worth_acting_on: number;
  plan: {
    vehicle_id: number;
    expected_saving: number;
    risk_within_48_steps: number;
    recommended_action: string;
    alert_window: number;
  }[];
  expected_saving_planned: number;
  expected_saving_left_uncovered: number;
  unit: string;
};

export type Drift = {
  samples: number;
  status: "insufficient data" | "stable" | "feature shift" | "drift";
  drift_share: number;
  prediction_psi: number;
  prediction_level: string;
  thresholds: { moderate: number; significant: number; drift_share: number };
  top_features: { feature: string; psi: number; level: string }[];
};

export type Models = {
  champion: string;
  challenger: string | null;
  shadow: {
    assessments: number;
    alert_agreement: number | null;
    mean_risk_gap: number | null;
    alert_rate_change: number | null;
  } | null;
};

export type Gate = {
  evidence: {
    champion: string;
    challenger: string;
    champion_cost: number;
    challenger_cost: number;
    shadow_assessments: number;
    alert_agreement: number | null;
    alert_rate_change: number | null;
  };
  promote: boolean;
  checks: { name: string; passed: boolean | null; detail: string }[];
  reasons: string[];
};

export type Health = {
  status: string;
  model_version: string;
  sequence_gaps: number;
  duplicates_ignored: number;
  scored: number;
  queued: number;
  twin: { pushed: number; failures: number } | null;
};

export type UploadScore = Prediction & {
  vehicle_id: number;
  recommended_action: string;
  likely_windows: string[];
  expected_saving_against_no_action: number;
};

export type UploadResult = { model_version: string; trucks: number; readouts: number; scores: UploadScore[] };

export type ToolCall = { name: string; arguments: Record<string, unknown>; result: Record<string, unknown> };
export type CopilotAnswer = { answer: string; steps: number; tool_calls: ToolCall[] };
export type ChatTurn = { role: "user" | "assistant"; content: string };

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, "The platform API cannot be reached. Is `predmaint serve` running?");
  }
  // A page instead of JSON means the /api proxy did not reach the platform (it is down or not proxied).
  if (!(response.headers.get("content-type") ?? "").includes("json")) {
    throw new ApiError(response.status, "The platform API is not answering on /api. Start it with `predmaint serve`.");
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON: keep the status text */
    }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),
  fleet: () => request<FleetRow[]>("/api/fleet"),
  vehicle: (id: number) => request<Vehicle>(`/api/vehicles/${id}`),
  decision: (id: number) => request<Decision>(`/api/vehicles/${id}/decision`),
  plan: (slots: number) => request<Plan>(`/api/workshop/plan?slots=${slots}`),
  drift: () => request<Drift>("/api/monitoring/drift"),
  models: () => request<Models>("/api/models"),
  gate: () => request<Gate>("/api/models/gate"),
  promote: () => request<{ promote: boolean; champion: string; previous: string }>("/api/models/promote", { method: "POST" }),
  copilot: (question: string, history: ChatTurn[]) => request<CopilotAnswer>("/api/copilot", json({ question, history })),
  upload: (readouts: Blob, specifications: Blob) => {
    const form = new FormData();
    form.append("readouts", readouts, "readouts.csv");
    form.append("specifications", specifications, "specifications.csv");
    return request<UploadResult>("/api/score/upload", { method: "POST", body: form });
  },
  twin: (id: number) => {
    const submodel = btoa(`urn:predmaint:submodel:truck-${id}:health`).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    return request<Record<string, unknown>>(`/aas/submodels/${submodel}/$value`);
  },
};
