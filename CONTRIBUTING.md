# Contributing

The standards every change to this project meets: data, models, the live plant, monitoring, the copilot and the
dashboard. Read this before your first change. The last section says where everything lives.

---

## What we build

- **Better, then consistent.** Look for the solution that is genuinely better, not the first one that works, then
  apply it the same way everywhere and make sure it holds for a whole fleet, not a demo.
- **Built with care.** Everything should feel like a product made by an experienced team. No template look: no stock
  gradients, glowing cards, decorative icons or emoji-heavy copy. Every element earns its place.
- **Minimal and to the point.** Code, interface text and docs say what is needed and stop.
- **Honest about what it knows.** Results are measured on data the model never chose anything on, with intervals.
  A finding that is within noise is said to be within noise. Nothing on screen or in the README is invented.

## How we work

1. **Research first.** Read the current code and everything that uses it. Confirm facts in the official docs, the
   standards (OPC UA, Sparkplug B, AAS) and on the real data before changing anything.
2. **Plan, then build.** A change of any size starts as a short written plan in phases. Finish one phase end to end,
   verified live, before the next.
3. **Plan for real use.** Account for a broker that restarts, messages delivered twice, a gateway that reconnects,
   an LLM that times out or returns nonsense, a repository that rejects an update, and a model that drifts. Fix root
   causes, never symptoms.
4. **One change per commit.** A commit is one finished, verified unit of work, with its docs in the same commit.
   Messages are short and plain, prefixed `feat`, `fix`, `perf`, `chore` or `docs` with a scope where it helps:
   `fix: gateway reconnects after a broker restart`. Never commit secrets; CI and the pre-commit hook scan for them.

## Data and models

5. **No leakage, ever.** Features at a readout use only that truck's earlier readouts, and a test checks it. The
   test set is scored for the record and never used to choose anything: models, thresholds and features are chosen
   on validation or the training holdout.
6. **Censoring is handled, not hidden.** A truck still running when observation ended is censored, not healthy.
   Survival models use it as such; a classifier leaves out the cut points whose outcome is unknown.
7. **Decisions come from the cost matrix.** Every alert is the Bayes-optimal decision under SCANIA's matrix in
   `models/costs.py`, and every explanation of a decision goes through `serving/decisions.py`, so the API, the
   copilot and the dashboard can never disagree. No fitted thresholds.
8. **Claims carry intervals.** Savings are reported with a bootstrap interval; a difference inside it is not
   claimed. Ablations retrain the champion, not a convenient stand-in.
9. **Live equals offline.** Serving rebuilds features from raw readouts with the same code as training, and the
   parity test proves the scores match on real test trucks. Any change to features or serving keeps it green.

## The live plant

10. **Standards, not lookalikes.** OPC UA at the machine, Sparkplug B (the official Eclipse Tahu schema) on MQTT,
    Asset Administration Shells through the AAS API v3. Behaviour follows the spec: births, deaths, sequence
    numbers, a new sequence on NBIRTH.
11. **At least once in, exactly once stored.** MQTT QoS 1 can deliver twice; ingest is idempotent and counts what it
    ignored. Lost or repeated data is measured on `/health` and in Prometheus, never silent.
12. **Every service survives its neighbours.** The gateway and the platform reconnect on their own; the digital twin
    retries; scoring never waits on the twin or the copilot.

## Monitoring and the model lifecycle

13. **Training never replaces production.** A new model is a challenger, scored in shadow on the same rows as the
    champion, and promoted only through the gate in `models/promotion.py`. The old champion stays as `previous`.
14. **Two drift verdicts, two actions.** A few shifted features point at sensors or data and are investigated; a
    shifted fleet or model output is a retraining candidate. Never retrain on a broken sensor.
15. **Adopt by measurement.** A faster runtime, a new model or a new library comes in when a measurement on this data
    says it helps (see the ONNX evaluation), and the measurement goes in the README.

## Copilot

16. **Tools are the only source of facts.** The language model calls read-only tools in `copilot/tools.py` and every
    number in an answer comes from a tool result, returned with the full trace. It never touches the database or
    the API directly, and nothing it can call changes the fleet, the models or the data.
17. **One model setting.** The copilot speaks any OpenAI-compatible API through `PREDMAINT_LLM_BASE_URL`,
    `PREDMAINT_LLM_MODEL` and `PREDMAINT_LLM_API_KEY`. Never hard-code a provider. Tests use a scripted model.

## Dashboard and design

18. **Colour belongs to risk.** Near-black surfaces, one amber accent, and the action colours in
    `frontend/src/lib/format.ts` for risk and urgency only. Every token lives in `frontend/src/index.css`.
19. **One design everywhere.** Panels, badges, risk bars and window cells come from `components/ui.tsx`; extend a
    shared piece rather than forking it. Model output is rendered as markdown with raw HTML disabled.
20. **Every screen is complete:** loading, empty and error states, keyboard focus, contrast, and a layout that works
    on a phone. Heavy code (charts, markdown) loads with the page that needs it.

## Code, checks and docs

21. **Match the surrounding code.** Python is typed and passes strict mypy; TypeScript is strict. Comments are one or
    two lines and explain why. No em or en dashes anywhere.
22. **Verify once, at the end of a change set:** `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`
    and `uv run pytest`; in `frontend/`, `npm run build`. Then run the plant (README, Run it) and check the
    dashboard, Grafana and `/health` in the browser. Say what was not verified.
23. **The README stays true.** A change to setup, features, endpoints or results updates `README.md` in the same
    commit, and its screenshots are retaken from one live run so trucks and numbers match.

## Structure

24. **Everything has one home.** Data in `data/`, features in `features/`, models and the registry in `models/`,
    serving and storage in `serving/`, the plant edge in `edge/`, Sparkplug in `uns/`, the twin in `twin/`,
    monitoring in `monitoring/`, the copilot in `copilot/`, the pipeline in `pipeline/`, the dashboard in
    `frontend/`, infrastructure config in `deploy/`. When nothing fits, create the folder.
25. **One file, one concern, about 800 lines.** Split by concern before a file passes that, never by line count alone.
26. **Shared once, reused everywhere.** A value that can change (a threshold, a window edge, a port, a label) comes
    from one constant or `config.py`, never typed in twice.
27. **Logic is tested where it can be.** Pure functions get unit tests in `tests/`; anything that talks to a service
    is tested against an in-memory fake of it.

## Project specifics

1. **Every sensor is a cumulative counter.** Model rates and load-shape shifts, never raw values, which mostly
   measure age.
2. **The three published splits differ.** `predmaint skew` measures it; read live drift against that baseline.
3. **The serving bundle is self-contained.** `predmaint export` writes the model, conformal thresholds, drift
   reference and version, version last, because serving hot-reloads on it.
4. **Windows needs the selector event loop** for psycopg async and aiomqtt; the CLI sets it. Port 8000 is often
   taken locally, so the API defaults to 8010.

## Where to look

| Need | File |
| --- | --- |
| Setup, results and the stack | `README.md` |
| Model card | `docs/model_card.md` |
| Settings and secrets | `.env.example`, `src/predmaint/config.py` |
| Cost matrix and decisions | `src/predmaint/models/costs.py`, `src/predmaint/serving/decisions.py` |
| Features | `src/predmaint/features/build.py` |
| Models, training and promotion | `src/predmaint/models/` |
| Live platform and API | `src/predmaint/serving/` |
| OPC UA simulator and gateway | `src/predmaint/edge/` |
| Drift and metrics | `src/predmaint/monitoring/` |
| Copilot and MCP server | `src/predmaint/copilot/` |
| Dashboard | `frontend/src/` |
| Prometheus, Grafana, Mosquitto | `deploy/` |
| Security policy | `SECURITY.md` |
