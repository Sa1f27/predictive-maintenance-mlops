"""
TimescaleDB storage. Readouts and predictions are hypertables partitioned on arrival time, each with a retention
policy so neither grows without limit. Every prediction stores the model version that made it.
"""

import json
from dataclasses import asdict
from typing import Any

import polars as pl
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS
from predmaint.serving.predictor import Score

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id  bigint PRIMARY KEY,
    specs       jsonb NOT NULL,
    first_seen  timestamptz NOT NULL DEFAULT now(),
    last_seen   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS readouts (
    vehicle_id  bigint NOT NULL,
    time_step   double precision NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now(),
    sensors     double precision[] NOT NULL
);
SELECT create_hypertable('readouts', by_range('received_at'), if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS readouts_vehicle_step ON readouts (vehicle_id, time_step);

CREATE TABLE IF NOT EXISTS predictions (
    vehicle_id    bigint NOT NULL,
    time_step     double precision NOT NULL,
    scored_at     timestamptz NOT NULL DEFAULT now(),
    model_version text NOT NULL,
    window_probs  real[] NOT NULL,
    alert_window  smallint NOT NULL,
    window_set    smallint[] NOT NULL,
    risk_48       real NOT NULL,
    drivers       jsonb NOT NULL
);
SELECT create_hypertable('predictions', by_range('scored_at'), if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS predictions_vehicle_time ON predictions (vehicle_id, scored_at DESC);
"""


class Store:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def migrate(self, readout_days: int, prediction_days: int) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(SCHEMA)
            for table, days in (("readouts", readout_days), ("predictions", prediction_days)):
                await conn.execute(
                    f"SELECT add_retention_policy('{table}', INTERVAL '{int(days)} days', if_not_exists => TRUE)"
                )

    async def upsert_vehicle(self, vehicle_id: int, specs: dict[str, str]) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO vehicles (vehicle_id, specs) VALUES (%s, %s)
                   ON CONFLICT (vehicle_id) DO UPDATE SET specs = EXCLUDED.specs, last_seen = now()""",
                (vehicle_id, Jsonb(specs)),
            )

    async def add_readout(self, vehicle_id: int, time_step: float, values: dict[str, float | None]) -> bool:
        """
        Store a readout once. MQTT delivers at least once, so the same readout can arrive again after a reconnect;
        a repeat is ignored. Returns whether it was new. Hypertables cannot carry a unique key without the partition
        column, so the check is an indexed NOT EXISTS under a per-vehicle advisory lock, which also makes
        concurrent deliveries of the same readout safe.
        """
        sensors = [values.get(c) for c in SENSOR_COLUMNS]
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(%s)", (vehicle_id,))
            cur = await conn.execute(
                """INSERT INTO readouts (vehicle_id, time_step, sensors)
                   SELECT %s, %s, %s
                   WHERE NOT EXISTS (SELECT 1 FROM readouts WHERE vehicle_id = %s AND time_step = %s)""",
                (vehicle_id, time_step, sensors, vehicle_id, time_step),
            )
            await conn.execute("UPDATE vehicles SET last_seen = now() WHERE vehicle_id = %s", (vehicle_id,))
            return cur.rowcount == 1

    async def latest_score(self, vehicle_id: int, time_step: float) -> dict[str, Any] | None:
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT vehicle_id, time_step, window_probs, alert_window, window_set, risk_48, drivers
                   FROM predictions WHERE vehicle_id = %s AND time_step = %s ORDER BY scored_at DESC LIMIT 1""",
                (vehicle_id, time_step),
            )
            row = await cur.fetchone()
            return dict(row) if row else None

    async def histories(self, vehicle_ids: list[int]) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Readouts and specifications for many vehicles in two queries, for batch scoring."""
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """SELECT r.vehicle_id, r.time_step, r.sensors FROM readouts r
                   JOIN vehicles v USING (vehicle_id)
                   WHERE r.vehicle_id = ANY(%s) ORDER BY r.vehicle_id, r.time_step""",
                (vehicle_ids,),
            )
            rows = await cur.fetchall()
            await cur.execute("SELECT vehicle_id, specs FROM vehicles WHERE vehicle_id = ANY(%s)", (vehicle_ids,))
            spec_rows = await cur.fetchall()
        readouts = pl.DataFrame(
            {
                "vehicle_id": [r[0] for r in rows],
                "time_step": [r[1] for r in rows],
                **{c: [r[2][i] for r in rows] for i, c in enumerate(SENSOR_COLUMNS)},
            },
            schema_overrides={
                "vehicle_id": pl.Int64,
                "time_step": pl.Float64,
                **dict.fromkeys(SENSOR_COLUMNS, pl.Float64),
            },
        )
        specs = pl.DataFrame(
            {"vehicle_id": [r[0] for r in spec_rows], **{c: [r[1][c] for r in spec_rows] for c in SPEC_COLUMNS}},
            schema_overrides={"vehicle_id": pl.Int64},
        )
        return readouts, specs

    async def add_predictions(self, scores: list[Score], model_version: str) -> None:
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                """INSERT INTO predictions (vehicle_id, time_step, model_version, window_probs, alert_window,
                                            window_set, risk_48, drivers)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                [
                    (
                        s.vehicle_id,
                        s.time_step,
                        model_version,
                        s.window_probs,
                        s.alert_window,
                        s.window_set,
                        s.risk_48,
                        Jsonb([asdict(d) for d in s.drivers]),
                    )
                    for s in scores
                ],
            )

    async def history(self, vehicle_id: int) -> tuple[pl.DataFrame, pl.DataFrame]:
        """The vehicle's readouts (one row per time step, latest arrival wins) and its specification."""
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT time_step, sensors FROM readouts WHERE vehicle_id = %s ORDER BY time_step",
                (vehicle_id,),
            )
            rows = await cur.fetchall()
            await cur.execute("SELECT specs FROM vehicles WHERE vehicle_id = %s", (vehicle_id,))
            spec_row = await cur.fetchone()
        if not rows or spec_row is None:
            raise LookupError(f"vehicle {vehicle_id} has no readouts or no specification yet")
        readouts = pl.DataFrame(
            {
                "vehicle_id": [vehicle_id] * len(rows),
                "time_step": [r[0] for r in rows],
                **{c: [r[1][i] for r in rows] for i, c in enumerate(SENSOR_COLUMNS)},
            },
            schema_overrides={
                "vehicle_id": pl.Int64,
                "time_step": pl.Float64,
                **dict.fromkeys(SENSOR_COLUMNS, pl.Float64),
            },
        )
        specs = pl.DataFrame({"vehicle_id": [vehicle_id], **{c: [spec_row[0][c]] for c in SPEC_COLUMNS}})
        return readouts, specs

    async def add_prediction(self, score: Score, model_version: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO predictions (vehicle_id, time_step, model_version, window_probs, alert_window,
                                            window_set, risk_48, drivers)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    score.vehicle_id,
                    score.time_step,
                    model_version,
                    score.window_probs,
                    score.alert_window,
                    score.window_set,
                    score.risk_48,
                    Jsonb([asdict(d) for d in score.drivers]),
                ),
            )

    async def fleet(self) -> list[dict[str, Any]]:
        """Every vehicle with its latest prediction, riskiest first."""
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT v.vehicle_id, v.specs, v.last_seen, p.time_step, p.scored_at, p.model_version,
                          p.window_probs, p.alert_window, p.window_set, p.risk_48
                   FROM vehicles v
                   LEFT JOIN LATERAL (
                       SELECT * FROM predictions WHERE vehicle_id = v.vehicle_id ORDER BY scored_at DESC LIMIT 1
                   ) p ON TRUE
                   ORDER BY p.risk_48 DESC NULLS LAST, v.vehicle_id"""
            )
            return list(await cur.fetchall())

    async def specs(self, vehicle_ids: list[int]) -> dict[int, dict[str, str]]:
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT vehicle_id, specs FROM vehicles WHERE vehicle_id = ANY(%s)", (vehicle_ids,))
            return {int(r[0]): dict(r[1]) for r in await cur.fetchall()}

    async def vehicle(self, vehicle_id: int) -> dict[str, Any] | None:
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute("SELECT * FROM vehicles WHERE vehicle_id = %s", (vehicle_id,))
            info = await cur.fetchone()
            if info is None:
                return None
            await cur.execute(
                """SELECT time_step, scored_at, model_version, window_probs, alert_window, window_set, risk_48, drivers
                   FROM predictions WHERE vehicle_id = %s ORDER BY scored_at""",
                (vehicle_id,),
            )
            info["predictions"] = list(await cur.fetchall())
            return dict(info)


def to_json(value: Any) -> Any:
    """Make database rows JSON-safe (datetimes as ISO strings)."""
    return json.loads(json.dumps(value, default=str))
