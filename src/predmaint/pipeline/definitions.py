"""
The pipeline as Dagster assets: each step is a named data product with its dependencies, metadata and lineage.
Run `uv run dagster dev` and open http://localhost:3000 to see and materialise them.
"""

import dagster as dg

from predmaint.config import settings
from predmaint.data.download import download_all
from predmaint.data.manifest import DATASET_DOI, LICENCE
from predmaint.data.prepare import prepare_all
from predmaint.features.datasets import LANDMARKS_PER_VEHICLE, SEED, build_all

FEATURES_DIR = settings.data_dir / "features"


@dg.asset(group_name="data", description="SCANIA Component X v3, downloaded and checked against pinned SHA-256 sums.")
def raw_dataset() -> dg.MaterializeResult[None]:
    paths = download_all(settings.raw_dir)
    return dg.MaterializeResult(
        metadata={"files": len(paths), "source": dg.MetadataValue.url(DATASET_DOI), "licence": LICENCE},
    )


@dg.asset(
    group_name="data",
    deps=[raw_dataset],
    description="Every table validated against its data contract and cross-checked, written as Parquet.",
)
def validated_tables() -> dg.MaterializeResult[None]:
    counts = prepare_all(settings.raw_dir, settings.processed_dir)
    return dg.MaterializeResult(metadata={k: dg.MetadataValue.int(v) for k, v in counts.items()})


@dg.asset(
    group_name="features",
    deps=[validated_tables],
    description="Training cut points with survival targets; validation and test at their last readout.",
)
def feature_tables() -> dg.MaterializeResult[None]:
    counts = build_all(settings.processed_dir, FEATURES_DIR)
    return dg.MaterializeResult(
        metadata={
            **{f"{k}_rows": dg.MetadataValue.int(v) for k, v in counts.items()},
            "landmarks_per_vehicle": LANDMARKS_PER_VEHICLE,
            "seed": SEED,
        },
    )


defs = dg.Definitions(assets=[raw_dataset, validated_tables, feature_tables])
