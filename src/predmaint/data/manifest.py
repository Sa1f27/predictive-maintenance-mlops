"""
The SCANIA Component X dataset, version 3, pinned by size and SHA-256.

Source: Swedish National Data Service, https://doi.org/10.5878/jvb5-d390 (CC BY 4.0).
Paper: Kharazian et al., "SCANIA Component X dataset: a real-world multivariate time series dataset for
predictive maintenance", Scientific Data 12, 493 (2025), https://doi.org/10.1038/s41597-025-04802-6.
"""

from dataclasses import dataclass

BASE_URL = "https://api.researchdata.se/dataset/2024-34/3/file/data"
DATASET_DOI = "https://doi.org/10.5878/jvb5-d390"
LICENCE = "CC BY 4.0"


@dataclass(frozen=True, slots=True)
class DataFile:
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.name}"


FILES: tuple[DataFile, ...] = (
    DataFile(
        "train_operational_readouts.csv",
        1_219_209_878,
        "e01cb0bd87dfab4c9dbad215d51d81282fc0d413be96d6f819ea872fb7a3c715",
    ),
    DataFile("train_specifications.csv", 1_081_118, "47cc9a67aee19d5e2ee8620fe8e467490b2125bacc7787ce781ce9f3c1f0c38f"),
    DataFile("train_tte.csv", 345_412, "d8c2379ed7c95a575dd869730b2b3b96d660317f49e57de300518ff3b08d53a5"),
    DataFile(
        "validation_operational_readouts.csv",
        215_593_159,
        "1e1597eec866588c2ad95eb923555ad719c64b3697d9140f9cec6809349809af",
    ),
    DataFile(
        "validation_specifications.csv", 231_765, "a31e832846538dd7a1829108b69420d9377dcd05d6446d8ac1270a974fc58ae2"
    ),
    DataFile("validation_labels.csv", 38_742, "ad876c95c3696f4cfca2d76212ad6bb3cac6b2d2950a4aeaf218ee8b1548d08c"),
    DataFile(
        "test_operational_readouts.csv", 214_897_259, "81f2709cd339e0ff561f5fd3188d7f431680e32400bd788814880d7759615ba1"
    ),
    DataFile("test_specifications.csv", 231_658, "40ac8a111f6d5b416107ec1786f639766ecf1293a1c9c0c0dbf24f14c1c5d0e7"),
    DataFile("test_labels.csv", 38_682, "60f923051d4ba1bef4c81166cf9e8ca01daf3b7a29c73016c6f48a23dcfa0223"),
)

SPLITS = ("train", "validation", "test")
