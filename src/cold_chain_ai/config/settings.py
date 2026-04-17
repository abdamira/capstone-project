from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ProjectPaths:
    root: Path = Path(__file__).resolve().parents[3]
    data_raw: Path = field(init=False)
    data_interim: Path = field(init=False)
    data_processed: Path = field(init=False)
    legacy_feature_store: Path = field(init=False)
    archived_legacy_feature_store: Path = field(init=False)
    artifacts_models: Path = field(init=False)
    artifacts_reports: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_raw = self.root / "data" / "raw"
        self.data_interim = self.root / "data" / "interim"
        self.data_processed = self.root / "data" / "processed"
        self.legacy_feature_store = self.root / "data cleansing" / "coldchain" / "data"
        self.archived_legacy_feature_store = self.root / "archive" / "legacy_prototype" / "coldchain" / "data"
        self.artifacts_models = self.root / "artifacts" / "models"
        self.artifacts_reports = self.root / "artifacts" / "reports"


PATHS = ProjectPaths()
