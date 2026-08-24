from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


VALID_TARGETS = ("2mT", "UV")


def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_")
    return text.lower() or "domain"


@dataclass(frozen=True)
class PipelinePaths:
    root: Path
    domain_name: str = "domain"

    @property
    def domain_slug(self) -> str:
        return _slug(self.domain_name)

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def metadata_dir(self) -> Path:
        return self.data / "metadata"

    @property
    def processed_dir(self) -> Path:
        return self.data / "processed"

    @property
    def lowres_dir(self) -> Path:
        return self.processed_dir / "lowres"

    @property
    def highres_dir(self) -> Path:
        return self.processed_dir / "highres"

    @property
    def static_dir(self) -> Path:
        return self.processed_dir / "static"

    @property
    def normalized_dir(self) -> Path:
        return self.data / "processed_normalized"

    @property
    def normalized_lowres_dir(self) -> Path:
        return self.normalized_dir / "lowres"

    @property
    def normalized_highres_dir(self) -> Path:
        return self.normalized_dir / "highres"

    @property
    def reports_dir(self) -> Path:
        return self.data / "reports"

    @property
    def grid_file(self) -> Path:
        return self.metadata_dir / "grid_definition.json"

    @property
    def era5_processed(self) -> Path:
        return self.lowres_dir / "ERA5_lowres.pt.zst"

    def cerra_processed(self, target: str) -> Path:
        self.validate_target(target)
        return self.highres_dir / f"CERRA_highres_{target}.pt.zst"

    @property
    def dem_file(self) -> Path:
        return self.static_dir / f"{self.domain_slug}_dem_2km_epsg3035.tif"

    @property
    def latitude_file(self) -> Path:
        return self.static_dir / f"{self.domain_slug}_latitude_2km_epsg3035.tif"

    @property
    def landcover_class_file(self) -> Path:
        return self.static_dir / f"{self.domain_slug}_landcover_class_ids_2km_epsg3035.tif"

    @property
    def landcover_onehot_file(self) -> Path:
        return self.static_dir / f"{self.domain_slug}_landcover_16band_2km_epsg3035.tif"

    @property
    def borders_file(self) -> Path:
        return self.static_dir / f"borders_{self.domain_slug}_EPSG3035.geojson"

    def metadata(self, target: str, normalized: bool = False) -> Path:
        self.validate_target(target)
        suffix = "_normalized" if normalized else ""
        return self.metadata_dir / f"metadata_{target}{suffix}.csv"

    def normalization(self, target: str) -> Path:
        self.validate_target(target)
        return self.processed_dir / f"normalization_{target}.pkl"

    @property
    def normalized_lowres(self) -> Path:
        return self.normalized_lowres_dir / "ERA5_lowres_norm.pt.zst"

    def normalized_highres(self, target: str) -> Path:
        self.validate_target(target)
        return self.normalized_highres_dir / f"CERRA_highres_{target}_norm.pt.zst"

    def model_root(self, target: str) -> Path:
        self.validate_target(target)
        return self.root / "model_input" / target

    def model_metadata(self, target: str) -> Path:
        return self.model_root(target) / "metadata"

    def model_data(self, target: str) -> Path:
        return self.model_root(target) / "processed_normalized"

    def ensure_directories(self) -> None:
        directories = [
            self.data,
            self.metadata_dir,
            self.processed_dir,
            self.lowres_dir,
            self.highres_dir,
            self.static_dir,
            self.normalized_dir,
            self.normalized_lowres_dir,
            self.normalized_highres_dir,
            self.reports_dir,
        ]
        for target in VALID_TARGETS:
            directories.extend([self.model_root(target), self.model_metadata(target), self.model_data(target)])
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_target(target: str) -> None:
        if target not in VALID_TARGETS:
            raise ValueError(
                f"Unsupported target {target!r}. Expected one of {list(VALID_TARGETS)}."
            )
