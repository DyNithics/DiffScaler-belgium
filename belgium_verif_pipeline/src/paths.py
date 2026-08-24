from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


VALID_TARGETS = ("2mT", "UV")


@dataclass(frozen=True)
class PipelinePaths:
    root: Path

    # ============================================================
    # Main directories
    # ============================================================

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

    # ============================================================
    # Grid
    # ============================================================

    @property
    def grid_file(self) -> Path:
        return self.metadata_dir / "grid_definition.json"

    # ============================================================
    # Processed ERA5
    # ============================================================

    @property
    def era5_processed(self) -> Path:
        return self.lowres_dir / "ERA5_lowres.pt.zst"

    # ============================================================
    # Processed CERRA
    # ============================================================

    def cerra_processed(self, target: str) -> Path:
        self.validate_target(target)

        return (
            self.highres_dir
            / f"CERRA_highres_{target}.pt.zst"
        )

    # ============================================================
    # Static fields
    # ============================================================

    @property
    def dem_file(self) -> Path:
        return (
            self.static_dir
            / "belgium_dem_2km_epsg3035.tif"
        )

    @property
    def latitude_file(self) -> Path:
        return (
            self.static_dir
            / "belgium_latitude_2km_epsg3035.tif"
        )

    @property
    def landcover_class_file(self) -> Path:
        return (
            self.static_dir
            / "belgium_landcover_class_ids_2km_epsg3035.tif"
        )

    @property
    def landcover_onehot_file(self) -> Path:
        return (
            self.static_dir
            / "belgium_landcover_16band_2km_epsg3035.tif"
        )

    @property
    def borders_file(self) -> Path:
        return (
            self.static_dir
            / "borders_belgium_EPSG3035.geojson"
        )

    # ============================================================
    # Metadata
    # ============================================================

    def metadata(
        self,
        target: str,
        normalized: bool = False,
    ) -> Path:
        self.validate_target(target)

        suffix = "_normalized" if normalized else ""

        return (
            self.metadata_dir
            / f"metadata_{target}{suffix}.csv"
        )

    # ============================================================
    # Normalization statistics
    # ============================================================

    def normalization(self, target: str) -> Path:
        self.validate_target(target)

        return (
            self.processed_dir
            / f"normalization_{target}.pkl"
        )

    # ============================================================
    # Normalized ERA5
    #
    # Shared by both 2mT and UV.
    # ============================================================

    @property
    def normalized_lowres(self) -> Path:
        return (
            self.normalized_lowres_dir
            / "ERA5_lowres_norm.pt.zst"
        )

    # ============================================================
    # Normalized CERRA
    #
    # Separate files for 2mT and UV.
    # ============================================================

    def normalized_highres(
        self,
        target: str,
    ) -> Path:
        self.validate_target(target)

        return (
            self.normalized_highres_dir
            / f"CERRA_highres_{target}_norm.pt.zst"
        )

    # ============================================================
    # Directory creation
    # ============================================================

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

        for directory in directories:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

    # ============================================================
    # Validation
    # ============================================================

    @staticmethod
    def validate_target(target: str) -> None:
        if target not in VALID_TARGETS:
            raise ValueError(
                f"Unsupported target {target!r}. "
                f"Expected one of {list(VALID_TARGETS)}."
            )