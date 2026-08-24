from pathlib import Path

from src_v2.common.highres_target import (
    get_highres_target,
    normalize_highres_target,
)


VALID_HIGHRES_SOURCES = {"arome", "cerra"}

DEFAULT_HIGHRES_FILENAMES = {
    ("arome", "2mT"): "AROME_highres_2mT_EPSG3035_2km.pt.zst",
    ("arome", "UV"): "AROME_highres_UV_EPSG3035_2km.pt.zst",
    ("cerra", "2mT"): "CERRA_highres_2mT_EPSG3035_2km.pt.zst",
    ("cerra", "UV"): "CERRA_highres_UV_EPSG3035_2km.pt.zst",
}


def get_highres_source(cfg: dict) -> str:
    source = str(
        cfg.get("highres", {}).get("source", "arome")
    ).strip().lower()

    if source not in VALID_HIGHRES_SOURCES:
        raise ValueError(
            f"Unsupported high-resolution source: {source!r}. "
            f"Allowed values: {sorted(VALID_HIGHRES_SOURCES)}"
        )

    return source


def get_highres_variables(
    cfg: dict,
    target_name: str,
) -> list[str]:
    return list(
        get_highres_target(
            cfg,
            target_name,
        )["variables"]
    )


def get_processed_highres_filename(
    cfg: dict,
    target_name: str,
) -> str:
    source = get_highres_source(cfg)
    target = normalize_highres_target(target_name)

    return DEFAULT_HIGHRES_FILENAMES[
        (source, target)
    ]


def get_processed_highres_file(
    cfg: dict,
    target_name: str,
) -> Path:
    source = get_highres_source(cfg)
    target = normalize_highres_target(target_name)

    custom_path_keys = {
        ("cerra", "2mT"): "cerra_processed_2mt_file",
        ("cerra", "UV"): "cerra_processed_uv_file",
    }

    custom_key = custom_path_keys.get((source, target))

    if custom_key is not None:
        configured_path = cfg.get("paths", {}).get(custom_key)

        if configured_path:
            return Path(configured_path).expanduser().resolve()

    return (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["highres_dir"]
        / get_processed_highres_filename(
            cfg,
            target,
        )
    ).expanduser().resolve()