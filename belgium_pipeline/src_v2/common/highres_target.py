from __future__ import annotations


VALID_HIGHRES_TARGETS = {"2mT", "UV"}

TARGET_VARIABLES = {
    "2mT": ["2mT"],
    "UV": ["U10", "V10"],
}

AROME_OUTPUT_KEYS = {
    "2mT": "arome_2mt_ptzst",
    "UV": "arome_uv_ptzst",
}


def normalize_highres_target(value: object) -> str:
    raw = str(value).strip()

    aliases = {
        "2mt": "2mT",
        "t2m": "2mT",
        "temperature": "2mT",
        "uv": "UV",
        "wind": "UV",
        "10m_wind": "UV",
    }

    target = aliases.get(raw.lower(), raw)

    if target not in VALID_HIGHRES_TARGETS:
        raise ValueError(
            f"Unsupported high-resolution target: {value!r}. "
            f"Allowed values: {sorted(VALID_HIGHRES_TARGETS)}"
        )

    return target


def get_highres_targets(cfg: dict) -> list[str]:
    """
    Return all high-resolution targets requested by the pipeline.

    Preferred configuration:

        highres:
          targets:
            - 2mT
            - UV

    A legacy single target is also accepted:

        highres:
          target: UV
    """
    highres_cfg = cfg.get("highres", {})

    configured = highres_cfg.get("targets")

    if configured is None:
        legacy_target = highres_cfg.get("target")

        if legacy_target is None:
            return ["2mT", "UV"]

        configured = [legacy_target]

    if not isinstance(configured, (list, tuple)):
        configured = [configured]

    targets = [
        normalize_highres_target(value)
        for value in configured
    ]

    # Remove duplicates while preserving order.
    targets = list(dict.fromkeys(targets))

    if not targets:
        raise ValueError(
            "highres.targets must contain at least one target."
        )

    return targets


def get_highres_target(
    cfg: dict,
    target_name: str | None = None,
) -> dict:
    """
    Resolve one target configuration.

    If target_name is omitted, exactly one configured target must exist.
    """
    if target_name is None:
        targets = get_highres_targets(cfg)

        if len(targets) != 1:
            raise ValueError(
                "Multiple high-resolution targets are configured. "
                "Pass target_name explicitly."
            )

        target_name = targets[0]

    target = normalize_highres_target(target_name)

    return {
        "kind": target,
        "variables": list(TARGET_VARIABLES[target]),
        "output_config_key": AROME_OUTPUT_KEYS[target],
    }