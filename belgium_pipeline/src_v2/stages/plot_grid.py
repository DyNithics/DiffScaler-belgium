import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src_v2.common.config import metadata_path, report_path


def add_rect(ax, bounds, label):
    xmin, ymin, xmax, ymax = bounds
    ax.add_patch(
        Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            fill=False,
            linewidth=2,
            label=label,
        )
    )


def run_plot_grid(cfg):
    grid_file = metadata_path(cfg, cfg["outputs"]["grid_json"])

    with open(grid_file, "r") as f:
        grid = json.load(f)

    out_dir = report_path(cfg, "grid")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    add_rect(ax, grid["highres"]["bounds"], "High-res 2 km")
    add_rect(ax, grid["lowres"]["bounds"], "Low-res 16 km")

    ax.set_title("Belgium DiffScaler grids")
    ax.set_xlabel(f"X ({cfg['target_crs']})")
    ax.set_ylabel(f"Y ({cfg['target_crs']})")
    ax.legend()
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)

    out_file = out_dir / "grid_overlay.png"
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved grid plot:", out_file)