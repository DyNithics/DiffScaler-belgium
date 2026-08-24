import numpy as np
import matplotlib.pyplot as plt


def plot_raster_array(array, out_file, title="", cmap=None):
    arr = np.asarray(array)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(im, ax=ax, shrink=0.8)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_nan_mask(array, out_file, title="NaN mask"):
    arr = np.asarray(array)
    mask = ~np.isfinite(arr)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mask)
    ax.set_title(title)
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(im, ax=ax, shrink=0.8)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)