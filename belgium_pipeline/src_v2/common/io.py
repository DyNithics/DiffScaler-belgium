import io
from pathlib import Path

import torch
import zstandard as zstd


def save_pt_zst(obj, out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    buffer = io.BytesIO()
    torch.save(obj, buffer)

    compressed = zstd.ZstdCompressor(level=3).compress(buffer.getvalue())

    with open(out_file, "wb") as f:
        f.write(compressed)