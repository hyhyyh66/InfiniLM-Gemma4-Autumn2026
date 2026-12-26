"""Pass two unmodified E2B weight tensors to the offline cache test."""

import argparse
import json
import struct
import subprocess
from pathlib import Path

from verify import unique


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("binary", type=Path)
    cli.add_argument("model_dir", type=Path)
    args = cli.parse_args()
    tensors = []
    with (args.model_dir / "model.safetensors").open("rb") as src:
        (size,) = struct.unpack("<Q", src.read(8))
        if not 0 < size <= 16 * 1024**2:
            raise ValueError("invalid header length")
        header = json.loads(src.read(size), object_pairs_hook=unique)
        for kind in ["k", "v"]:
            desc = header[f"model.language_model.layers.0.self_attn.{kind}_proj.weight"]
            start, end = desc["data_offsets"]
            if (
                desc["dtype"] != "BF16"
                or desc["shape"] != [256, 1536]
                or start < 0
                or end - start != 256 * 1536 * 2
            ):
                raise ValueError("unexpected E2B fixture")
            src.seek(8 + size + start)
            tensors.append(src.read(end - start))
    subprocess.run(
        [args.binary.resolve(), args.model_dir / "config.json"],
        input=b"".join(tensors),
        check=True,
    )


if __name__ == "__main__":
    main()
