"""Read only Gemma 4 checkpoint headers, then run the native manifest checks."""

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def read_shapes(stream):
    (size,) = struct.unpack("<Q", stream.read(8))
    if not 0 < size <= 16 * 1024 * 1024:
        raise ValueError("invalid safetensors header length")
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("truncated header")
    header = json.loads(raw, object_pairs_hook=unique)
    header.pop("__metadata__", None)
    result = {}
    for key, tensor in header.items():
        shape = tensor["shape"]
        if not isinstance(shape, list) or any(
            type(n) is not int or n < 0 for n in shape
        ):
            raise ValueError(f"invalid shape: {key}")
        result[key] = shape
    return result


def collect(directory):
    index = directory / "model.safetensors.index.json"
    locations = None
    if index.exists():
        locations = json.loads(index.read_bytes(), object_pairs_hook=unique)[
            "weight_map"
        ]
        names = sorted(set(locations.values()))
    else:
        names = ["model.safetensors"]
    shapes = {}
    for name in names:
        path = (directory / name).resolve()
        if (
            not path.is_relative_to(directory.resolve())
            or path.suffix != ".safetensors"
        ):
            raise ValueError("invalid shard path")
        with path.open("rb") as stream:
            shard = read_shapes(stream)
        for key, shape in shard.items():
            if key in shapes or (locations is not None and locations.get(key) != name):
                raise ValueError(f"duplicate or misplaced tensor: {key}")
            shapes[key] = shape
    if locations is not None and locations.keys() != shapes.keys():
        raise ValueError("index and shards disagree")
    return shapes


def verify(binary, config, shapes):
    with tempfile.TemporaryDirectory() as tmp:
        cfg, manifest = Path(tmp) / "config.json", Path(tmp) / "shapes.json"

        def check(c, data, reason=None):
            cfg.write_text(json.dumps(c), encoding="utf-8")
            manifest.write_text(json.dumps(data), encoding="utf-8")
            proc = subprocess.run(
                [binary, cfg, manifest], text=True, capture_output=True
            )
            if reason is None:
                if proc.returncode:
                    raise RuntimeError(proc.stderr)
                print(proc.stdout.strip())
            elif proc.returncode != 1 or reason not in proc.stderr:
                raise AssertionError((reason, proc.returncode, proc.stderr))

        check(config, shapes)
        key = "model.language_model.layers.0.self_attn.q_proj.weight"
        missing = shapes.copy()
        del missing[key]
        check(config, missing, "missing tensor")
        check(config, {**shapes, key: [1, 1]}, "shape mismatch")
        check(config, {**shapes, "extra.weight": [1]}, "unexpected tensor")
        check({**config, "model_type": "gemma4_unified"}, shapes, "model_type")
        text = config["text_config"]
        for invalid, reason in [
            ({"enable_moe_block": True}, "MoE"),
            ({"layer_types": []}, "layer_types"),
            ({"num_kv_shared_layers": text["num_hidden_layers"] - 1}, "source layer"),
            ({"num_key_value_heads": 0}, "dimension"),
        ]:
            check({**config, "text_config": {**text, **invalid}}, shapes, reason)
        print("8 negative checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--shapes",
        type=Path,
        help="Pre-extracted JSON mapping of tensor names to shapes",
    )
    args = parser.parse_args()
    config = json.loads(
        (args.directory / "config.json").read_bytes(), object_pairs_hook=unique
    )
    shapes = (
        json.loads(args.shapes.read_bytes(), object_pairs_hook=unique)
        if args.shapes
        else collect(args.directory)
    )
    verify(args.binary.resolve(), config, shapes)


if __name__ == "__main__":
    main()
