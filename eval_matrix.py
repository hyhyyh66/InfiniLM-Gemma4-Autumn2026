"""Prepare the official local test matrix and compare two sets of generated answers."""

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(rows):
    items = {r["id"]: r for r in rows}
    if not items or len(items) != len(rows):
        raise ValueError("empty case list or duplicate IDs")
    return items


def matrix(root):
    assets = root / "assets"
    cfg = read(assets / "benchmark_config.json")["gemma4"]
    media = read(assets / "media_manifest.json")
    text = read(assets / "text_prompts.json")
    if len(text["prompts"]) != text["count"] or text["count"] < 20:
        raise ValueError("incomplete text set")
    sets = {"text": indexed(text["prompts"])}
    for kind in ("image", "audio"):
        sets[kind] = indexed(media[kind + "s"])
        for row in sets[kind].values():
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(assets.resolve()):
                raise ValueError("media path outside assets")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"bad media checksum: {row['id']}")
    for model in cfg["models"]:
        if not model.startswith("google/gemma-4-") or Path(model).name != model[7:]:
            raise ValueError("invalid model ID")
        for kind, rows in sets.items():
            if model in cfg[kind + "_models"]:
                yield model, kind, rows


def commands(root, results, port, model, kind):
    """Print only. The user launches the official scripts with a colocated server."""
    text = kind == "text"
    script = "run_text_correctness.py" if text else f"run_{kind}_inference.py"
    source = "text_prompts.json" if text else "media_manifest.json"
    path = results / Path(model).name / f"{kind}.json"
    return shlex.join(
        [
            "python",
            str(root / "scripts" / script),
            "--api-url",
            f"http://127.0.0.1:{port}/v1",
            "--model",
            model,
            "--prompts" if text else "--manifest",
            str(root / "assets" / source),
            "--temperature",
            "0",
            "--output",
            str(path),
        ]
    )


def compare(model, rows, reference, candidate):
    issues = []
    results = []
    for role, data in (("reference", reference), ("candidate", candidate)):
        if data.get("model") != model:
            raise ValueError(f"{role}: model mismatch")
        items = indexed(data["results"])
        if items.keys() != rows.keys():
            raise ValueError(
                f"{role}: incorrect case IDs {sorted(items.keys() ^ rows.keys())}"
            )
        for key, spec in rows.items():
            item = items[key]
            output = item.get("output")
            if any(item.get(k) != spec[k] for k in ("prompt", "path") if k in spec):
                issues.append((key, role, "different input"))
            if item.get("error") or not isinstance(output, str) or not output.strip():
                issues.append((key, role, "error or empty answer"))
            elif (
                "expected_contains" in spec
                and spec["expected_contains"].lower() not in output.lower()
            ):
                issues.append((key, role, "expected substring missing"))
        results.append(items)
    for key in rows:
        if results[0][key].get("output") != results[1][key].get("output"):
            issues.append((key, "comparison", "different generated text"))
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("--commands", type=Path, metavar="RESULT_DIR")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--compare", nargs=2, type=Path, metavar=("HF_DIR", "ENGINE_DIR")
    )
    args = parser.parse_args()
    if args.commands and args.compare:
        parser.error("choose either --commands or --compare")
    if args.compare and args.compare[0].resolve() == args.compare[1].resolve():
        parser.error("use independent result directories")
    cases = list(matrix(args.package))
    print(
        f"Verified inputs: {len(cases)} groups, {sum(len(c[2]) for c in cases)} cases",
        file=sys.stderr,
    )
    failed = False
    for model, kind, rows in cases:
        if args.commands:
            print(commands(args.package, args.commands, args.port, model, kind))
        elif args.compare:
            files = [d / Path(model).name / f"{kind}.json" for d in args.compare]
            try:
                if files[0].samefile(files[1]):
                    raise ValueError("shared result file")
                issues = compare(model, rows, read(files[0]), read(files[1]))
                print(model, kind, issues or "OK")
                failed |= bool(issues)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                print(model, kind, str(exc))
                failed = True
        else:
            print(model, kind, len(rows))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
