"""Direct, offline Transformers baseline. No engine score or HTTP service."""

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

from eval_matrix import matrix


def check_inputs(args):
    from transformers import AutoProcessor

    processors = {}
    total = 0
    for model_id, kind, rows in matrix(args.package):
        if model_id not in processors:
            processors[model_id] = AutoProcessor.from_pretrained(
                args.root / Path(model_id).name, local_files_only=True
            )
        for row in rows.values():
            batch = encode(processors[model_id], kind, row, args.package)
            validate_inputs(batch, kind)
            total += 1
        print(model_id, kind, len(rows), flush=True)
    print("Preprocessed", total, "inputs. No generation.")


def validate_inputs(batch, kind):
    fields = {
        "text": (),
        "image": ("pixel_values", "image_position_ids"),
        "audio": ("input_features", "input_features_mask"),
    }
    for field in ("input_ids", "attention_mask", *fields[kind]):
        if field not in batch or not batch[field].numel():
            raise ValueError(f"missing or empty {field}")
    ids = batch["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape != batch["attention_mask"].shape:
        raise ValueError("invalid token or mask shape")


def read_audio(path, rate):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    data, src = sf.read(path, always_2d=True, dtype="float32")
    data = data.mean(axis=1)
    if src != rate:
        factor = math.gcd(src, rate)
        data = resample_poly(data, rate // factor, src // factor)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("invalid decoded audio")
    return data


def encode(processor, kind, row, package):
    content = [{"type": "text", "text": row["prompt"]}]
    media = {}
    if kind != "text":
        content.append({"type": kind})
        path = package / row["path"]
        if kind == "image":
            from PIL import Image

            with Image.open(path) as image:
                media["images"] = [image.convert("RGB")]
        else:
            rate = processor.feature_extractor.sampling_rate
            media["audio"] = [read_audio(path, rate)]
            media["sampling_rate"] = rate
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    return processor(
        text=prompt, add_special_tokens=False, return_tensors="pt", **media
    )


def generate(model, proc, batch, limit, torch):
    inputs = {
        k: t.to(
            device="cuda:0", dtype=model.dtype if t.is_floating_point() else t.dtype
        )
        for k, t in batch.items()
    }
    start = inputs["input_ids"].shape[1]
    torch.cuda.synchronize()
    tic = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=limit,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    if result.device.type != "cuda":
        raise RuntimeError("generation returned off-device")
    generated = result[0, start:].tolist()
    return {
        "output": proc.tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "token_ids": generated,
        "prompt_length": start,
        "elapsed_sec": elapsed,
    }


def run(args):
    import torch
    import transformers
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration

    checkpoint = args.root / args.model
    model_id = f"google/{args.model}"
    groups = [
        (kind, rows)
        for name, kind, rows in matrix(args.package)
        if name == model_id and kind in args.modalities
    ]
    if set(args.modalities) != {kind for kind, _ in groups}:
        raise ValueError("unavailable model/modality combination")
    if (
        not torch.cuda.is_available()
        or "C550" not in torch.cuda.get_device_name(0).upper()
    ):
        raise RuntimeError("requires MetaX C550")
    meta = {
        "source": "Transformers direct greedy reference",
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "dtype": "bfloat16",
        "attention": "eager",
    }
    print("START", model_id, meta, flush=True)
    proc = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    options = {}
    if importlib.util.find_spec("accelerate"):
        options["device_map"] = {"": "cuda:0"}
    model = (
        Gemma4ForConditionalGeneration.from_pretrained(
            checkpoint,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
            **options,
        )
        .to("cuda:0")
        .eval()
    )
    if any(t.device != torch.device("cuda:0") for t in model.parameters()):
        raise RuntimeError("parameters outside C550")
    print("LOADED", args.model, torch.cuda.memory_allocated(), flush=True)
    folder = args.output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    failures = 0
    for kind, rows in groups:
        path = folder / f"{kind}.json"
        if path.exists():
            raise FileExistsError(path)
        results = []
        for i, row in enumerate(rows.values()):
            record = {**row, "error": None, "output": ""}
            try:
                batch = encode(proc, kind, row, args.package)
                validate_inputs(batch, kind)
                record.update(
                    generate(model, proc, batch, 256 if kind == "text" else 128, torch)
                )
                if not record["output"]:
                    raise ValueError("empty response")
            except (
                ValueError,
                RuntimeError,
                ImportError,
                OSError,
                TypeError,
                KeyError,
                AttributeError,
            ) as exc:
                record["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            ok = not record["error"]
            if kind == "text":
                ok = ok and row["expected_contains"].lower() in record["output"].lower()
                record["passed"] = ok
            results.append(record)
            failures += int(not ok)
            payload = {
                **meta,
                "model": model_id,
                "total": len(rows),
                "completed": i + 1,
                "results": results,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            print(
                args.model,
                row["id"],
                "OK" if ok else "FAIL",
                record["error"] or len(record["token_ids"]),
                flush=True,
            )
            if record["error"] and i == 0:
                break
        print(
            "SUMMARY",
            args.model,
            kind,
            len(results),
            "of",
            len(rows),
            "errors",
            sum(bool(r["error"]) for r in results),
            "text_hits",
            sum(r.get("passed", False) for r in results),
            "peak_bytes",
            payload["peak_allocated_bytes"],
            flush=True,
        )
    print("END", args.model, "failures", failures, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--root", type=Path, default=Path("/data/models"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=["gemma-4-E2B-it", "gemma-4-E4B-it"])
    mode.add_argument("--check-inputs", action="store_true")
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=["text", "image", "audio"],
    )
    options = parser.parse_args()
    if options.check_inputs:
        if options.output or options.modalities:
            parser.error("--check-inputs checks all inputs without saving answers")
        check_inputs(options)
    else:
        if not options.output:
            parser.error("provide a separate output directory for model generation")
        options.modalities = options.modalities or ["text", "image", "audio"]
        raise SystemExit(run(options))
