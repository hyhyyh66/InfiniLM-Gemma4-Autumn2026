"""Resumable, verified downloads for the contest server. Python 3.10+, Linux."""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import shutil
import threading
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

MIB = 1024**2
BLOCK = 64 * MIB
FILES = json.loads(Path(__file__).with_name("gemma4_files.json").read_text())
LOCK = threading.Lock()


def log(*args):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def valid(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = (
        hashlib.sha256()
        if len(digest) == 64
        else hashlib.sha1(f"blob {size}\0".encode())
    )
    with path.open("rb") as src:
        while block := src.read(4 * MIB):
            h.update(block)
    return h.hexdigest() == digest


def read_range(url, file, end, total):
    start = file.tell()
    headers = {"Accept-Encoding": "identity"}
    partial = start != 0 or end != total
    if partial:
        headers["Range"] = f"bytes={start}-{end - 1}"
    with urlopen(Request(url, headers=headers), timeout=45) as response:
        if partial and (
            response.status != 206
            or response.headers.get("Content-Range")
            != f"bytes {start}-{end - 1}/{total}"
        ):
            raise ValueError("wrong range")
        while file.tell() < end:
            data = response.read(min(MIB, end - file.tell()))
            if not data:
                raise EOFError("short response")
            if file.write(data) != len(data):
                raise OSError("short write")


def download(root, model, name, size, digest, workers):
    folder = root / f"gemma-4-{model}-it"
    folder.mkdir(exist_ok=True)
    target = folder / name
    if target.exists():
        if not valid(target, size, digest):
            raise FileExistsError(f"unexpected existing {target}")
        log(model, name, "verified existing")
        return
    repo = f"google/gemma-4-{model}-it"
    urls = [
        f"https://www.modelscope.cn/models/{repo}/resolve/master/{name}",
        f"https://modelscope.cn/models/{repo}/resolve/master/{name}",
        f"https://huggingface.co/{repo}/resolve/{FILES[model]['revision']}/{name}",
    ]
    tmp = root / ".transfer" / f"{model}-{digest}.partial"
    journal = tmp.with_suffix(".blocks")
    if not tmp.exists():
        if journal.exists():
            raise RuntimeError("missing partial file")
        tmp.touch(exist_ok=False)
    have = set()
    if journal.exists():
        have = {int(x) for x in journal.read_text().splitlines() if x.isdecimal()}
    offsets = list(range(0, size, BLOCK))
    remaining = [
        i for i in offsets if i not in have or min(size, i + BLOCK) > tmp.stat().st_size
    ]
    needed = sum(min(BLOCK, size - i) for i in remaining)
    if shutil.disk_usage(root).free < needed + 5 * 1024**3:
        raise OSError("insufficient space")
    began = time.monotonic()
    done = 0

    def worker(start):
        nonlocal done
        end = min(start + BLOCK, size)
        with tmp.open("r+b", buffering=0) as handle:
            handle.seek(start)
            for attempt in range(18):
                try:
                    index = (
                        2 if attempt in (6, 12, 17) else (attempt + start // BLOCK) % 2
                    )
                    read_range(urls[index], handle, end, size)
                    break
                except (OSError, EOFError, ValueError, HTTPException) as exc:
                    log(
                        model,
                        name,
                        "retry",
                        start,
                        attempt + 1,
                        type(exc).__name__,
                        getattr(exc, "code", ""),
                    )
                    if attempt == 17:
                        raise
                    time.sleep(min(2**attempt, 25))
            os.fsync(handle.fileno())
        with LOCK:
            with journal.open("a") as f:
                print(start, file=f)
            done += end - start
            if size >= BLOCK:
                speed = done / max(time.monotonic() - began, 0.01) / MIB
                log(
                    model,
                    name,
                    f"{(size - needed + done) / size:.2%}",
                    f"{speed:.1f} MiB/s",
                    size - needed + done,
                    "/",
                    size,
                )

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(worker, i) for i in remaining]
        try:
            for job in concurrent.futures.as_completed(jobs):
                job.result()
        finally:
            for job in jobs:
                job.cancel()
    if not valid(tmp, size, digest):
        journal.unlink(missing_ok=True)
        raise ValueError(f"{model} {name} checksum mismatch")
    tmp.rename(target)
    journal.unlink(missing_ok=True)
    log(model, name, "verified", size)


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/data/models"))
    parser.add_argument("--models", nargs="+", choices=list(FILES), default=list(FILES))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    args = parser.parse_args()
    root = args.root.resolve()
    state = root / ".transfer"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log("Started", os.getpid(), root, "free", shutil.disk_usage(root).free)
        for model in args.models:
            files = FILES[model]["files"]
            for name, (size, digest) in sorted(files.items(), key=lambda x: x[1][0]):
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("invalid name")
                download(root, model, name, size, digest, args.workers)
            log(model, "READY", FILES[model]["revision"])
        log("COMPLETE", *args.models)


if __name__ == "__main__":
    main()
