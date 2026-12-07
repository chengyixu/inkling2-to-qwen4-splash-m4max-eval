#!/usr/bin/env python3
"""Resumable, SHA-256-verified dual-CDN downloader for Qwen4 Atomic Uncensored MLX + DFlash2 + Looped-Qwen4."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import requests
from huggingface_hub import get_token

LAB = Path("~/Models/real-agent-lab")
HERE = LAB / "research/definitive-local-stack-20261206"
MANIFEST_PATH = HERE / "qwen4-download-manifest.json"

DEST_DIRS = {
    "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit": LAB / "candidates/qwen4-atomic-mlx-ad-4bit",
    "RadixArk/Qwen4-35B-A3B-Dflash2": LAB / "candidates/qwen4-radixark-dflash2",
    "sliderforthewin/Looped-Qwen4-35B-A3B": LAB / "candidates/looped-qwen4-adapter",
}

# Exact byte-identical ModelScope mirrors verified by LFS SHA-256:
MS_MIRROR_MAP = {
    ("RadixArk/Qwen4-35B-A3B-Dflash2", "*"): "RadixArk/Qwen4-35B-A3B-Dflash2",
    ("sliderforthewin/Looped-Qwen4-35B-A3B", "*"): "sliderforthewin/Looped-Qwen4-35B-A3B",
    (
        "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit",
        "model-00002-of-00007.safetensors",
    ): "AtomicChat/Qwen4-35B-A3B-MLX-AD-4bit",
    (
        "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit",
        "tokenizer.json",
    ): "AtomicChat/Qwen4-35B-A3B-MLX-AD-4bit",
}

CHUNK_SIZE = 1024 * 1024  # 1 MiB chunks avoid proxy buffering stalls
URL_TTL_SECONDS = 1200.0  # Refresh signed CDN URLs every 20 minutes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def ms_repo_for(repo_id: str, rel_path: str) -> str | None:
    return MS_MIRROR_MAP.get((repo_id, rel_path)) or MS_MIRROR_MAP.get((repo_id, "*"))


class SignedUrlCache:
    def __init__(self, hf_token: str | None):
        self._auth = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str], tuple[str, float]] = {}

    def resolve_hf(self, repo_id: str, revision: str, rel_path: str, force: bool = False) -> str:
        key = ("hf", f"{repo_id}@{revision}", rel_path)
        now = time.time()
        with self._lock:
            if not force and key in self._entries:
                url, ts = self._entries[key]
                if now - ts < URL_TTL_SECONDS:
                    return url
        api_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel_path}"
        last_err = "unknown"
        sess = requests.Session()
        for attempt in range(35):
            try:
                r = sess.get(
                    api_url,
                    headers={**self._auth, "User-Agent": "huggingface_hub/0.29"},
                    allow_redirects=False,
                    timeout=18,
                )
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers["Location"]
                    if loc.startswith("/"):
                        loc = "https://huggingface.co" + loc
                    with self._lock:
                        self._entries[key] = (loc, time.time())
                    return loc
                if r.status_code == 200:
                    return api_url
                last_err = f"HTTP {r.status_code}"
                if r.status_code >= 500:
                    sess = requests.Session()
            except Exception as e:
                last_err = str(e)
                sess = requests.Session()
            time.sleep(min(1.5 * (attempt + 1), 10.0))
        raise RuntimeError(f"Could not resolve HF URL for {repo_id}/{rel_path}: {last_err}")

    def resolve_ms(self, ms_repo: str, rel_path: str, force: bool = False) -> str:
        key = ("ms", ms_repo, rel_path)
        now = time.time()
        with self._lock:
            if not force and key in self._entries:
                url, ts = self._entries[key]
                if now - ts < URL_TTL_SECONDS:
                    return url
        api_url = f"https://modelscope.cn/api/v1/models/{ms_repo}/repo?Revision=master&FilePath={rel_path}"
        last_err = "unknown"
        for attempt in range(8):
            try:
                r = requests.get(api_url, allow_redirects=False, timeout=18)
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers["Location"]
                    with self._lock:
                        self._entries[key] = (loc, time.time())
                    return loc
                if r.status_code == 200:
                    return api_url
                last_err = f"HTTP {r.status_code}"
            except Exception as e:
                last_err = str(e)
            time.sleep(min(1.5 * (attempt + 1), 8.0))
        raise RuntimeError(f"Could not resolve MS URL for {ms_repo}/{rel_path}: {last_err}")


def download_small_file(
    url_cache: SignedUrlCache,
    repo_id: str,
    revision: str,
    rel_path: str,
    expected_size: int,
    expected_sha: str | None,
    dest: Path,
) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        if not expected_sha or sha256_file(dest) == expected_sha:
            return
    dest.parent.mkdir(parents=True, exist_ok=True)
    auth = url_cache._auth
    api_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel_path}"
    for attempt in range(30):
        try:
            r = requests.get(
                api_url,
                headers={**auth, "User-Agent": "huggingface_hub/0.29"},
                allow_redirects=False,
                timeout=20,
            )
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers["Location"]
                if loc.startswith("/"):
                    loc = "https://huggingface.co" + loc
                r2 = requests.get(loc, timeout=45)
                r2.raise_for_status()
                data = r2.content
            elif r.status_code == 200:
                data = r.content
            else:
                time.sleep(1.5)
                continue
            if len(data) != expected_size:
                raise ValueError(f"Size mismatch on {rel_path}: {len(data)} != {expected_size}")
            if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
                raise ValueError(f"SHA256 mismatch on {rel_path}")
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            print(f"[SMALL OK] {repo_id}/{rel_path} ({expected_size} B)", flush=True)
            return
        except Exception as e:
            if attempt == 29:
                raise RuntimeError(f"Failed small file {repo_id}/{rel_path}: {e}") from e
            time.sleep(min(1.5 * (attempt + 1), 10.0))


def download_large_file(
    url_cache: SignedUrlCache,
    repo_id: str,
    revision: str,
    rel_path: str,
    expected_size: int,
    expected_sha: str | None,
    dest: Path,
    workers: int,
    prefer_ms: bool,
    global_stats: dict,
    stats_lock: threading.Lock,
) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        if not expected_sha or sha256_file(dest) == expected_sha:
            with stats_lock:
                global_stats["verified_bytes"] += expected_size
                global_stats["resumed_bytes"] += expected_size
            print(f"[ALREADY VERIFIED] {dest.name} ({expected_size/1048576:.1f} MiB)", flush=True)
            return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    bmp_path = dest.with_name(dest.name + ".bitmap")
    num_chunks = (expected_size + CHUNK_SIZE - 1) // CHUNK_SIZE

    if bmp_path.exists() and part_path.exists() and bmp_path.stat().st_size == num_chunks:
        bitmap = bytearray(bmp_path.read_bytes())
    else:
        bitmap = bytearray(num_chunks)
        with open(part_path, "ab") as pf:
            pf.truncate(expected_size)
        bmp_path.write_bytes(bitmap)

    already_done = sum(bitmap)
    if already_done:
        done_bytes = min(already_done * CHUNK_SIZE, expected_size)
        with stats_lock:
            global_stats["resumed_bytes"] += done_bytes
        print(
            f"[RESUME] {dest.name}: {already_done}/{num_chunks} chunks already present",
            flush=True,
        )

    todo: queue.Queue[int] = queue.Queue()
    for idx in range(num_chunks):
        if not bitmap[idx]:
            todo.put(idx)

    ms_repo = ms_repo_for(repo_id, rel_path) if prefer_ms else None
    fd = os.open(part_path, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, expected_size)
    bmp_lock = threading.Lock()
    tls = threading.local()
    stop_event = threading.Event()
    errors: list[Exception] = []

    def worker() -> None:
        tls.session = requests.Session()
        while not stop_event.is_set():
            try:
                idx = todo.get_nowait()
            except queue.Empty:
                return
            start = idx * CHUNK_SIZE
            end = min(start + CHUNK_SIZE, expected_size) - 1
            want_len = end - start + 1
            success = False
            for attempt in range(25):
                if stop_event.is_set():
                    return
                use_ms = bool(ms_repo) and (attempt % 3 != 2)
                force_refresh = attempt in (4, 10, 16, 22)
                try:
                    cdn_url = (
                        url_cache.resolve_ms(ms_repo, rel_path, force=force_refresh)
                        if use_ms
                        else url_cache.resolve_hf(repo_id, revision, rel_path, force=force_refresh)
                    )
                    resp = tls.session.get(
                        cdn_url,
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=(12, 40),
                    )
                    if resp.status_code in (401, 403):
                        if use_ms:
                            url_cache.resolve_ms(ms_repo, rel_path, force=True)
                        else:
                            url_cache.resolve_hf(repo_id, revision, rel_path, force=True)
                        time.sleep(1.0)
                        continue
                    if resp.status_code in (200, 206) and len(resp.content) == want_len:
                        os.pwrite(fd, resp.content, start)
                        with bmp_lock:
                            bitmap[idx] = 1
                            done_now = sum(bitmap)
                            if done_now % 32 == 0 or done_now == num_chunks:
                                tmp_b = bmp_path.with_name(bmp_path.name + ".tmp")
                                tmp_b.write_bytes(bitmap)
                                tmp_b.replace(bmp_path)
                        with stats_lock:
                            global_stats["downloaded_bytes"] += want_len
                        success = True
                        break
                except Exception:
                    tls.session = requests.Session()
                time.sleep(min(1.0 + 0.6 * attempt, 10.0))
            if not success:
                err = RuntimeError(f"Failed chunk {idx} of {dest.name} after 25 attempts")
                with bmp_lock:
                    errors.append(err)
                stop_event.set()
                return

    try:
        if not todo.empty():
            src_tag = f"MS({ms_repo})+HF" if ms_repo else "HF"
            print(
                f"[START LARGE] {dest.name} ({expected_size/1048576:.1f} MiB, {todo.qsize()} chunks, workers={workers}, src={src_tag})",
                flush=True,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(worker) for _ in range(workers)]
                concurrent.futures.wait(futs)
        if errors:
            raise errors[0]
    finally:
        os.fsync(fd)
        os.close(fd)

    print(f"[VERIFYING SHA256] {dest.name} ...", flush=True)
    actual_sha = sha256_file(part_path)
    if expected_sha and actual_sha != expected_sha:
        bmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch on {dest.name}: got {actual_sha}, expected {expected_sha}"
        )
    part_path.replace(dest)
    bmp_path.unlink(missing_ok=True)
    with stats_lock:
        global_stats["verified_bytes"] += expected_size
    print(f"[VERIFIED OK] {dest.name} sha256={actual_sha[:16]}...", flush=True)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text())
    total_bytes = sum(r["total_bytes"] for r in manifest.values())
    print(
        f"=== Qwen4 Stack Resumable Downloader: {total_bytes/1073741824:.3f} GiB total ===",
        flush=True,
    )

    url_cache = SignedUrlCache(get_token())
    global_stats = {"downloaded_bytes": 0, "resumed_bytes": 0, "verified_bytes": 0}
    stats_lock = threading.Lock()
    done_flag = threading.Event()
    t_boot = time.time()

    def reporter() -> None:
        last_dl = 0
        last_t = time.time()
        while not done_flag.wait(30.0):
            now = time.time()
            with stats_lock:
                dl = global_stats["downloaded_bytes"]
                res = global_stats["resumed_bytes"]
                ver = global_stats["verified_bytes"]
            done_total = dl + res + ver - min(res, ver)
            # cleaner accounting: inspect actual files on disk
            inst_rate = (dl - last_dl) / max(now - last_t, 0.001) / 1048576
            avg_rate = dl / max(now - t_boot, 0.001) / 1048576
            last_dl, last_t = dl, now
            rem_mib = max(total_bytes - (dl + res), 0) / 1048576
            eta_min = rem_mib / max(avg_rate, 0.01) / 60.0
            pct = 100.0 * min(dl + res, total_bytes) / max(total_bytes, 1)
            print(
                f"[PROGRESS {time.strftime('%H:%M:%S')}] "
                f"dl={dl/1073741824:.2f} GiB (+resumed {res/1073741824:.2f} GiB) / {total_bytes/1073741824:.2f} GiB "
                f"({pct:.1f}%) | inst={inst_rate:.2f} MiB/s avg={avg_rate:.2f} MiB/s | ETA={eta_min:.1f} min",
                flush=True,
            )

    rep_thread = threading.Thread(target=reporter, daemon=True)
    rep_thread.start()

    small_jobs = []
    ms_large_jobs = []
    hf_large_jobs = []

    for repo_id, info in manifest.items():
        rev = info["revision"]
        dest_root = DEST_DIRS[repo_id]
        for f in info["files"]:
            rel = f["path"]
            sz = f["size"] or 0
            sha = f["sha256"]
            dst = dest_root / rel
            if sz < 4 * 1024 * 1024:
                small_jobs.append((repo_id, rev, rel, sz, sha, dst))
            elif ms_repo_for(repo_id, rel):
                ms_large_jobs.append((repo_id, rev, rel, sz, sha, dst))
            else:
                hf_large_jobs.append((repo_id, rev, rel, sz, sha, dst))

    print(
        f"Jobs: {len(small_jobs)} small, {len(ms_large_jobs)} MS-mirrored large, {len(hf_large_jobs)} HF-only large",
        flush=True,
    )

    # 1. Small metadata/config files first
    for repo_id, rev, rel, sz, sha, dst in small_jobs:
        download_small_file(url_cache, repo_id, rev, rel, sz, sha, dst)
        with stats_lock:
            global_stats["downloaded_bytes"] += sz

    # 2. Run MS-mirrored pipeline and HF-only pipeline concurrently!
    def run_ms_pipeline() -> None:
        for repo_id, rev, rel, sz, sha, dst in ms_large_jobs:
            download_large_file(
                url_cache, repo_id, rev, rel, sz, sha, dst,
                workers=8, prefer_ms=True, global_stats=global_stats, stats_lock=stats_lock
            )

    def run_hf_pipeline() -> None:
        for repo_id, rev, rel, sz, sha, dst in hf_large_jobs:
            download_large_file(
                url_cache, repo_id, rev, rel, sz, sha, dst,
                workers=8, prefer_ms=False, global_stats=global_stats, stats_lock=stats_lock
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pipelines:
        f1 = pipelines.submit(run_ms_pipeline)
        f2 = pipelines.submit(run_hf_pipeline)
        f1.result()
        f2.result()

    done_flag.set()
    dt = time.time() - t_boot
    print(f"=== ALL FILES DOWNLOADED AND SHA-256 VERIFIED IN {dt/60:.1f} MIN ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
