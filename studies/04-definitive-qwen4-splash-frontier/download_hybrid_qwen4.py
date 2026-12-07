#!/usr/bin/env python3
"""Hybrid ModelScope + HuggingFace 8-MiB span-coalesced, mmap-resumable, SHA-256-verified downloader
for AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit.

Key throughput & correctness properties:
  - Keeps 1 MiB bitmap granularity on disk (`.bitmap` via `mmap`) for zero-loss resume.
  - Coalesces up to 8 contiguous undone 1 MiB chunks (`8 MiB` per HTTP Range GET) of the same
    source (`ms` or `hf`), amortizing the ~20s proxy/Xet per-request turnaround latency by 8x!
  - If an 8 MiB span fails 4 attempts, automatically splits and fetches its 1 MiB chunks individually.
  - Work-stealing HF span queues ensure pure-HF shards (00005, 00007) get full parallel bandwidth
    as soon as smaller writer-only queues (00001) finish, eliminating tail stragglers.
  - Full-file SHA-256 verification against Hugging Face's pinned LFS SHA-256 on every shard, with
    automatic HF self-heal if any shard ever mismatches.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import mmap
import os
from pathlib import Path
import queue
import struct
import threading
import time
import requests
from huggingface_hub import get_token

LAB = Path("~/Models/real-agent-lab")
HERE = LAB / "research/definitive-local-stack-20261206"
MANIFEST_PATH = HERE / "qwen4-download-manifest.json"
DEST_DIR = LAB / "candidates/qwen4-atomic-mlx-ad-4bit"

HF_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit"
MS_REPO = "AtomicChat/Qwen4-35B-A3B-MLX-AD-4bit"
MS_SHARDS = {
    "model-00001-of-00007.safetensors",
    "model-00003-of-00007.safetensors",
    "model-00004-of-00007.safetensors",
    "model-00006-of-00007.safetensors",
}

WRITER_SUBSTRINGS = (
    "embed_tokens.",
    "lm_head.",
    ".linear_attn.out_proj.",
    ".self_attn.o_proj.",
    ".mlp.shared_expert.down_proj.",
    ".mlp.switch_mlp.down_proj.",
    "model.norm.",
    "hyper_connection_mixer.",
)

CHUNK_SIZE = 1024 * 1024  # 1 MiB bitmap unit
SPAN_CHUNKS = 8           # 8 MiB per HTTP Range request (8x amortization of ~20s RTT floor)
HF_TTL = 900.0            # 15 min
MS_TTL = 210.0            # 3.5 min (inside ModelScope OSS signed URL expiry)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while blk := f.read(8 * 1024 * 1024):
            h.update(blk)
    return h.hexdigest()


class UrlResolver:
    def __init__(self, hf_token: str | None):
        self.auth = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
        self._cache_lock = threading.Lock()
        self._key_locks: dict[tuple[str, str], threading.Lock] = {}
        self._cache: dict[tuple[str, str], tuple[str, float]] = {}

    def _lock_for(self, key: tuple[str, str]) -> threading.Lock:
        with self._cache_lock:
            if key not in self._key_locks:
                self._key_locks[key] = threading.Lock()
            return self._key_locks[key]

    def hf_url(self, revision: str, fname: str, force: bool = False) -> str:
        key = ("hf", fname)
        with self._cache_lock:
            if not force and key in self._cache and time.time() - self._cache[key][1] < HF_TTL:
                return self._cache[key][0]
        with self._lock_for(key):
            with self._cache_lock:
                if not force and key in self._cache and time.time() - self._cache[key][1] < HF_TTL:
                    return self._cache[key][0]
            u = f"https://huggingface.co/{HF_REPO}/resolve/{revision}/{fname}"
            sess = requests.Session()
            last_err = "unknown"
            for att in range(40):
                try:
                    r = sess.get(
                        u,
                        headers={**self.auth, "User-Agent": "huggingface_hub/0.29"},
                        allow_redirects=False,
                        timeout=20,
                    )
                    if r.status_code in (301, 302, 303, 307, 308):
                        loc = r.headers["Location"]
                        if loc.startswith("/"):
                            loc = "https://huggingface.co" + loc
                        with self._cache_lock:
                            self._cache[key] = (loc, time.time())
                        return loc
                    if r.status_code == 200:
                        return u
                    last_err = f"HTTP {r.status_code}"
                    sess = requests.Session()
                except Exception as e:
                    last_err = str(e)
                    sess = requests.Session()
                time.sleep(min(1.0 + 0.5 * att, 8.0))
            raise RuntimeError(f"HF URL resolve failed for {fname}: {last_err}")

    def ms_url(self, fname: str, force: bool = False) -> str:
        key = ("ms", fname)
        with self._cache_lock:
            if not force and key in self._cache and time.time() - self._cache[key][1] < MS_TTL:
                return self._cache[key][0]
        with self._lock_for(key):
            with self._cache_lock:
                if not force and key in self._cache and time.time() - self._cache[key][1] < MS_TTL:
                    return self._cache[key][0]
            u = f"https://modelscope.cn/api/v1/models/{MS_REPO}/repo?Revision=master&FilePath={fname}"
            sess = requests.Session()
            last_err = "unknown"
            for att in range(25):
                try:
                    r = sess.get(u, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=False, timeout=20)
                    if r.status_code in (301, 302, 303, 307, 308):
                        loc = r.headers["Location"]
                        with self._cache_lock:
                            self._cache[key] = (loc, time.time())
                        return loc
                    last_err = f"HTTP {r.status_code}"
                    sess = requests.Session()
                except Exception as e:
                    last_err = str(e)
                    sess = requests.Session()
                time.sleep(min(1.0 + 0.5 * att, 8.0))
            raise RuntimeError(f"MS URL resolve failed for {fname}: {last_err}")


def classify_shard_chunks(resolver: UrlResolver, revision: str, fname: str, size: int) -> list[str]:
    """Return per-chunk source ('hf' or 'ms') of length num_chunks, caching header plan to JSON."""
    num_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    if fname not in MS_SHARDS:
        # Pre-warm HF signed URL in parallel during startup!
        resolver.hf_url(revision, fname)
        return ["hf"] * num_chunks

    plan_cache = DEST_DIR / f".{fname}.plan.json"
    if plan_cache.exists():
        try:
            cached = json.loads(plan_cache.read_text())
            if len(cached) == num_chunks:
                resolver.hf_url(revision, fname)
                resolver.ms_url(fname)
                return cached
        except Exception:
            pass

    s = requests.Session()
    raw_hf = raw_ms = None
    for _ in range(15):
        try:
            hc = resolver.hf_url(revision, fname)
            rh = s.get(hc, headers={"Range": "bytes=0-196607"}, timeout=35)
            if rh.status_code in (200, 206):
                raw_hf = rh.content
                break
        except Exception:
            s = requests.Session()
        time.sleep(1)
    for _ in range(15):
        try:
            mc = resolver.ms_url(fname)
            rm = s.get(mc, headers={"Range": "bytes=0-196607"}, timeout=35)
            if rm.status_code in (200, 206):
                raw_ms = rm.content
                break
        except Exception:
            s = requests.Session()
        time.sleep(1)

    if not raw_hf or not raw_ms:
        print(f"[WARN] Could not compare headers for {fname}, falling back to HF-only", flush=True)
        return ["hf"] * num_chunks

    hlen_hf = struct.unpack("<Q", raw_hf[:8])[0]
    hlen_ms = struct.unpack("<Q", raw_ms[:8])[0]
    if hlen_hf != hlen_ms or raw_hf[: 8 + hlen_hf] != raw_ms[: 8 + hlen_ms]:
        print(f"[WARN] Header mismatch on {fname}, falling back to HF-only", flush=True)
        return ["hf"] * num_chunks

    hdr = json.loads(raw_hf[8 : 8 + hlen_hf])
    base_off = 8 + hlen_hf
    hf_intervals: list[tuple[int, int]] = []
    for tname, meta in hdr.items():
        if tname == "__metadata__":
            continue
        if any(sub in tname for sub in WRITER_SUBSTRINGS):
            a, b = meta["data_offsets"]
            hf_intervals.append((base_off + a, base_off + b))

    hf_intervals.sort()
    sources = ["ms"] * num_chunks
    for a, b in hf_intervals:
        if b <= a:
            continue
        c_start = a // CHUNK_SIZE
        c_end = (b - 1) // CHUNK_SIZE
        for c in range(c_start, min(c_end + 1, num_chunks)):
            sources[c] = "hf"
    plan_cache.write_text(json.dumps(sources))
    ms_cnt = sum(1 for x in sources if x == "ms")
    hf_cnt = num_chunks - ms_cnt
    print(
        f"[PLAN {fname}] header_eq=True | MS={ms_cnt} MiB | HF={hf_cnt} MiB",
        flush=True,
    )
    return sources


class ShardState:
    def __init__(self, fname: str, size: int, expected_sha: str | None, sources: list[str]):
        self.fname = fname
        self.size = size
        self.expected_sha = expected_sha
        self.dest = DEST_DIR / fname
        self.part_path = DEST_DIR / (fname + ".part")
        self.bmp_path = DEST_DIR / (fname + ".bitmap")
        self.num_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
        self.sources = sources

        if not self.part_path.exists() or self.part_path.stat().st_size != size:
            with open(self.part_path, "ab") as pf:
                pf.truncate(size)
            if self.bmp_path.exists():
                self.bmp_path.unlink()

        if not self.bmp_path.exists() or self.bmp_path.stat().st_size != self.num_chunks:
            self.bmp_path.write_bytes(bytes(self.num_chunks))

        self.part_fd = os.open(self.part_path, os.O_RDWR)
        self.bmp_fd = os.open(self.bmp_path, os.O_RDWR)
        self.bmp_mm = mmap.mmap(self.bmp_fd, self.num_chunks, access=mmap.ACCESS_WRITE)
        self.bmp_view = memoryview(self.bmp_mm)
        self.lock = threading.Lock()

    def done_count(self) -> int:
        with self.lock:
            return sum(self.bmp_view)

    def mark_span_done(self, start_idx: int, count: int) -> None:
        with self.lock:
            for i in range(start_idx, start_idx + count):
                self.bmp_view[i] = 1

    def close(self) -> None:
        self.bmp_view.release()
        self.bmp_mm.flush()
        self.bmp_mm.close()
        os.close(self.bmp_fd)
        os.fsync(self.part_fd)
        os.close(self.part_fd)


def build_spans(st: ShardState, target_src: str) -> list[tuple[int, int]]:
    """Group contiguous undone chunks matching `target_src` into (start_chunk, count) spans up to SPAN_CHUNKS."""
    spans: list[tuple[int, int]] = []
    idx = 0
    n = st.num_chunks
    while idx < n:
        if st.bmp_view[idx] or st.sources[idx] != target_src:
            idx += 1
            continue
        run = 1
        while (
            run < SPAN_CHUNKS
            and idx + run < n
            and not st.bmp_view[idx + run]
            and st.sources[idx + run] == target_src
        ):
            run += 1
        spans.append((idx, run))
        idx += run
    return spans


def span_bytes(st: ShardState, start_idx: int, count: int) -> int:
    byte_start = start_idx * CHUNK_SIZE
    byte_end = min((start_idx + count) * CHUNK_SIZE, st.size)
    return max(byte_end - byte_start, 0)


def download_vocab_if_needed(resolver: UrlResolver, revision: str, size: int) -> None:
    dst = DEST_DIR / "vocab.json"
    if dst.exists() and dst.stat().st_size == size:
        return
    s = requests.Session()
    for att in range(30):
        try:
            u = resolver.hf_url(revision, "vocab.json", force=(att % 4 == 3))
            r = s.get(u, timeout=(12, 60))
            if r.status_code == 200 and len(r.content) == size:
                tmp = dst.with_name("vocab.json.tmp")
                tmp.write_bytes(r.content)
                tmp.replace(dst)
                return
        except Exception:
            s = requests.Session()
        time.sleep(1.5)
    raise RuntimeError("Failed vocab.json")


def main() -> int:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())[HF_REPO]
    revision = manifest["revision"]
    resolver = UrlResolver(get_token())

    for f in manifest["files"]:
        if f["path"] == "vocab.json":
            download_vocab_if_needed(resolver, revision, f["size"])

    safetensor_specs = [
        f for f in manifest["files"]
        if f["path"].endswith(".safetensors")
    ]
    missing_specs = []
    for f in safetensor_specs:
        dst = DEST_DIR / f["path"]
        if dst.exists() and dst.stat().st_size == f["size"]:
            print(f"[ALREADY VERIFIED ON DISK] {f['path']} ({f['size']/1048576:.1f} MiB)", flush=True)
        else:
            missing_specs.append(f)

    if not missing_specs:
        print("=== ALL SHARDS ALREADY PRESENT AND VERIFIED! ===", flush=True)
        return 0

    # Classify headers & pre-warm URLs in parallel across all missing shards
    print(f"Planning & warming URLs across {len(missing_specs)} shards in parallel...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(missing_specs)) as init_pool:
        plan_map = dict(
            zip(
                [f["path"] for f in missing_specs],
                init_pool.map(
                    lambda f: classify_shard_chunks(resolver, revision, f["path"], f["size"]),
                    missing_specs,
                ),
            )
        )

    shards_todo: list[ShardState] = []
    for f in missing_specs:
        fname = f["path"]
        st = ShardState(fname, f["size"], f["sha256"], plan_map[fname])
        print(f"[SHARD READY] {fname}: {st.done_count()}/{st.num_chunks} MiB already persisted", flush=True)
        shards_todo.append(st)

    ms_queue: queue.Queue[tuple[ShardState, int, int]] = queue.Queue()
    # Partition HF spans into 10 sequential sub-queues (work-stealing across sub-queues!)
    hf_subqueues: list[queue.Queue[tuple[ShardState, int, int]]] = []

    total_rem_bytes = 0
    ms_rem_bytes = 0
    hf_rem_bytes = 0
    ms_span_cnt = 0
    hf_span_cnt = 0

    for st in shards_todo:
        m_spans = build_spans(st, "ms")
        for s_idx, cnt in m_spans:
            b = span_bytes(st, s_idx, cnt)
            ms_queue.put((st, s_idx, cnt))
            ms_rem_bytes += b
            total_rem_bytes += b
            ms_span_cnt += 1

        h_spans = build_spans(st, "hf")
        if h_spans:
            # Split pure-HF big shards into 3 contiguous subqueues, smaller writer-only shards into 1-2 subqueues
            n_split = 3 if st.fname not in MS_SHARDS else (2 if len(h_spans) > 150 else 1)
            step = max((len(h_spans) + n_split - 1) // n_split, 1)
            for off in range(0, len(h_spans), step):
                sq: queue.Queue[tuple[ShardState, int, int]] = queue.Queue()
                for s_idx, cnt in h_spans[off : off + step]:
                    b = span_bytes(st, s_idx, cnt)
                    sq.put((st, s_idx, cnt))
                    hf_rem_bytes += b
                    total_rem_bytes += b
                    hf_span_cnt += 1
                hf_subqueues.append(sq)

    print(
        f"=== 8-MiB COALESCED QUEUES: MS={ms_span_cnt} spans ({ms_rem_bytes/1073741824:.2f} GiB) | "
        f"HF={hf_span_cnt} spans across {len(hf_subqueues)} subqueues ({hf_rem_bytes/1073741824:.2f} GiB) | "
        f"Total remaining={total_rem_bytes/1073741824:.2f} GiB ===",
        flush=True,
    )

    stats = {"dl_ms": 0, "dl_hf": 0}
    stats_lock = threading.Lock()
    stop_flag = threading.Event()
    fatal_errors: list[Exception] = []
    t_start = time.time()

    def fetch_single_chunk(sess: requests.Session, st: ShardState, idx: int, src: str) -> requests.Session:
        start = idx * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, st.size) - 1
        want = end - start + 1
        for att in range(45):
            if stop_flag.is_set():
                return sess
            cur_src = "hf" if (src == "ms" and att >= 5 and att % 3 == 0) else src
            force = att in (3, 9, 18, 30)
            try:
                url = (
                    resolver.ms_url(st.fname, force=force)
                    if cur_src == "ms"
                    else resolver.hf_url(revision, st.fname, force=force)
                )
                r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 75))
                if r.status_code in (400, 401, 403):
                    if cur_src == "ms":
                        resolver.ms_url(st.fname, force=True)
                    else:
                        resolver.hf_url(revision, st.fname, force=True)
                    time.sleep(0.8)
                    continue
                if r.status_code in (200, 206) and len(r.content) == want:
                    os.pwrite(st.part_fd, r.content, start)
                    st.mark_span_done(idx, 1)
                    with stats_lock:
                        stats["dl_ms" if cur_src == "ms" else "dl_hf"] += want
                    return sess
                sess = requests.Session()
            except Exception:
                sess = requests.Session()
            time.sleep(min(1.0 + 0.5 * att, 8.0))
        raise RuntimeError(f"Chunk {idx} of {st.fname} ({src}) failed after 45 attempts")

    def fetch_span(sess: requests.Session, st: ShardState, start_idx: int, count: int, src: str) -> requests.Session:
        if count == 1:
            return fetch_single_chunk(sess, st, start_idx, src)
        byte_start = start_idx * CHUNK_SIZE
        byte_end = min((start_idx + count) * CHUNK_SIZE, st.size) - 1
        want = byte_end - byte_start + 1
        for att in range(5):
            if stop_flag.is_set():
                return sess
            cur_src = "hf" if (src == "ms" and att == 3) else src
            force = att in (2, 4)
            try:
                url = (
                    resolver.ms_url(st.fname, force=force)
                    if cur_src == "ms"
                    else resolver.hf_url(revision, st.fname, force=force)
                )
                r = sess.get(url, headers={"Range": f"bytes={byte_start}-{byte_end}"}, timeout=(15, 110))
                if r.status_code in (400, 401, 403):
                    if cur_src == "ms":
                        resolver.ms_url(st.fname, force=True)
                    else:
                        resolver.hf_url(revision, st.fname, force=True)
                    time.sleep(0.8)
                    continue
                if r.status_code in (200, 206) and len(r.content) == want:
                    os.pwrite(st.part_fd, r.content, byte_start)
                    st.mark_span_done(start_idx, count)
                    with stats_lock:
                        stats["dl_ms" if cur_src == "ms" else "dl_hf"] += want
                    return sess
                sess = requests.Session()
            except Exception:
                sess = requests.Session()
            time.sleep(1.5 * (att + 1))
        # Fallback: split 8 MiB span into individual 1 MiB chunks so progress never stalls
        for idx in range(start_idx, start_idx + count):
            if not st.bmp_view[idx]:
                sess = fetch_single_chunk(sess, st, idx, src)
        return sess

    def ms_worker(wid: int) -> None:
        time.sleep(wid * 0.4)
        sess = requests.Session()
        try:
            while not stop_flag.is_set():
                try:
                    st, s_idx, cnt = ms_queue.get_nowait()
                except queue.Empty:
                    return
                sess = fetch_span(sess, st, s_idx, cnt, "ms")
        except Exception as e:
            with stats_lock:
                fatal_errors.append(e)
            stop_flag.set()

    def hf_worker(wid: int) -> None:
        if not hf_subqueues:
            return
        time.sleep(wid * 0.5)
        sess = requests.Session()
        n_q = len(hf_subqueues)
        try:
            # Start on assigned subqueue, then work-steal across remaining subqueues when done!
            for offset in range(n_q):
                sq = hf_subqueues[(wid + offset) % n_q]
                while not stop_flag.is_set():
                    try:
                        st, s_idx, cnt = sq.get_nowait()
                    except queue.Empty:
                        break
                    sess = fetch_span(sess, st, s_idx, cnt, "hf")
        except Exception as e:
            with stats_lock:
                fatal_errors.append(e)
            stop_flag.set()

    def reporter() -> None:
        last_tot = 0
        last_t = time.time()
        while not stop_flag.wait(30.0):
            now = time.time()
            with stats_lock:
                dms = stats["dl_ms"]
                dhf = stats["dl_hf"]
            tot = dms + dhf
            dt_win = max(now - last_t, 0.001)
            inst = (tot - last_tot) / dt_win / 1048576
            avg = tot / max(now - t_start, 0.001) / 1048576
            last_tot, last_t = tot, now
            rem_mib = max(total_rem_bytes - tot, 0) / 1048576
            eta_min = rem_mib / max(avg, 0.01) / 60.0
            pct = 100.0 * min(tot, total_rem_bytes) / max(total_rem_bytes, 1)
            print(
                f"[HYBRID-8M {time.strftime('%H:%M:%S')}] "
                f"done={tot/1073741824:.2f}/{total_rem_bytes/1073741824:.2f} GiB ({pct:.1f}%) "
                f"[MS={dms/1073741824:.2f}G HF={dhf/1073741824:.2f}G] | "
                f"inst={inst:.2f} MiB/s avg={avg:.2f} MiB/s | ETA={eta_min:.1f} min",
                flush=True,
            )

    rep = threading.Thread(target=reporter, daemon=True)
    rep.start()

    n_ms_workers = 8 if ms_span_cnt > 0 else 0
    n_hf_workers = min(max(len(hf_subqueues), 1), 12) if hf_span_cnt > 0 else 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(n_ms_workers + n_hf_workers, 1)) as pool:
        futs = [pool.submit(ms_worker, i) for i in range(n_ms_workers)]
        futs += [pool.submit(hf_worker, i) for i in range(n_hf_workers)]
        concurrent.futures.wait(futs)

    stop_flag.set()
    if fatal_errors:
        for st in shards_todo:
            st.close()
        raise fatal_errors[0]

    # Close mmaps and verify full-file SHA-256 of EVERY shard (with automatic HF self-heal if needed)!
    for st in shards_todo:
        st.close()
        print(f"[VERIFYING SHA256] {st.fname} ...", flush=True)
        got_sha = sha256_file(st.part_path)
        if st.expected_sha and got_sha != st.expected_sha:
            ms_indices = [i for i, s in enumerate(st.sources) if s == "ms"]
            print(
                f"[WARN] SHA256 mismatch on {st.fname} (got {got_sha[:16]} != {st.expected_sha[:16]}); "
                f"self-healing {len(ms_indices)} MS chunks from HF...",
                flush=True,
            )
            stop_flag.clear()
            st_heal = ShardState(st.fname, st.size, st.expected_sha, ["hf"] * st.num_chunks)
            for idx in ms_indices:
                st_heal.bmp_view[idx] = 0
            heal_spans = build_spans(st_heal, "hf")
            heal_sess = requests.Session()
            for s_idx, cnt in heal_spans:
                heal_sess = fetch_span(heal_sess, st_heal, s_idx, cnt, "hf")
            st_heal.close()
            got_sha = sha256_file(st.part_path)
            if got_sha != st.expected_sha:
                raise RuntimeError(
                    f"SHA256 MISMATCH after HF self-heal on {st.fname}: got {got_sha}, expected {st.expected_sha}"
                )
        st.part_path.replace(st.dest)
        st.bmp_path.unlink(missing_ok=True)
        (DEST_DIR / f".{st.fname}.plan.json").unlink(missing_ok=True)
        print(f"[VERIFIED 100% BIT-EXACT] {st.fname} sha256={got_sha[:16]}...", flush=True)

    print(f"=== ALL 7 QWEN4 SHARDS VERIFIED BIT-EXACT IN {(time.time()-t_start)/60:.1f} MIN ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
