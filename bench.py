import argparse
import csv
import hashlib
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from core import chunk_sop, list_docs, load_model, parse_header, set_threads
from multiproc import run_multiproc
from sequential import run_sequential

FIELDS = [
    "timestamp", "mode", "workers", "threads", "task_size", "run", "warmup",
    "n_files", "n_tasks", "n_chunks", "n_unique_ids", "n_failed",
    "startup_s", "chunk_s", "embed_s", "compute_s", "e2e_s",
    "busy_max_s", "busy_mean_s", "cps", "ids_hash",
]

def ids_hash(ids):
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()[:12]

def profile(files, model):
    texts, parsed = [], 0
    for p in files:
        try:
            meta, body = parse_header(p.read_text(encoding="utf-8"))
            texts.extend(c["embed_text"] for c in chunk_sop(meta, body))
            parsed += 1
        except Exception as e:
            print(f"  lewati {p.name}: {e!r}")
    lens = sorted(len(x) for x in model.tokenizer(texts)["input_ids"])
    limit = model.max_seq_length
    over = sum(1 for n in lens if n > limit)
    print(f"file: {len(files)} (terbaca {parsed}) | chunk: {len(lens)} | chunk/file terbaca: {len(lens) / max(parsed, 1):.1f}")
    print(f"token per chunk: min={lens[0]} median={statistics.median(lens):.0f} max={lens[-1]}")
    print(f"batas model (max_seq_length) = {limit}; chunk melewati batas: {over} ({100 * over / len(lens):.1f}%)")

def check_schema(out):
    if out.exists():
        header = out.open(encoding="utf-8").readline().strip().split(",")
        if header != FIELDS:
            raise SystemExit(f"Skema {out} beda dari versi ini")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs_corpus")
    ap.add_argument("--mode", choices=["sequential", "multiproc"], default="sequential")
    ap.add_argument("--workers", type=int, default=2, help="jumlah proses (mode multiproc)")
    ap.add_argument("--threads", default=None,
                    help="thread per proses: 'default' atau angka. Bawaan: sequential=default, multiproc=1")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--task-size", type=int, default=1, help="jumlah file per tugas")
    ap.add_argument("--out", default="results/v2.csv")
    ap.add_argument("--profile", action="store_true", help="hanya profil panjang token")
    ap.add_argument("--n-files", type=int, default=None)
    args = ap.parse_args()

    files = list_docs(args.docs)
    files = files[:args.n_files] if args.n_files else files
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except ImportError:
        physical = "n/a (pip install psutil)"
    print(f"CPU logis={os.cpu_count()} fisik={physical}")

    if args.profile:
        set_threads(None)
        profile(files, load_model())
        return

    out = Path(args.out)
    check_schema(out)

    thr_arg = args.threads or ("1" if args.mode == "multiproc" else "default")
    threads = None if thr_arg == "default" else int(thr_arg)

    model, load_s = None, 0.0
    if args.mode == "sequential":
        workers = 1
        active = set_threads(threads)
        t = time.perf_counter()
        model = load_model()
        load_s = time.perf_counter() - t
        print(f"sequential | thread aktif={active} | load model: {load_s:.2f}s")
    else:
        workers = args.workers
        active = threads if threads is not None else "default"
        print(f"multiproc | {workers} worker | thread per worker={active}")

    rows = []
    for run in range(args.repeats + 1):
        if args.mode == "sequential":
            r = run_sequential(files, model, args.task_size)
            r["startup_s"] = load_s
        else:
            r = run_multiproc(files, args.task_size, workers, threads, model_factory=load_model)

        n_chunks = len(r["ids"])
        rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": args.mode, "workers": workers, "threads": active,
            "task_size": args.task_size, "run": run, "warmup": int(run == 0),
            "n_files": r["n_files"], "n_tasks": r["n_tasks"], "n_chunks": n_chunks,
            "n_unique_ids": len(set(r["ids"])), "n_failed": len(r["failed"]),
            "startup_s": round(r["startup_s"], 3), "chunk_s": round(r["chunk_s"], 3),
            "embed_s": round(r["embed_s"], 3), "compute_s": round(r["compute_s"], 3),
            "e2e_s": round(r["startup_s"] + r["compute_s"], 3),
            "busy_max_s": round(r["busy_max_s"], 3), "busy_mean_s": round(r["busy_mean_s"], 3),
            "cps": round(n_chunks / r["compute_s"], 2) if r["compute_s"] > 0 else 0.0,
            "ids_hash": ids_hash(r["ids"]),
        })
        tag = "warm-up" if run == 0 else f"run {run}"
        x = rows[-1]
        print(f"[{tag}] {n_chunks} chunk | startup={x['startup_s']}s compute={x['compute_s']}s "
              f"e2e={x['e2e_s']}s | {x['cps']} chunk/s")
        for path, err in r["failed"]:
            print(f"  GAGAL {path}: {err}")

    out.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            w.writeheader()
        w.writerows(rows)

    timed = [x for x in rows if not x["warmup"]]
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
    ms = lambda key: (statistics.mean(x[key] for x in timed), sd([x[key] for x in timed]))
    print(f"\nringkasan ({len(timed)} run, mode={args.mode}, workers={workers}, "
          f"threads={active}, task_size={args.task_size}):")
    for label, key in (("startup_s", "startup_s"), ("compute_s", "compute_s"),
                       ("e2e_s", "e2e_s"), ("chunk/s", "cps")):
        m, s = ms(key)
        print(f"  {label:9}: {m:.2f} +/- {s:.2f}")
    imb = [x["busy_max_s"] / x["busy_mean_s"] for x in timed if x["busy_mean_s"] > 0]
    if imb:
        print(f"  beban imbalance (busy_max/busy_mean; 1.00 = merata): {statistics.mean(imb):.2f}")
    if len({x["ids_hash"] for x in rows}) != 1:
        print("  WARNING ID beda antar run")
    if any(x["n_unique_ids"] != x["n_chunks"] for x in rows):
        print("  WARNING ada ID ganda")
    if any(x["n_failed"] for x in rows):
        print("  WARNING ada file yang gagal diproses.")

if __name__ == "__main__":
    main()