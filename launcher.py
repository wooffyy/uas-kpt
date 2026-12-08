import argparse
import csv
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from core import (
    embed,
    hashes_digest,
    list_docs,
    load_model,
    revise_copy,
    set_threads,
)
from master import Master, local_embedder
from replica import ReplicaClient
from store import QdrantStore

CSV_FIELDS = [
    "path_mode","workers","replica","k_rev","repeat","warmup","n_chunks","n_embedded",
    "n_skipped","startup_s","prep_s","embed_s","primary_s","replica_s","update_s",
    "e2e_s","requeued","state_hash",
]

def _flush_csv(out_csv, rows):
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

def _start_replica(port, store_path):
    shutil.rmtree(store_path, ignore_errors=True)
    proc = subprocess.Popen(
        [sys.executable, "replica.py", "--port", str(port), "--path", str(store_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return ReplicaClient("127.0.0.1", port, timeout=120.0, retries=80), proc

def _start_workers(n_workers, master_port, threads=1):
    procs = []
    for i in range(n_workers):
        p = subprocess.Popen(
            [
                sys.executable,
                "worker.py",
                "--port",
                str(master_port),
                "--threads",
                str(threads),
                "--worker-id",
                f"w-{i}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(p)
    return procs

def _stop_procs(procs):
    for p in procs:
        if p is not None and p.poll() is None:
            p.terminate()
    for p in procs:
        if p is not None:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

def _build_revision_set(all_files, k, seed, rev_tag, work_dir):
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    chosen = set(random.Random(seed).sample(all_files, min(k, len(all_files))))
    merged = []
    for p in all_files:
        if p in chosen:
            dst = work_dir / p.name
            revise_copy(p, dst, rev=rev_tag)
            merged.append(dst)
        else:
            merged.append(p)
    return merged

def run_benchmark(args):
    all_files = list_docs(args.docs)
    if not all_files:
        raise SystemExit(f"Tidak ada file .md ditemukan di {args.docs}")

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    work_root = Path("results/bench_v4_tmp")
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    rows = []
    ref_hashes = {}

    print("\n JALUR 1: Proses Single Warm (warm_single) ", flush=True)
    set_threads(None)
    t_load0 = time.perf_counter()
    model = load_model()
    embed(model, ["passage: pemanasan"])
    single_load_s = time.perf_counter() - t_load0
    print(f"Model siap di single process dalam {single_load_s:.2f}s", flush=True)

    p1_store_dir = work_root / "p1_primary"
    primary = QdrantStore(p1_store_dir)
    m_local = Master(port=args.port)
    m_local.update(all_files, primary, embedder=local_embedder(model))

    for k in args.k_list:
        for rep in range(0, args.repeats + 1):
            rev_tag = 1000 + rep * 100 + k
            paths = _build_revision_set(all_files, k, args.seed + rep, rev_tag, work_root / "rev_p1")
            res = m_local.update(paths, primary, embedder=local_embedder(model))
            st_hash = hashes_digest(primary.hashes())
            ref_hashes[(k, rep)] = st_hash
            update_s = res["t_prep_s"] + res["t_embed_s"] + res["t_primary_s"] + res["t_replica_s"]
            rows.append({
                "path_mode": "warm_single",
                "workers": 1,
                "replica": 0,
                "k_rev": k,
                "repeat": rep,
                "warmup": int(rep == 0),
                "n_chunks": res["n_chunks"],
                "n_embedded": res["n_embedded"],
                "n_skipped": res["n_skipped"],
                "startup_s": 0.0,
                "prep_s": round(res["t_prep_s"], 4),
                "embed_s": round(res["t_embed_s"], 4),
                "primary_s": round(res["t_primary_s"], 4),
                "replica_s": 0.0,
                "update_s": round(update_s, 4),
                "e2e_s": round(update_s, 4),
                "requeued": 0,
                "state_hash": st_hash,
            })
            tag = "warm-up" if rep == 0 else f"run {rep}"
            print(
                f"  [warm_single | k={k:2d} | {tag}] embed={res['n_embedded']:3d}/{res['n_chunks']} "
                f"update={update_s:.3f}s (embed_only={res['t_embed_s']:.3f}s) hash={st_hash}",
                flush=True,
            )
    primary.close()
    del model
    _flush_csv(out_csv, rows)

    for use_rep in (False, True):
        mode_name = "warm_pool_rep" if use_rep else "warm_pool_norep"
        print(f"\n JALUR 2: Pool Warm Worker ({mode_name}, W={args.workers}) ", flush=True)
        m = Master(port=args.port)
        m.start()
        t_st0 = time.perf_counter()
        w_procs = _start_workers(args.workers, args.port, threads=1)
        m.wait_workers(args.workers)
        pool_startup_s = time.perf_counter() - t_st0
        print(f"{args.workers} warm worker siap dalam {pool_startup_s:.2f}s", flush=True)

        p2_store_dir = work_root / f"p2_primary_{int(use_rep)}"
        primary = QdrantStore(p2_store_dir)
        replica, rep_proc = (
            _start_replica(args.replica_port, work_root / "p2_replica") if use_rep else (None, None)
        )

        try:
            m.update(all_files, primary, replica)
            for k in args.k_list:
                for rep in range(0, args.repeats + 1):
                    rev_tag = 1000 + rep * 100 + k
                    paths = _build_revision_set(
                        all_files, k, args.seed + rep, rev_tag, work_root / "rev_p2"
                    )
                    res = m.update(paths, primary, replica)
                    st_hash = hashes_digest(primary.hashes())
                    assert st_hash == ref_hashes[(k, rep)], (
                        f"Hash primer berbeda pada {mode_name} k={k} rep={rep}: "
                        f"{st_hash} != {ref_hashes[(k, rep)]}"
                    )
                    if replica is not None:
                        rep_hash = hashes_digest(replica.digest())
                        assert st_hash == rep_hash, f"Primer != Replika: {st_hash} != {rep_hash}"

                    update_s = res["t_prep_s"] + res["t_embed_s"] + res["t_primary_s"] + res["t_replica_s"]
                    rows.append({
                        "path_mode": mode_name,
                        "workers": args.workers,
                        "replica": int(use_rep),
                        "k_rev": k,
                        "repeat": rep,
                        "warmup": int(rep == 0),
                        "n_chunks": res["n_chunks"],
                        "n_embedded": res["n_embedded"],
                        "n_skipped": res["n_skipped"],
                        "startup_s": 0.0,
                        "prep_s": round(res["t_prep_s"], 4),
                        "embed_s": round(res["t_embed_s"], 4),
                        "primary_s": round(res["t_primary_s"], 4),
                        "replica_s": round(res["t_replica_s"], 4),
                        "update_s": round(update_s, 4),
                        "e2e_s": round(update_s, 4),
                        "requeued": res["requeued"],
                        "state_hash": st_hash,
                    })
                    tag = "warm-up" if rep == 0 else f"run {rep}"
                    print(
                        f"  [{mode_name} | k={k:2d} | {tag}] embed={res['n_embedded']:3d}/{res['n_chunks']} "
                        f"update={update_s:.3f}s (embed={res['t_embed_s']:.3f}s, rep={res['t_replica_s']:.3f}s) "
                        f"hash={st_hash}",
                        flush=True,
                    )
        finally:
            m.shutdown_workers()
            m.close()
            _stop_procs(w_procs)
            primary.close()
            if replica is not None:
                replica.shutdown()
                replica.close()
                _stop_procs([rep_proc])
        _flush_csv(out_csv, rows)

    print(f"\n JALUR 3: Pool Cold Worker (cold_pool_rep, W={args.workers}) ", flush=True)
    base_pri_dir = work_root / "base_cold_pri"
    base_rep_dir = work_root / "base_cold_rep"
    m_init = Master(port=args.port)
    m_init.start()
    w_init = _start_workers(args.workers, args.port, threads=1)
    m_init.wait_workers(args.workers)
    pri_init = QdrantStore(base_pri_dir)
    rep_init, rep_init_proc = _start_replica(args.replica_port, base_rep_dir)
    m_init.update(all_files, pri_init, rep_init)
    m_init.shutdown_workers()
    m_init.close()
    _stop_procs(w_init)
    pri_init.close()
    rep_init.shutdown()
    rep_init.close()
    _stop_procs([rep_init_proc])

    for k in args.k_list:
        for rep in range(0, args.repeats + 1):
            rev_tag = 1000 + rep * 100 + k
            paths = _build_revision_set(all_files, k, args.seed + rep, rev_tag, work_root / "rev_p3")

            run_pri_dir = work_root / "cold_pri"
            run_rep_dir = work_root / "cold_rep"
            shutil.rmtree(run_pri_dir, ignore_errors=True)
            shutil.rmtree(run_rep_dir, ignore_errors=True)
            shutil.copytree(base_pri_dir, run_pri_dir)
            shutil.copytree(base_rep_dir, run_rep_dir)

            m = Master(port=args.port)
            m.start()
            replica = None
            rep_proc = None
            w_procs = []
            try:
                t_st0 = time.perf_counter()
                rep_proc = subprocess.Popen(
                    [sys.executable, "replica.py", "--port", str(args.replica_port), "--path", str(run_rep_dir)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                w_procs = _start_workers(args.workers, args.port, threads=1)
                replica = ReplicaClient("127.0.0.1", args.replica_port, timeout=120.0, retries=80)
                m.wait_workers(args.workers)
                startup_s = time.perf_counter() - t_st0

                primary = QdrantStore(run_pri_dir)
                try:
                    res = m.update(paths, primary, replica)
                    st_hash = hashes_digest(primary.hashes())
                    rep_hash = hashes_digest(replica.digest())
                    assert st_hash == ref_hashes[(k, rep)] == rep_hash

                    update_s = res["t_prep_s"] + res["t_embed_s"] + res["t_primary_s"] + res["t_replica_s"]
                    e2e_s = startup_s + update_s
                    rows.append({
                        "path_mode": "cold_pool_rep",
                        "workers": args.workers,
                        "replica": 1,
                        "k_rev": k,
                        "repeat": rep,
                        "warmup": int(rep == 0),
                        "n_chunks": res["n_chunks"],
                        "n_embedded": res["n_embedded"],
                        "n_skipped": res["n_skipped"],
                        "startup_s": round(startup_s, 4),
                        "prep_s": round(res["t_prep_s"], 4),
                        "embed_s": round(res["t_embed_s"], 4),
                        "primary_s": round(res["t_primary_s"], 4),
                        "replica_s": round(res["t_replica_s"], 4),
                        "update_s": round(update_s, 4),
                        "e2e_s": round(e2e_s, 4),
                        "requeued": res["requeued"],
                        "state_hash": st_hash,
                    })
                    tag = "warm-up" if rep == 0 else f"run {rep}"
                    print(
                        f"  [cold_pool_rep | k={k:2d} | {tag}] startup={startup_s:.2f}s "
                        f"update={update_s:.3f}s e2e={e2e_s:.2f}s hash={st_hash}",
                        flush=True,
                    )
                finally:
                    primary.close()
            finally:
                m.shutdown_workers()
                m.close()
                _stop_procs(w_procs)
                if replica is not None:
                    replica.shutdown()
                    replica.close()
                if rep_proc is not None:
                    _stop_procs([rep_proc])
        _flush_csv(out_csv, rows)

    print(f"\n[Selesai] hasil disimpan ke {out_csv}\n", flush=True)
    _print_summary(rows, args.k_list)

def _print_summary(rows, k_list):
    valid = [r for r in rows if r["warmup"] == 0]
    modes = ["warm_single", "warm_pool_norep", "warm_pool_rep", "cold_pool_rep"]
    print("RATA-RATA E2E (detik, tanpa warm-up):")
    header = f"{'k':>4} | " + " | ".join(f"{m:>18}" for m in modes)
    print(header)
    print("-" * len(header))
    for k in k_list:
        vals = []
        for m in modes:
            sub = [r["e2e_s"] for r in valid if r["k_rev"] == k and r["path_mode"] == m]
            if sub:
                mean = statistics.mean(sub)
                sd = statistics.stdev(sub) if len(sub) > 1 else 0.0
                vals.append(f"{mean:6.2f} +/- {sd:4.2f}s")
            else:
                vals.append(f"{'-':>18}")
        print(f"{k:4d} | " + " | ".join(vals))

def run_fault_tests(args):
    all_files = list_docs(args.docs)
    fault_dir = Path("results/fault_test")
    shutil.rmtree(fault_dir, ignore_errors=True)
    fault_dir.mkdir(parents=True, exist_ok=True)

    print("\n UJI KETAHANAN 1: Worker Mati di Tengah Eksekusi ", flush=True)
    m_base = Master(port=args.port)
    m_base.start()
    w_base = _start_workers(args.workers, args.port, threads=1)
    m_base.wait_workers(args.workers)
    pri_base = QdrantStore(fault_dir / "base_pri")
    rep_base, rep_base_proc = _start_replica(args.replica_port, fault_dir / "base_rep")
    t0 = time.perf_counter()
    res_base = m_base.update(all_files, pri_base, rep_base)
    t_normal = time.perf_counter() - t0
    hash_base = hashes_digest(pri_base.hashes())
    print(
        f"[Normal | {args.workers} worker] selesai dalam {t_normal:.2f}s | "
        f"chunk={res_base['n_chunks']} | diulang={res_base['requeued']} | hash={hash_base}",
        flush=True,
    )
    m_base.shutdown_workers()
    m_base.close()
    _stop_procs(w_base)
    pri_base.close()
    rep_base.shutdown()
    rep_base.close()
    _stop_procs([rep_base_proc])

    m_fail = Master(port=args.port)
    m_fail.start()
    w_fail = _start_workers(args.workers, args.port, threads=1)
    m_fail.wait_workers(args.workers)
    pri_fail = QdrantStore(fault_dir / "fail_pri")
    rep_fail, rep_fail_proc = _start_replica(args.replica_port, fault_dir / "fail_rep")

    result_box = {}

    def _run_update():
        result_box["res"] = m_fail.update(all_files, pri_fail, rep_fail)

    t_start = time.perf_counter()
    th = threading.Thread(target=_run_update)
    th.start()
    time.sleep(2.5)
    print(">> FAILURE INJECTION: Mematikan paksa worker-0 di tengah proses...", flush=True)
    w_fail[0].kill()
    w_fail[0].wait()
    th.join()
    t_fault = time.perf_counter() - t_start

    res_f = result_box["res"]
    hash_pri = hashes_digest(pri_fail.hashes())
    hash_rep = hashes_digest(rep_fail.digest())
    print(
        f"[Fault  | {args.workers}-> {args.workers - 1} worker] selesai dalam {t_fault:.2f}s "
        f"(+{t_fault - t_normal:.2f}s vs normal) | chunk={res_f['n_chunks']} | "
        f"tugas diulang={res_f['requeued']} | hash_primer={hash_pri} | hash_replika={hash_rep}",
        flush=True,
    )
    assert hash_pri == hash_base == hash_rep, "Konsistensi index gagal setelah worker mati!"
    print("VERIFIKASI 1 LOLOS: Seluruh tugas berhasil dialihkan dan hash indeks 100% identik.\n", flush=True)

    print(" UJI KETAHANAN 2: Node Primer Mati & Failover Baca ke Replika ", flush=True)
    set_threads(1)
    model = load_model()
    qvec = embed(model, ["query: prosedur pengukuran brix dan pengendalian mutu air proses"])[0]
    hits_primary = pri_fail.search(qvec, k=3)
    print(f"Hasil query saat Primer AKTIF  : {hits_primary}", flush=True)

    print(">> FAILURE INJECTION: Menutup/mematikan Node Primer...", flush=True)
    pri_fail.close()
    del pri_fail

    hits_replica = rep_fail.search(qvec, k=3)
    print(f"Hasil query dari Node REPLIKA : {hits_replica}", flush=True)
    assert [h[0] for h in hits_primary] == [h[0] for h in hits_replica], "Hasil query replika berbeda!"
    print(
        f"VERIFIKASI 2 LOLOS: Layanan baca tetap berjalan dari replika ({rep_fail.count()} titik) "
        f"dengan hasil top-3 identik.",
        flush=True,
    )

    m_fail.shutdown_workers()
    m_fail.close()
    _stop_procs(w_fail[1:])
    rep_fail.shutdown()
    rep_fail.close()
    _stop_procs([rep_fail_proc])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "fault"], required=True)
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k-list", type=int, nargs="+", default=[1, 2, 4, 8, 16, 36])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--replica-port", type=int, default=5556)
    ap.add_argument("--out", default="results/v4_dist.csv")
    a = ap.parse_args()

    if a.mode == "bench":
        run_benchmark(a)
    else:
        run_fault_tests(a)

if __name__ == "__main__":
    main()