import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

def mean_std(vals):
    if not vals:
        return 0.0, 0.0
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/v4_dist.csv")
    ap.add_argument("--fig", default="results/grafik_v4_incremental.png")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise SystemExit("File CSV kosong.")

    by_kr = defaultdict(dict)
    for r in rows:
        by_kr[(int(r["k_rev"]), int(r["repeat"]))][r["path_mode"]] = r["state_hash"]

    mismatches = []
    for (k, rep), mode_hashes in sorted(by_kr.items()):
        if len(set(mode_hashes.values())) > 1:
            mismatches.append((k, rep, mode_hashes))

    print(" 1. VERIFIKASI KONSISTENSI INDEX (SHA-256) ")
    if not mismatches:
        print(f"LOLOS: Seluruh {len(by_kr)} kombinasi (k, repeat) memiliki state_hash 100% identik di semua mode.\n")
    else:
        print(f"PERINGATAN: Ditemukan {len(mismatches)} ketidakcocokan hash: {mismatches}\n")

    valid = [r for r in rows if int(r["warmup"]) == 0]
    k_list = sorted({int(r["k_rev"]) for r in valid})
    modes = ["warm_single", "warm_pool_norep", "warm_pool_rep", "cold_pool_rep"]

    grouped = defaultdict(list)
    for r in valid:
        grouped[(r["path_mode"], int(r["k_rev"]))].append(r)

    print(" 2. RATA-RATA LATENSI END-TO-END (e2e_s, detik) ")
    hdr = f"{'k':>4} | {'Chunk':>5} | " + " | ".join(f"{m:>18}" for m in modes)
    print(hdr)
    print("-" * len(hdr))
    for k in k_list:
        sample_rows = grouped[("warm_single", k)]
        n_emb = int(sample_rows[0]["n_embedded"]) if sample_rows else 0
        cols = []
        for m in modes:
            sub = [float(r["e2e_s"]) for r in grouped[(m, k)]]
            if sub:
                mu, sd = mean_std(sub)
                cols.append(f"{mu:6.2f} +/- {sd:4.2f}s")
            else:
                cols.append(f"{'-':>18}")
        print(f"{k:4d} | {n_emb:5d} | " + " | ".join(cols))

    print("\n 3. ANALISIS TITIK SILANG & OVERHEAD REPLIKASI (TANPA COLD START) ")
    print(f"{'k':>4} | {'warm_single':>12} | {'pool_norep':>12} | {'pool_rep':>12} | {'Speedup Pool':>12} | {'Overhead Rep':>12}")
    print("-" * 78)
    for k in k_list:
        s_mu, _ = mean_std([float(r["update_s"]) for r in grouped[("warm_single", k)]])
        pn_mu, _ = mean_std([float(r["update_s"]) for r in grouped[("warm_pool_norep", k)]])
        pr_mu, _ = mean_std([float(r["update_s"]) for r in grouped[("warm_pool_rep", k)]])
        rep_only, _ = mean_std([float(r["replica_s"]) for r in grouped[("warm_pool_rep", k)]])
        speedup = (s_mu / pr_mu) if pr_mu > 0 else 0.0
        ovh_pct = (rep_only / pr_mu * 100.0) if pr_mu > 0 else 0.0
        print(
            f"{k:4d} | {s_mu:10.3f}s | {pn_mu:10.3f}s | {pr_mu:10.3f}s | "
            f"{speedup:10.2f}x | {ovh_pct:10.1f}%"
        )

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Info] matplotlib belum terpasang.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels = {
        "warm_single": "Proses Single Warm (8 Thread)",
        "warm_pool_norep": "Worker Pool Warm (Tanpa Replika)",
        "warm_pool_rep": "Worker Pool Warm + Replika",
        "cold_pool_rep": "Worker Pool Cold Start + Replika",
    }

    for m in ["warm_single", "warm_pool_norep", "warm_pool_rep"]:
        ys, errs = [], []
        for k in k_list:
            mu, sd = mean_std([float(r["update_s"]) for r in grouped[(m, k)]])
            ys.append(mu)
            errs.append(sd)
        axes[0].errorbar(k_list, ys, yerr=errs, marker="o", capsize=4, label=labels[m])
    axes[0].set_title("Latensi Pembaruan Inkremental (Worker Siaga)")
    axes[0].set_xlabel("Jumlah Dokumen Direvisi (k)")
    axes[0].set_ylabel("Waktu Pembaruan (detik)")
    axes[0].set_xticks(k_list)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    for m in ["warm_single", "warm_pool_rep", "cold_pool_rep"]:
        ys, errs = [], []
        for k in k_list:
            mu, sd = mean_std([float(r["e2e_s"]) for r in grouped[(m, k)]])
            ys.append(mu)
            errs.append(sd)
        axes[1].errorbar(k_list, ys, yerr=errs, marker="s", capsize=4, label=labels[m])
    axes[1].set_title("Perbandingan Total Waktu End-to-End (Cold vs Warm)")
    axes[1].set_xlabel("Jumlah Dokumen Direvisi (k)")
    axes[1].set_ylabel("Waktu End-to-End (detik)")
    axes[1].set_xticks(k_list)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.fig, dpi=200)
    print(f"\nGrafik disimpan ke: {args.fig}")


if __name__ == "__main__":
    main()