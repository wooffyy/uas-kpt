import argparse
import csv
import statistics
from collections import defaultdict

def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return [r for r in rows if r["warmup"] == "0"]

def fnum(rs, key):
    return [float(r[key]) for r in rs]

def summarize(rs):
    imb = [float(r["busy_max_s"]) / float(r["busy_mean_s"]) for r in rs if float(r["busy_mean_s"]) > 0]
    c = fnum(rs, "compute_s")
    return {
        "n": int(rs[0]["n_chunks"]), "files": int(rs[0]["n_files"]), "runs": len(rs),
        "startup": statistics.mean(fnum(rs, "startup_s")),
        "compute": statistics.mean(c), "c_sd": statistics.stdev(c) if len(c) > 1 else 0.0,
        "e2e": statistics.mean(fnum(rs, "e2e_s")),
        "imb": statistics.mean(imb) if imb else 1.0,
        "hashes": {r["ids_hash"] for r in rs},
    }

def breakeven(base, s):
    dstart = s["startup"] - base["startup"]
    save = (base["compute"] - s["compute"]) / s["n"]
    if save <= 0:
        return "tidak tercapai (compute tidak lebih cepat)"
    if dstart <= 0:
        return "sudah lebih cepat sejak awal"
    n = dstart / save
    return f"sekitar {n:.0f} chunk (~{n * s['files'] / s['n']:.0f} file)"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--png", default="results/ringkasan.png")
    a = ap.parse_args()

    groups = defaultdict(list)
    for r in load(a.csv):
        groups[(r["mode"], int(r["workers"]), str(r["threads"]), int(r["task_size"]), int(r["n_files"]))].append(r)
    S = {k: summarize(rs) for k, rs in groups.items()}

    sets = defaultdict(list)
    for k in S:
        sets[(k[3], k[4])].append(k)

    for nf in sorted({k[4] for k in S}):
        hs = set().union(*[S[k]["hashes"] for k in S if k[4] == nf])
        print(f"[n_files={nf}] pemeriksaan ID antar mode/run: {'OK (identik)' if len(hs) == 1 else 'BERBEDA -> ' + str(hs)}")

    plot_set = None
    for (ts, nf), keys in sorted(sets.items()):
        seq = sorted((k for k in keys if k[0] == "sequential"), key=lambda k: int(k[2]) if k[2].isdigit() else 999)
        mp = sorted((k for k in keys if k[0] == "multiproc"), key=lambda k: k[1])
        print(f"\ntask_size={ts}, n_files={nf}, n_chunks={S[keys[0]]['n']}")
        if not seq:
            print(" tidak ada baseline sequential untuk set ini")
            continue
        pure, strong = seq[0], seq[-1]
        print(f"baseline murni  : sequential {pure[2]} thread  | baseline kuat: sequential {strong[2]} thread")
        print(f"{'konfigurasi':<22}{'startup':>9}{'compute':>10}{'e2e':>9}{'S/murni':>9}{'efisiensi':>10}{'S/kuat':>8}{'e2e kuat/ini':>13}{'imb':>6}")
        for k in seq + mp:
            s = S[k]
            sp1 = S[pure]["compute"] / s["compute"]
            sp8 = S[strong]["compute"] / s["compute"]
            e2e8 = S[strong]["e2e"] / s["e2e"]
            label = f"seq {k[2]} thread" if k[0] == "sequential" else f"multiproc W={k[1]}"
            eff = f"{100 * sp1 / k[1]:.1f}%" if k[0] == "multiproc" else "-"
            print(f"  {label:<22}{s['startup']:>9.1f}{s['compute']:>7.2f}±{s['c_sd']:<3.2f}{s['e2e']:>8.1f}"
                  f"{sp1:>9.2f}{eff:>10}{sp8:>8.2f}{e2e8:>13.2f}{s['imb']:>6.2f}")
        for k in mp:
            print(f"    W={k[1]}: {breakeven(S[strong], S[k])}")
        plot_set = (pure, strong, mp, S)

    if plot_set:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("\n(grafik dilewati: pasang matplotlib")
            return
        pure, strong, mp, S = plot_set
        W = [k[1] for k in mp]
        sp = [S[pure]["compute"] / S[k]["compute"] for k in mp]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(W, sp, "o-", label="multiproc (compute)")
        ax1.plot(W, W, "--", color="gray", label="ideal")
        ax1.axhline(S[pure]["compute"] / S[strong]["compute"], color="red", ls=":", label=f"seq {strong[2]} thread")
        ax1.set_xlabel("jumlah worker")
        ax1.set_ylabel("speedup vs seq 1 thread")
        ax1.legend()
        labels = [f"seq {pure[2]}t", f"seq {strong[2]}t"] + [f"W={w}" for w in W]
        keys = [pure, strong] + mp
        st = [S[k]["startup"] for k in keys]
        cp = [S[k]["compute"] for k in keys]
        ax2.bar(labels, st, label="startup")
        ax2.bar(labels, cp, bottom=st, label="compute")
        ax2.set_ylabel("detik (e2e)")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(a.png, dpi=150)
        print(f"\ngrafik disimpan: {a.png}")

if __name__ == "__main__":
    main()
