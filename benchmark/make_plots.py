"""Figures for REPORT.md from the CSVs in results/."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

R = C.RESULTS


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(R, name), dpi=130)
    plt.close(fig)
    print("wrote", name)


def main():
    ladder = pd.read_csv(os.path.join(R, "latency_ladder.csv"))

    # per-stage bar chart, baseline vs optimized steps
    fig, ax = plt.subplots(figsize=(9, 4.5))
    stages = ["gray_ms", "detect_ms", "features_ms", "classify_ms"]
    bottom = None
    labels = [s.split(". ", 1)[0] for s in ladder.step]
    for st in stages:
        ax.bar(labels, ladder[st], bottom=bottom, label=st.replace("_ms", ""))
        bottom = ladder[st] if bottom is None else bottom + ladder[st]
    ax.set_xlabel("optimisation step (see latency_ladder.csv)")
    ax.set_ylabel("mean ms per frame with a face")
    ax.set_title("Per-stage processing time (T_frame), simulated 640x480 stream")
    ax.legend()
    save(fig, "fig_stage_breakdown.png")

    # T_recog histograms baseline vs final, per stream
    for sfx, title in (("", "LFW stream"), ("_orl", "ORL stream")):
        fig, ax = plt.subplots(figsize=(7, 4))
        for cfg, lab in (("baseline", "baseline"), ("s8_consecutive_N", "optimized (N=5)")):
            p = os.path.join(R, f"latency_trials_{cfg}{sfx}.csv")
            if os.path.exists(p):
                t = pd.read_csv(p)
                t = t[t.genuine & t.confirmed_label.notna()]
                ax.hist(t.t_recog_s * 1e3, bins=30, alpha=0.6, label=f"{lab} (n={len(t)})")
        ax.axvspan(150, 200, color="green", alpha=0.12, label="target 150-200 ms")
        ax.set_xlabel("T_recog (ms)")
        ax.set_ylabel("genuine trials that confirmed")
        ax.set_title(f"End-to-end recognition latency, simulated 30 fps {title}")
        ax.legend()
        save(fig, f"fig_trecog_hist{sfx}.png")

    # T_frame histogram
    fig, ax = plt.subplots(figsize=(7, 4))
    for cfg, lab in (("baseline", "baseline"), ("s8_consecutive_N", "optimized")):
        p = os.path.join(R, f"latency_frames_{cfg}.csv")
        if os.path.exists(p):
            f = pd.read_csv(p)
            ax.hist(f[f.detected].total_ms, bins=40, alpha=0.6, label=lab)
    ax.axvline(1000 / 30, color="k", ls="--", label="33.3 ms frame period")
    ax.set_xlabel("T_frame (ms), frames with a face, LFW stream")
    ax.set_ylabel("frames")
    ax.legend()
    save(fig, "fig_tframe_hist.png")

    # N sweep, both streams
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax1, (sfx, title) in zip(axes, (("", "LFW stream"), ("_orl", "ORL stream"))):
        p = os.path.join(R, f"confirm_n_sweep{sfx}.csv")
        if not os.path.exists(p):
            continue
        sw = pd.read_csv(p)
        ax1.plot(sw.N, sw.T_recog_median_ms, "o-", label="median T_recog")
        ax1.axhspan(150, 200, color="green", alpha=0.12)
        ax1.set_xlabel("N (consecutive agreeing frames)")
        ax1.set_ylabel("T_recog (ms)")
        ax2 = ax1.twinx()
        ax2.plot(sw.N, sw.genuine_correct_rate * 100, "o--", color="tab:green", label="correct identity confirmed (%)")
        ax2.plot(sw.N, sw.genuine_wrong_rate * 100, "s--", color="tab:red", label="wrong identity confirmed (%)")
        ax2.plot(sw.N, sw.impostor_false_confirm_rate * 100, "^--", color="tab:purple", label="impostor accepted (%)")
        ax2.set_ylabel("% of trials")
        ax2.set_ylim(0, 100)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, fontsize=7)
        ax1.set_title(f"Confirmation length trade-off, {title}")
    save(fig, "fig_n_sweep.png")

    # ROC / DET
    for ds in ("orl", "lfw"):
        fig, ax = plt.subplots(figsize=(5, 4.5))
        for cfg in ("baseline", "optimized"):
            p = os.path.join(R, f"roc_{ds}_{cfg}.csv")
            if os.path.exists(p):
                r = pd.read_csv(p)
                ax.plot(r.far * 100, r.frr * 100, label=cfg)
        ax.plot([0, 100], [0, 100], "k:", lw=0.8)
        ax.set_xlabel("FAR (%)  impostors accepted")
        ax.set_ylabel("FRR (%)  genuine rejected")
        ax.set_title(f"Open-set DET curve, {ds.upper()} test split")
        ax.legend()
        save(fig, f"fig_det_{ds}.png")

    p = os.path.join(R, "pca_curve.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(7, 4))
        for ds, g in c.groupby("dataset"):
            g = g.sort_values("n_components")
            ax.plot(g.n_components, g.rank1_acc * 100, "o-", label=ds.upper())
        ax.set_xscale("log")
        ax.set_xlabel("PCA components (2500 = no PCA)")
        ax.set_ylabel("closed-set rank-1 accuracy (%)")
        ax.set_title("Accuracy vs PCA components")
        ax.legend()
        save(fig, "fig_pca_curve.png")


if __name__ == "__main__":
    main()
