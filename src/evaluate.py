"""Final evaluation on the TEST queries + all tables and figures.

Needs: python src/prepare_data.py && python src/train.py
Writes: results/tables/*.csv|md|tex, results/figures/*.png, results/test_metrics.json,
        results/report_numbers.tex (LaTeX macros, so the report never needs hand-copied numbers).
"""
import json
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import config as C
import retrieval as R
from metrics import bootstrap_ci, distance_matrix

DESC_MACRO = {"cnn": "Cnn", "colour": "Colour", "hog": "Hog", "colour_hog": "ColourHog"}
DIST_MACRO = {"cosine": "Cos", "euclidean": "Euc"}
VAR_MACRO = {"raw": "Raw", "pca": "Pca", "pca_whiten": "Whiten"}
VAR_LABEL = {"raw": "Raw", "pca": "PCA", "pca_whiten": "PCA-whiten"}
PALETTE = {"cnn": "#1f4e79", "colour": "#c0392b", "hog": "#2e8b57", "colour_hog": "#8e6bbf"}


# ------------------------------------------------------------------ tables
def evaluate_selected(feats, pcas, idx, labels, selected) -> pd.DataFrame:
    rows = []
    for s in selected:
        x = feats[s["descriptor"]]
        d = None if s["variant"] == "raw" else s["d"]
        res = R.run_config(x, pcas[s["descriptor"]], idx, labels, "test", s["distance"], s["variant"], d)
        p_lo, p_hi = bootstrap_ci(res.precision_at_k)
        m_lo, m_hi = bootstrap_ci(res.average_precision)
        rows.append(dict(descriptor=s["descriptor"], distance=s["distance"], variant=s["variant"],
                         d=s["d"], val_map=s["val_map"], test_p5=res.p_at_k, p5_lo=p_lo, p5_hi=p_hi,
                         test_map=res.mean_ap, map_lo=m_lo, map_hi=m_hi))
    out = pd.DataFrame(rows)
    out["descriptor"] = pd.Categorical(out["descriptor"], C.DESCRIPTORS, ordered=True)
    out["distance"] = pd.Categorical(out["distance"], C.DISTANCES, ordered=True)
    out["variant"] = pd.Categorical(out["variant"], C.VARIANTS, ordered=True)
    return out.sort_values(["descriptor", "distance", "variant"]).reset_index(drop=True)


def _cell(r) -> str:
    dim = "" if r.variant == "raw" else f" [d={r.d}]"
    return f"{r.test_map:.3f} ({r.test_p5:.3f}){dim}"


def write_tables(res: pd.DataFrame) -> None:
    raw = res[res.variant == "raw"]
    # --- main: raw descriptors, both distances
    md = ["| Descriptor | Dim | Cosine P@5 | Cosine mAP | Euclid. P@5 | Euclid. mAP |", "|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lrcccc}", r"\hline",
           r"Descriptor & Dim & \multicolumn{2}{c}{Cosine} & \multicolumn{2}{c}{Euclidean}\\",
           r" & & P@5 & mAP & P@5 & mAP\\", r"\hline"]
    best = {(dist, m): raw[raw.distance == dist][m].max() for dist in C.DISTANCES for m in ("test_p5", "test_map")}
    for desc in C.DESCRIPTORS:
        cells_md, cells_tex = [], []
        for dist in C.DISTANCES:
            r = raw[(raw.descriptor == desc) & (raw.distance == dist)].iloc[0]
            for m in ("test_p5", "test_map"):
                v = f"{r[m]:.3f}"
                cells_md.append(f"**{v}**" if r[m] == best[(dist, m)] else v)
                cells_tex.append(rf"\textbf{{{v}}}" if r[m] == best[(dist, m)] else v)
        dim = int(raw[raw.descriptor == desc].iloc[0].d)
        md.append(f"| {C.DESCRIPTOR_LABELS[desc]} | {dim} | " + " | ".join(cells_md) + " |")
        tex.append(f"{C.DESCRIPTOR_LABELS[desc]} & {dim} & " + " & ".join(cells_tex) + r"\\")
    tex += [r"\hline", r"\end{tabular}"]
    main_md = "\n".join(md)
    (C.TABLES_DIR / "main_results.tex").write_text("\n".join(tex) + "\n")

    # --- PCA / whitening
    md2 = ["| Descriptor | Distance | Raw | PCA | PCA-whiten |", "|---|---|---|---|---|"]
    tex2 = [r"\begin{tabular}{llccc}", r"\hline",
            r"Descriptor & Distance & Raw & PCA & PCA-whiten\\", r"\hline"]
    for desc in C.DESCRIPTORS:
        for dist in C.DISTANCES:
            cells = [_cell(res[(res.descriptor == desc) & (res.distance == dist) & (res.variant == v)].iloc[0])
                     for v in C.VARIANTS]
            md2.append(f"| {C.DESCRIPTOR_LABELS[desc]} | {dist} | " + " | ".join(cells) + " |")
            tex2.append(f"{C.DESCRIPTOR_LABELS[desc]} & {dist} & " + " & ".join(cells) + r"\\")
    tex2 += [r"\hline", r"\end{tabular}"]
    pca_md = "\n".join(md2)
    (C.TABLES_DIR / "pca_whitening.tex").write_text("\n".join(tex2) + "\n")

    res.to_csv(C.TABLES_DIR / "test_results_all.csv", index=False)
    raw.to_csv(C.TABLES_DIR / "main_results.csv", index=False)
    summary = ("## Main table (raw descriptors, test queries; bold = best per column)\n\n" + main_md +
               "\n\n## PCA and PCA whitening: mAP (P@5) [chosen d]\n\n" + pca_md + "\n")
    (C.TABLES_DIR / "results_summary.md").write_text(summary)
    print(summary)


def write_macros(res: pd.DataFrame, best: dict, idx, labels) -> dict:
    g = np.bincount(labels[idx["gallery"]], minlength=C.N_BREEDS) / len(idx["gallery"])
    t = np.bincount(labels[idx["test"]], minlength=C.N_BREEDS) / len(idx["test"])
    chance = float((g * t).sum())
    lines = [f"\\newcommand{{\\RNGallery}}{{{len(idx['gallery'])}}}",
             f"\\newcommand{{\\RNVal}}{{{len(idx['val'])}}}",
             f"\\newcommand{{\\RNTest}}{{{len(idx['test'])}}}",
             f"\\newcommand{{\\RChance}}{{{chance:.3f}}}"]
    for r in res.itertuples():
        name = f"R{DESC_MACRO[r.descriptor]}{DIST_MACRO[r.distance]}{VAR_MACRO[r.variant]}"
        lines += [f"\\newcommand{{\\{name}Map}}{{{r.test_map:.3f}}}",
                  f"\\newcommand{{\\{name}Pfive}}{{{r.test_p5:.3f}}}",
                  f"\\newcommand{{\\{name}D}}{{{r.d}}}"]
    b = best
    lines += [f"\\newcommand{{\\RBestDesc}}{{{C.DESCRIPTOR_LABELS[b['descriptor']]}}}",
              f"\\newcommand{{\\RBestDist}}{{{b['distance']}}}",
              f"\\newcommand{{\\RBestVariant}}{{{VAR_LABEL[b['variant']]}}}",
              f"\\newcommand{{\\RBestD}}{{{b['d']}}}",
              f"\\newcommand{{\\RBestMap}}{{{b['test_map']:.3f}}}",
              f"\\newcommand{{\\RBestPfive}}{{{b['test_p5']:.3f}}}"]
    (C.RESULTS_DIR / "report_numbers.tex").write_text("\n".join(lines) + "\n")
    return {"chance_p5": chance}


# ------------------------------------------------------------------ figures
def fig_bars(res: pd.DataFrame) -> None:
    raw = res[res.variant == "raw"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    width = 0.38
    for ax, (m, lo, hi, title) in zip(axes, [("test_p5", "p5_lo", "p5_hi", "Precision@5"),
                                             ("test_map", "map_lo", "map_hi", "mAP")]):
        for j, dist in enumerate(C.DISTANCES):
            sub = raw[raw.distance == dist].set_index("descriptor").loc[list(C.DESCRIPTORS)]
            x = np.arange(len(sub)) + (j - 0.5) * width
            err = np.vstack([sub[m] - sub[lo], sub[hi] - sub[m]])
            ax.bar(x, sub[m], width, yerr=err, capsize=3, label=dist, alpha=0.9 if j == 0 else 0.55,
                   color=[PALETTE[d] for d in sub.index], edgecolor="black", linewidth=0.5,
                   hatch="" if j == 0 else "//")
        ax.set_xticks(range(len(C.DESCRIPTORS)))
        ax.set_xticklabels([C.DESCRIPTOR_LABELS[d] for d in C.DESCRIPTORS], rotation=15, fontsize=8)
        ax.set_title(f"{title} (test, raw descriptors)\nsolid = cosine, hatched = Euclidean", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "results_bars.png", dpi=200)
    plt.close(fig)


def fig_pca_sweep() -> None:
    sw = pd.read_csv(C.TABLES_DIR / "val_pca_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, dist in zip(axes, C.DISTANCES):
        for desc in C.DESCRIPTORS:
            s = sw[(sw.descriptor == desc) & (sw.distance == dist)]
            raw = s[s.variant == "raw"].val_map.iloc[0]
            for variant, ls in (("pca", "-"), ("pca_whiten", "--")):
                v = s[s.variant == variant].sort_values("d")
                ax.plot(v.d, v.val_map, ls, marker="o", ms=3, color=PALETTE[desc],
                        label=f"{C.DESCRIPTOR_LABELS[desc]} {VAR_LABEL[variant]}")
            ax.axhline(raw, color=PALETTE[desc], ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("PCA dimensions d")
        ax.set_title(f"{dist}", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("validation mAP")
    axes[1].legend(fontsize=5.5, ncol=2, loc="best")
    fig.suptitle("PCA size sweep (solid = PCA, dashed = PCA-whiten, dotted = raw)", fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "pca_sweep.png", dpi=200)
    plt.close(fig)


def fig_explained_variance(pcas) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for desc in C.DESCRIPTORS:
        cum = np.cumsum(pcas[desc].explained_variance_ratio_)
        ax.plot(np.arange(1, len(cum) + 1), cum, color=PALETTE[desc], label=C.DESCRIPTOR_LABELS[desc])
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA explained variance (fitted on gallery)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "pca_explained_variance.png", dpi=200)
    plt.close(fig)


def _show(ax, rel_path, title, colour=None):
    with Image.open(C.ROOT / rel_path) as im:
        ax.imshow(im.convert("RGB"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=6.5)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(3 if colour else 0.5)
        sp.set_edgecolor(colour or "gray")


def _draw_examples(chosen, ok, df, idx, res_best, dist, best, path, cell=(1.9, 2.1), dpi=170) -> None:
    fig, axes = plt.subplots(len(chosen), C.K + 1, figsize=(cell[0] * (C.K + 1), cell[1] * len(chosen)))
    axes = np.atleast_2d(axes)
    for r, qi in enumerate(chosen):
        row = df.iloc[idx["test"][qi]]
        _show(axes[r, 0], row["path"], f"QUERY\n{row['breed'][:18]}")
        for j in range(C.K):
            g = idx["gallery"][res_best.order[qi, j]]
            grow = df.iloc[g]
            hit = grow["label"] == row["label"]
            _show(axes[r, j + 1], grow["path"],
                  f"#{j + 1} {grow['breed'][:15]}\nd={dist[qi, res_best.order[qi, j]]:.3f}",
                  "#2e8b57" if hit else "#c0392b")
        axes[r, 0].set_ylabel("success" if qi in ok else "failure", fontsize=8)
    fig.suptitle(f"Top-{C.K} retrieval: {C.DESCRIPTOR_LABELS[best['descriptor']]}, {best['distance']}, "
                 f"{VAR_LABEL[best['variant']]} (green = same breed, red = different)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_examples(df, idx, labels, best, res_best, dist) -> list[int]:
    """Test queries with their top-5 results: 2 successes + 2 failures (full) and 1 + 1 (compact, for the report)."""
    rng = np.random.RandomState(C.SEED)
    ok = [int(i) for i in rng.permutation(len(idx["test"])) if res_best.precision_at_k[i] == 1.0][:2]
    bad = [int(i) for i in np.lexsort((res_best.average_precision, res_best.precision_at_k))[:2]]
    args = (ok, df, idx, res_best, dist, best)
    _draw_examples(ok + bad, *args, C.FIGURES_DIR / "example_queries_top5.png")
    _draw_examples(ok[:1] + bad[:1], *args, C.FIGURES_DIR / "example_queries_compact.png", cell=(1.45, 1.75), dpi=200)
    return [int(df.iloc[idx["test"][i]].name) for i in ok + bad]


def fig_breed_analysis(df, idx, labels, res_best, best) -> None:
    names = df.drop_duplicates("label").sort_values("label")["breed"].tolist()
    q_lab = labels[idx["test"]]
    top1 = labels[idx["gallery"]][res_best.order[:, 0]]
    cm = np.zeros((C.N_BREEDS, C.N_BREEDS))
    for a, b in zip(q_lab, top1):
        cm[a, b] += 1
    cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    pd.DataFrame(cm.astype(int), index=names, columns=names).to_csv(C.TABLES_DIR / "top1_breed_confusion.csv")

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(C.N_BREEDS))
    ax.set_yticks(range(C.N_BREEDS))
    ax.set_xticklabels(names, rotation=70, ha="right", fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("breed of the top-1 retrieved image")
    ax.set_ylabel("query breed")
    ax.set_title("Top-1 retrieval confusion (row-normalised, test)", fontsize=9)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "top1_breed_confusion.png", dpi=200)
    plt.close(fig)

    ap = pd.DataFrame({"breed": [names[i] for i in q_lab], "ap": res_best.average_precision,
                       "p5": res_best.precision_at_k}).groupby("breed").mean().sort_values("ap")
    ap.to_csv(C.TABLES_DIR / "per_breed_ap.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(ap.index, ap["ap"], color=PALETTE[best["descriptor"]])
    ax.set_xlabel("mean AP over test queries")
    ax.set_title("Per-breed AP (best configuration)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "per_breed_ap.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> None:
    C.seed_everything()
    C.make_dirs()
    if not C.SELECTED_JSON.exists():
        raise SystemExit("results/selected_config.json missing - run: python src/train.py")
    sel = json.loads(C.SELECTED_JSON.read_text())
    df, feats, idx = R.load_data()
    labels = df["label"].to_numpy()
    pcas = {d: R.fit_pca(feats[d], idx["gallery"]) for d in C.DESCRIPTORS}

    res = evaluate_selected(feats, pcas, idx, labels, sel["selected"])
    write_tables(res)

    b = sel["best_overall"]
    bd = None if b["variant"] == "raw" else b["d"]
    best_row = res[(res.descriptor == b["descriptor"]) & (res.distance == b["distance"])
                   & (res.variant == b["variant"])].iloc[0]
    best = {**b, "test_p5": float(best_row.test_p5), "test_map": float(best_row.test_map)}
    extra = write_macros(res, best, idx, labels)

    res_best = R.run_config(feats[b["descriptor"]], pcas[b["descriptor"]], idx, labels, "test",
                            b["distance"], b["variant"], bd)
    g, q = R.represent(feats[b["descriptor"]][idx["gallery"]], feats[b["descriptor"]][idx["test"]],
                       pcas[b["descriptor"]], b["variant"], bd)
    dist = distance_matrix(q, g, b["distance"])

    fig_bars(res)
    fig_pca_sweep()
    fig_explained_variance(pcas)
    shown = fig_examples(df, idx, labels, b, res_best, dist)
    fig_breed_analysis(df, idx, labels, res_best, b)

    import sklearn
    metrics = {
        "seed": C.SEED, "cnn_backend": C.CNN_BACKEND, "k": C.K,
        "n_gallery": len(idx["gallery"]), "n_val": len(idx["val"]), "n_test": len(idx["test"]),
        "best_config_by_validation": best, "example_rows_in_split_csv": shown, **extra,
        "results": json.loads(res.to_json(orient="records")),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    C.METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"\nBest config chosen on validation: {b}")
    print(f"  -> test P@5 = {best['test_p5']:.3f}, test mAP = {best['test_map']:.3f}")
    print(f"Saved tables, figures, {C.METRICS_JSON.name}, report_numbers.tex")


if __name__ == "__main__":
    sys.exit(main())
