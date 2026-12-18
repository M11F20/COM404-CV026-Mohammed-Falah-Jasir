"""'Training' for a retrieval system = choosing PCA size on the VALIDATION queries.

For every descriptor x distance x variant (raw / PCA / PCA-whitened) the sweep scores the validation
queries against the gallery. The best dimensionality per (descriptor, distance, variant) is saved
to results/selected_config.json. Test queries are not used here.
"""
import json

import pandas as pd

import config as C
import retrieval as R


def main() -> None:
    C.seed_everything()
    C.make_dirs()
    df, feats, idx = R.load_data()
    labels = df["label"].to_numpy()
    print(f"gallery={len(idx['gallery'])}  val queries={len(idx['val'])}  test queries={len(idx['test'])}")

    rows = []
    for desc in C.DESCRIPTORS:
        x = feats[desc]
        pca = R.fit_pca(x, idx["gallery"])
        dims = [d for d in C.PCA_DIMS if d <= pca.n_components_]
        for dist in C.DISTANCES:
            res = R.run_config(x, pca, idx, labels, "val", dist, "raw", None)
            rows.append(dict(descriptor=desc, distance=dist, variant="raw", d=x.shape[1],
                             val_p5=res.p_at_k, val_map=res.mean_ap))
            for variant in ("pca", "pca_whiten"):
                for d in dims:
                    res = R.run_config(x, pca, idx, labels, "val", dist, variant, d)
                    rows.append(dict(descriptor=desc, distance=dist, variant=variant, d=d,
                                     val_p5=res.p_at_k, val_map=res.mean_ap))
        print(f"  swept {desc}")

    sweep = pd.DataFrame(rows)
    sweep.to_csv(C.TABLES_DIR / "val_pca_sweep.csv", index=False)

    best = (sweep.sort_values("val_map", ascending=False)
            .groupby(["descriptor", "distance", "variant"], sort=False).head(1))
    selected = [dict(descriptor=r.descriptor, distance=r.distance, variant=r.variant, d=int(r.d),
                     val_map=float(r.val_map)) for r in best.itertuples()]
    overall = max(selected, key=lambda s: s["val_map"])
    C.SELECTED_JSON.write_text(json.dumps({"best_overall": overall, "selected": selected}, indent=2))
    print("Best on validation:", overall)
    print(f"Saved {C.SELECTED_JSON} and val_pca_sweep.csv")


if __name__ == "__main__":
    main()
