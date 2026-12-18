"""Live demo: show the 5 most similar gallery photos for one query.

  python src/demo.py --test-index 3          # 4th test query from the dataset (fast, uses cached features)
  python src/demo.py --image path/to/dog.jpg # any photo (extracts its features on the fly)
  python src/demo.py --test-index 3 --descriptor hog --distance euclidean --variant raw   # compare descriptors
Add --show to open the window; the figure is always saved to results/figures/demo_query.png.
"""
import argparse
import json

import matplotlib
import numpy as np
from PIL import Image

import config as C
import features
import retrieval as R
from metrics import distance_matrix


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--test-index", type=int, default=0, help="index into the test queries")
    src.add_argument("--image", type=str, help="path of any dog photo")
    ap.add_argument("--descriptor", choices=C.DESCRIPTORS)
    ap.add_argument("--distance", choices=C.DISTANCES)
    ap.add_argument("--variant", choices=C.VARIANTS)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.seed_everything()
    C.make_dirs()
    sel = json.loads(C.SELECTED_JSON.read_text())
    cfg = sel["best_overall"]
    desc = args.descriptor or cfg["descriptor"]
    dist_name = args.distance or cfg["distance"]
    variant = args.variant or cfg["variant"]
    d = next((s["d"] for s in sel["selected"]
              if (s["descriptor"], s["distance"], s["variant"]) == (desc, dist_name, variant)), None)
    d = None if variant == "raw" else d

    df, feats, idx = R.load_data()
    gallery_x = feats[desc][idx["gallery"]]
    pca = R.fit_pca(feats[desc], idx["gallery"])

    if args.image:
        q_x = features.describe_image(args.image)[desc]
        q_path, q_title = args.image, "QUERY (your photo)"
    else:
        row = df.iloc[idx["test"][args.test_index]]
        q_x = feats[desc][idx["test"][args.test_index]][None]
        q_path, q_title = str(C.ROOT / row["path"]), f"QUERY\n{row['breed']}"

    g, q = R.represent(gallery_x, q_x, pca, variant, d)
    dist = distance_matrix(q, g, dist_name)[0]
    top = np.argsort(dist, kind="stable")[: C.K]

    print(f"Config: descriptor={desc} distance={dist_name} variant={variant} d={d}")
    fig, axes = plt.subplots(1, C.K + 1, figsize=(2.2 * (C.K + 1), 2.8))
    with Image.open(q_path) as im:
        axes[0].imshow(im.convert("RGB"))
    axes[0].set_title(q_title, fontsize=8)
    for j, gi in enumerate(top):
        row = df.iloc[idx["gallery"][gi]]
        with Image.open(C.ROOT / row["path"]) as im:
            axes[j + 1].imshow(im.convert("RGB"))
        axes[j + 1].set_title(f"#{j + 1} {row['breed'][:16]}\nd={dist[gi]:.3f}", fontsize=8)
        print(f"  #{j + 1}  {row['breed']:28s} distance={dist[gi]:.4f}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out = C.FIGURES_DIR / "demo_query.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
