"""End-to-end smoke test on SYNTHETIC images (no download needed, ~1 min).

    python tests/smoke_test.py            # fast: torch-free stand-in for the CNN
    python tests/smoke_test.py --torch    # also runs the real ResNet-50 code path with random weights

It builds 15 fake "breeds" (each with its own colour + stripe pattern) in a temp folder, runs the five
pipeline stages with COM404_ROOT pointing at that folder, and checks that outputs exist and that retrieval
beats chance. It never touches data/, results/ or cache/ of the real repository.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def make_fake_dataset(root: Path, n_breeds: int = 15, per_breed: int = 30) -> None:
    rng = np.random.RandomState(0)
    yy, xx = np.mgrid[0:96, 0:96]
    for b in range(n_breeds):
        folder = root / "data" / "raw" / "Images" / f"n{b:08d}-Breed_{b:02d}"
        folder.mkdir(parents=True)
        base = rng.randint(40, 215, 3)
        angle = b * np.pi / n_breeds
        for i in range(per_breed):
            stripes = np.sin((xx * np.cos(angle) + yy * np.sin(angle)) * (0.2 + 0.03 * b) + rng.rand() * 6)
            img = base[None, None, :] + 35 * stripes[..., None] + rng.randn(96, 96, 3) * 12
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(folder / f"img_{i:03d}.jpg")


def run(script: str, root: Path, backend: str, *args: str) -> None:
    env = {**os.environ, "COM404_ROOT": str(root), "COM404_CNN_BACKEND": backend, "PYTHONHASHSEED": "0"}
    print(f"\n=== {script} (backend={backend}) ===")
    subprocess.run([sys.executable, str(REPO / "src" / script), *args], env=env, check=True, cwd=REPO)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", action="store_true", help="use real ResNet-50 architecture with random weights")
    args = ap.parse_args()
    backend = "resnet50-random" if args.torch else "debug"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_fake_dataset(root)
        for script in ("prepare_data.py", "features.py", "train.py", "evaluate.py", "demo.py"):
            run(script, root, backend)

        # demo on an arbitrary image outside the pipeline (computes its descriptors on the fly)
        any_img = next((root / "data" / "raw" / "Images").rglob("*.jpg"))
        run("demo.py", root, backend, "--image", str(any_img))

        m = json.loads((root / "results" / "test_metrics.json").read_text())
        needed = ["results/figures/example_queries_top5.png", "results/figures/pca_sweep.png",
                  "results/figures/results_bars.png", "results/figures/pca_explained_variance.png",
                  "results/figures/top1_breed_confusion.png", "results/figures/demo_query.png",
                  "results/tables/main_results.tex", "results/tables/pca_whitening.tex",
                  "results/tables/results_summary.md", "results/report_numbers.tex", "data/split.csv"]
        missing = [p for p in needed if not (root / p).exists()]
        assert not missing, f"missing outputs: {missing}"

        chance = m["chance_p5"]
        best = m["best_config_by_validation"]
        assert m["n_gallery"] + m["n_val"] + m["n_test"] == 15 * 30
        assert best["test_p5"] > 3 * chance, f"retrieval not above chance: {best}"
        print(f"\nSMOKE TEST PASSED: best test P@5={best['test_p5']:.3f} (chance {chance:.3f}), "
              f"n_test={m['n_test']}")

        # copy report-compile inputs out for layout testing if requested
        keep = os.environ.get("SMOKE_KEEP")
        if keep:
            import shutil
            shutil.copytree(root / "results", keep, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
