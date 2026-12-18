# CV-026 · Dog-breed retrieval with CNN features

**Student:** Mohammed Falah Jasir · Morning study · **Project code:** CV-026
**Course:** COM404 Computer Vision, Al-Farabi University (Dr. Almuntadher Mahmood), 2026–2027
**Report:** [report/report.pdf](report/report.pdf)

> **AI disclosure:** This project was developed with help from Anthropic's Claude (code scaffolding and drafting); I reviewed, ran and can explain every part of it.

## Problem

Given one photo of a dog, return the 5 most similar photos of the same breed. Success = **Precision@5** and **mAP** on held-out query photos, comparing pretrained **ResNet-50** embeddings against **HSV colour histogram + HOG** descriptors, with cosine and Euclidean distance, and with/without **PCA whitening**.

## Data

- **Stanford Dogs** (120 breeds, 20 580 images, ~760 MB): http://vision.stanford.edu/aditya86/ImageNetDogs/
- **15 breeds** chosen at random with seed 42 (list printed by `src/prepare_data.py`, saved in `data/split.csv`).
- Split per breed (stratified, seed 42): **80 % gallery** (database that is searched), **10 % validation queries** (choose PCA size), **10 % test queries** (reported numbers). Queries are never in the gallery; PCA is fitted on the gallery only.
- Counts per breed: `results/tables/dataset_summary.csv`. 50 random samples: `results/figures/samples_grid.png`.

## Method

| Descriptor | Dim | Details |
|---|---|---|
| ResNet-50 (CNN) | 2048 | torchvision, ImageNet-1k V2 weights, global-average-pool output, 224×224 centre crop, no fine-tuning |
| HSV colour hist. | 512 | joint 8×8×8 histogram on a 128×128 image, L1-normalised then square-rooted |
| HOG | 1764 | grey 128×128, 9 orientations, 16×16 cells, 2×2 blocks (scikit-image) |
| Colour + HOG | 2276 | both parts unit-normalised, concatenated |

Retrieval = exhaustive k-NN over the gallery (cosine or Euclidean), top-5 returned. PCA via SVD with d ∈ {16, 32, 64, 128, 256}, with and without whitening; d is selected on the validation queries. 95 % bootstrap CIs over test queries.

## Repository layout

```
COM404-CV026-Mohammed-Falah-Jasir/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── download_data.py      downloads + extracts Stanford Dogs into data/raw/ (git-ignored)
│   └── split.csv             the exact 15 breeds and gallery/val/test split (small, committed)
├── src/
│   ├── config.py             paths, seeds, hyper-parameters
│   ├── prepare_data.py       breed selection + split + sample grid
│   ├── features.py           ResNet-50, colour histogram, HOG (+ feature cache)
│   ├── train.py              PCA-size sweep on validation queries
│   ├── evaluate.py           test metrics, tables, figures, report numbers
│   ├── demo.py               top-5 retrieval for one query (live demo)
│   ├── retrieval.py  metrics.py  pca.py    helpers
├── tests/smoke_test.py       end-to-end check on synthetic images (no download)
├── results/                  tables/ and figures/ written by the pipeline
├── notebooks/                (optional)
└── report/                   report.tex, build_report.sh, report.pdf
```

## How to run (fresh clone → final table)

```bash
git clone https://github.com/M11F20/COM404-CV026-Mohammed-Falah-Jasir.git
cd COM404-CV026-Mohammed-Falah-Jasir
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Laptop without an NVIDIA GPU: install the small CPU build of PyTorch first
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python data/download_data.py      # ~760 MB, once
python src/prepare_data.py        # choose 15 breeds, write data/split.csv
python src/features.py            # extract descriptors (CNN is the slow step; cached in cache/)
python src/train.py               # choose PCA size on validation queries
python src/evaluate.py            # test metrics -> results/tables, results/figures
bash report/build_report.sh       # builds report/report.pdf (needs pdflatex)
```

`torchvision` downloads the ResNet-50 weights (~100 MB) automatically on first use into its own cache (not into the repo).
Quick check of the code without the dataset: `python tests/smoke_test.py`.

### Demo (5 minutes)

```bash
python src/demo.py --test-index 3 --show                 # a test query from the dataset
python src/demo.py --image path/to/any_dog.jpg --show    # any photo
python src/demo.py --test-index 3 --descriptor hog --distance euclidean --variant raw --show   # baseline for comparison
```

## Results

Produced by `python src/evaluate.py` on the **265 test queries** (gallery = 2118 images, validation = 265 queries, seed 42). Bold = best per column. Chance level for P@5 is 0.068.

| Descriptor | Dim | Cosine P@5 | Cosine mAP | Euclid. P@5 | Euclid. mAP |
|---|---|---|---|---|---|
| ResNet-50 (CNN) | 2048 | **0.980** | **0.964** | **0.983** | **0.908** |
| HSV colour hist. | 512 | 0.156 | 0.092 | 0.156 | 0.092 |
| HOG | 1764 | 0.104 | 0.078 | 0.104 | 0.078 |
| Colour + HOG | 2276 | 0.145 | 0.093 | 0.145 | 0.093 |

**Effect of PCA and PCA whitening** — mAP (P@5) [PCA size chosen on validation queries]:

| Descriptor | Distance | Raw | PCA | PCA-whiten |
|---|---|---|---|---|
| ResNet-50 (CNN) | cosine | 0.964 (0.980) | 0.987 (0.992) [d=16] | 0.979 (0.991) [d=16] |
| ResNet-50 (CNN) | euclidean | 0.908 (0.983) | 0.982 (0.992) [d=16] | 0.966 (0.991) [d=16] |
| HSV colour hist. | cosine | 0.092 (0.156) | 0.097 (0.154) [d=32] | 0.091 (0.131) [d=16] |
| HSV colour hist. | euclidean | 0.092 (0.156) | 0.094 (0.143) [d=16] | 0.088 (0.134) [d=16] |
| HOG | cosine | 0.078 (0.104) | 0.082 (0.134) [d=256] | 0.081 (0.118) [d=32] |
| HOG | euclidean | 0.078 (0.104) | 0.079 (0.115) [d=64] | 0.078 (0.100) [d=16] |
| Colour + HOG | cosine | 0.093 (0.145) | 0.098 (0.162) [d=256] | 0.091 (0.136) [d=16] |
| Colour + HOG | euclidean | 0.093 (0.145) | 0.095 (0.161) [d=32] | 0.088 (0.144) [d=16] |

- Best configuration on validation: **cnn / cosine / pca, d = 16** → test **P@5 = 0.992, mAP = 0.987** (95 % bootstrap CIs in `results/tables/test_results_all.csv`).
- Cosine and Euclidean are identical for colour, HOG and Colour+HOG because those vectors have (almost) constant length; they differ for the CNN, whose embedding length varies.
- d = 16 is the smallest size in the tested grid, so a smaller d might do even better.
- Caveat: ResNet-50 was pretrained on ImageNet-1k, which contains these breeds, so CNN numbers are optimistic for a new domain.

![Example queries with top-5 results](results/figures/example_queries_top5.png)

Other outputs in `results/`: `figures/results_bars.png`, `pca_sweep.png`, `pca_explained_variance.png`, `per_breed_ap.png`, `top1_breed_confusion.png`, `samples_grid.png`; `tables/*.csv`; `test_metrics.json`.

## Reproducibility

Seed 42 is fixed for breed selection, the split, NumPy, PyTorch and the bootstrap. Package versions are pinned in `requirements.txt` (results above were produced with Python 3.13.18 on CPU, torch 2.14.1+cpu). Features are cached in `cache/` (git-ignored); delete the folder to recompute. No dataset or model file is committed.

## Sources and credits

- Dataset: A. Khosla, N. Jayadevaprakash, B. Yao, L. Fei-Fei. *Novel dataset for Fine-Grained Image Categorization.* CVPR Workshop on Fine-Grained Visual Categorization, 2011. Images originate from ImageNet: J. Deng et al., CVPR 2009.
- ResNet-50: K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016; weights `IMAGENET1K_V2` from torchvision.
- HOG: N. Dalal, B. Triggs, CVPR 2005, via `skimage.feature.hog` (scikit-image). PCA, distances and retrieval metrics are implemented in NumPy (`src/pca.py`, `src/metrics.py`).
- Libraries: PyTorch, torchvision, NumPy, pandas, scikit-learn (train/test split), scikit-image, Pillow, Matplotlib, joblib, tqdm.
- AI assistance: Anthropic's Claude (see disclosure at the top). *(Student: if you copy any code from another source, list it here.)*
