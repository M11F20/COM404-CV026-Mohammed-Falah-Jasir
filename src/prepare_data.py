"""Pick 15 breeds (seeded), build the gallery / validation / test split, save a sample grid.

Retrieval protocol (no leakage):
  gallery : 80 % of each breed. The database that is searched; PCA is fitted on it only.
  val     : 10 % of each breed, used as queries to choose the PCA size.
  test    : 10 % of each breed, used as queries for the reported numbers. Touched once.
Queries never appear in the gallery.
"""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import config as C


def select_breeds() -> list[str]:
    folders = sorted(d.name for d in C.IMG_DIR.iterdir() if d.is_dir())
    if len(folders) < C.N_BREEDS:
        raise SystemExit(f"Only {len(folders)} breed folders in {C.IMG_DIR}; run data/download_data.py")
    rng = np.random.RandomState(C.SEED)
    idx = sorted(rng.choice(len(folders), C.N_BREEDS, replace=False))
    return [folders[i] for i in idx]


def build_table(breeds: list[str]) -> pd.DataFrame:
    rows = []
    for label, folder in enumerate(breeds):
        for p in sorted((C.IMG_DIR / folder).glob("*.jpg")):
            rows.append({"path": p.relative_to(C.ROOT).as_posix(), "folder": folder,
                         "breed": C.breed_name(folder), "label": label})
    df = pd.DataFrame(rows)
    bad = []
    for p in df["path"]:  # drop unreadable files so later stages never crash
        try:
            with Image.open(C.ROOT / p) as im:
                im.verify()
        except Exception:  # noqa: BLE001
            bad.append(p)
    if bad:
        print(f"Dropping {len(bad)} unreadable images: {bad[:3]} ...")
        df = df[~df["path"].isin(bad)].reset_index(drop=True)
    return df


def assign_roles(df: pd.DataFrame) -> pd.DataFrame:
    idx = np.arange(len(df))
    gal, rest = train_test_split(idx, test_size=C.VAL_FRAC + C.TEST_FRAC,
                                 stratify=df["label"], random_state=C.SEED)
    val, test = train_test_split(rest, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
                                 stratify=df["label"].iloc[rest], random_state=C.SEED)
    df = df.copy()
    df["role"] = ""
    df.loc[gal, "role"] = "gallery"
    df.loc[val, "role"] = "val"
    df.loc[test, "role"] = "test"
    return df


def save_sample_grid(df: pd.DataFrame, n: int = 50, cols: int = 10) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.RandomState(C.SEED)
    pick = df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.7))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (_, r) in zip(np.ravel(axes), pick.iterrows()):
        with Image.open(C.ROOT / r["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(r["breed"][:14], fontsize=6)
    fig.suptitle("50 random samples (15 selected breeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "samples_grid.png", dpi=150)
    plt.close(fig)


def main() -> None:
    C.seed_everything()
    C.make_dirs()
    breeds = select_breeds()
    df = assign_roles(build_table(breeds))
    df.to_csv(C.SPLIT_CSV, index=False)

    summary = df.pivot_table(index="breed", columns="role", values="path", aggfunc="count", fill_value=0)
    summary["total"] = summary.sum(axis=1)
    summary.loc["TOTAL"] = summary.sum()
    summary = summary[["gallery", "val", "test", "total"]].astype(int)
    summary.to_csv(C.TABLES_DIR / "dataset_summary.csv")
    save_sample_grid(df)

    print(f"Selected breeds ({len(breeds)}):")
    for b in breeds:
        print("  ", b)
    print(summary.to_string())
    print(f"Saved {C.SPLIT_CSV}")


if __name__ == "__main__":
    main()
