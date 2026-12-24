# Copyright (c) 2026 Janat Yasser. MIT License, see LICENSE.
"""
Step 2: train/validation splits of the 10,015 training images.

  splits/lesion.csv  The honest one. Whole lesions go to one side, so no
                     validation image has a sibling photo in training.
  splits/image.csv   The leaky one most tutorials use: a random split by
                     image. Kept only to measure how much it flatters the
                     validation score.

    python step2_splits.py            # the original pair, seed 42
    python step2_splits.py --draws    # five fresh pairs: splits/lesion_d0.csv ... image_d4.csv

All put ~15% of images in validation. The official test set is never
touched here.

The CSVs in the repo are the reference; there is no need to re-run this.
scikit-learn 1.8 fixed a bug that made StratifiedGroupKFold(shuffle=True)
lose its stratification, so the same seed gives different lesion splits
before and after it. The original pair was drawn before the fix: its lesion
split keeps lesions whole but matches the class mix only loosely. The five
draws were made after the fix, so both kinds of split are stratified.
The script refuses to run with the wrong version rather than quietly
replacing the reference files.
"""
import argparse
import sys

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from common import DRAWS, RAW, SPLITS, save_json, read_ground_truth

SEED = 42


def make_pair(df, seed):
    """One lesion-level and one image-level split with the same validation size."""
    # Lesion-level: 1 fold of a 7-fold stratified group split is ~14-15% of images
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(df, df["label"], groups=df["lesion_id"]))
    lesion = df.copy()
    lesion["split"] = "train"
    lesion.loc[lesion.index[val_idx], "split"] = "val"

    # Image-level (leaky): same validation size, stratified by class, ignoring lesions
    _, va = train_test_split(df.index, test_size=len(val_idx), stratify=df["label"], random_state=seed)
    image = df.copy()
    image["split"] = "train"
    image.loc[va, "split"] = "val"
    return lesion, image


def describe(s):
    train_lesions = set(s.loc[s.split == "train", "lesion_id"])
    val = s[s.split == "val"]
    leaked = val["lesion_id"].isin(train_lesions)
    return {
        "train_images": int((s.split == "train").sum()),
        "val_images": int(len(val)),
        "val_images_whose_lesion_is_also_in_train": int(leaked.sum()),
        "share_leaked": round(float(leaked.mean()), 4),
        "val_class_counts": val["label"].value_counts().sort_index().tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draws", action="store_true", help="draw the five fresh pairs instead of the original one")
    args = p.parse_args()

    fixed = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)
    if fixed != args.draws:
        sys.exit(f"scikit-learn {sklearn.__version__} would not reproduce these splits: "
                 f"{'the five draws need >=1.8' if args.draws else 'the original pair needs <1.8'}. "
                 "Use the CSVs already in splits/.")

    SPLITS.mkdir(exist_ok=True)
    df = read_ground_truth(RAW / "ISIC2018_Task3_Training_GroundTruth.csv")
    groups = pd.read_csv(RAW / "ISIC2018_Task3_Training_LesionGroupings.csv")
    df = df.merge(groups[["image", "lesion_id"]], on="image", validate="one_to_one")

    pairs = {f"_d{d}": d for d in DRAWS} if args.draws else {"": SEED}
    report = {}
    for suffix, seed in pairs.items():
        for kind, s in zip(["lesion", "image"], make_pair(df, seed)):
            s.to_csv(SPLITS / f"{kind}{suffix}.csv", index=False)
            report[f"{kind}{suffix}"] = describe(s)
        assert report[f"lesion{suffix}"]["val_images_whose_lesion_is_also_in_train"] == 0
    save_json(report, SPLITS / ("draws_report.json" if args.draws else "splits_report.json"))
    for k, v in report.items():
        print(f"{k:9s} train {v['train_images']:5d}  val {v['val_images']:5d}  "
              f"val images with a sibling in train: {v['val_images_whose_lesion_is_also_in_train']} ({v['share_leaked']:.1%})")
    print("SPLITS FINISHED", flush=True)


if __name__ == "__main__":
    main()
