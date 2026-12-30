# Copyright (c) 2026 Janat Yasser. MIT License, see LICENSE.
"""Three checks behind the five-draw result. Uses only the saved predictions and the split files.

  1. Leaked or not: inside each leaky validation set, balanced accuracy on the photos that have a
     sibling in training and on those that don't. Lesions photographed more than once could simply
     be easier, so the honest models are scored on the same two kinds of photo (more than one
     photo of the lesion, or only one) as a control: none of theirs has a sibling in training.
  2. The gap without the vascular class, which has only 20 validation photos.
  3. The training round each run kept, and how many distinct lesions it was trained on.

    python draws_checks.py   -> results/draws_checks.json
"""
import json

import numpy as np
import pandas as pd

from common import CLASSES, DRAWS, RESULTS, SPLITS, save_json
from step6_draws import KINDS, compare

VASC = CLASSES.index("VASC")


def recalls(y, pred):
    return np.array([(pred[y == c] == c).mean() for c in range(len(CLASSES))])


def one_run(kind, d):
    name = f"{kind}_d{d}"
    z = np.load(RESULTS / f"{name}_predictions.npz", allow_pickle=True)   # our own files; image names are stored as objects
    m = json.loads((RESULTS / f"{name}_metrics.json").read_text())
    s = pd.read_csv(SPLITS / f"{name}.csv")
    val, train = s[s.split == "val"], s[s.split == "train"]
    y, pred = z["val_y"], z["val_logits"].argmax(1)
    assert (val.label.values == y).all(), f"{name}: validation order must match the split file"
    repeated = val.lesion_id.map(s.lesion_id.value_counts()).values > 1
    leaked = val.lesion_id.isin(set(train.lesion_id)).values
    group = leaked if kind == "image" else repeated
    on_val, on_test = recalls(y, pred), recalls(z["test_y"], z["test_logits"].argmax(1))
    assert abs(on_val.mean() - m["validation"]["balanced_accuracy"]) < 1e-9, f"{name}: metrics and predictions differ"
    gap = on_val - on_test
    return {"draw": d, "best_epoch": m["best_epoch"], "train_images": len(train), "train_lesions": int(train.lesion_id.nunique()),
            "val_vascular_images": int((y == VASC).sum()), "leaked_images": int(leaked.sum()),
            "in_group": float(recalls(y[group], pred[group]).mean()), "not_in_group": float(recalls(y[~group], pred[~group]).mean()),
            "gap": float(gap.mean()), "gap_without_vascular": float(np.delete(gap, VASC).mean())}


def main():
    rows = {k: [one_run(k, d) for d in DRAWS] for k in KINDS}
    mean = {k: {q: float(np.mean([r[q] for r in rows[k]])) for q in rows[k][0] if q != "draw"} for k in KINDS}
    effect = {q: compare([r[q] for r in rows["image"]], [r[q] for r in rows["lesion"]])
              for q in ["gap", "gap_without_vascular", "best_epoch"]}
    out = {"note": "in_group: image split = photos with a sibling in training; lesion split = photos of a lesion with "
                   "more than one photo (none of them in training)",
           "runs": rows, "mean": mean, "image_minus_lesion": effect}
    save_json(out, RESULTS / "draws_checks.json")
    print(json.dumps({"mean": mean, "image_minus_lesion": effect}, indent=1))
    for k in KINDS:
        for r in rows[k]:
            print(k, {q: round(v, 3) for q, v in r.items()})


if __name__ == "__main__":
    main()
