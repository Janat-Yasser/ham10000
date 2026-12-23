# Copyright (c) 2026 Janat Yasser. MIT License, see LICENSE.
"""
Step 6: does the leak's effect survive redrawing the split?

Steps 2-5 vary the training seed but draw each split once. Here each kind of
split is drawn five times and one model is trained per draw, always with the
same training seed, so the split is what varies. This step reports:
  - the validation-minus-test gap (balanced accuracy) of every draw,
  - its mean, standard deviation and range for each kind of split,
  - the difference between the two mean gaps, with a 95% Welch interval and
    an exact permutation test over all 252 ways to label the ten runs.

Draws are treated as independent, not paired: lesion draw 3 and image draw 3
share a number but not a partition. They all come from the same 10,015 images
and are scored on the same test set, so the interval covers the luck of the
split (and training noise), not a different dataset or test set.

    python step6_draws.py    ->  results/draws_summary.md, .json, results/draws_gap.png
"""
import json
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import DRAWS, DRAWS_TRAIN_SEED, RESULTS, SPLITS, save_json

KINDS = ["lesion", "image"]
LABEL = {"lesion": "Split by lesion (honest)", "image": "Split by image (leaky)"}
COLOR = {"lesion": "#3d5a80", "image": "#ee6c4d"}


def load(results=RESULTS, splits=SPLITS):
    """Per kind, one row per draw. Stops if any run is missing or was trained differently."""
    report = json.loads((splits / "draws_report.json").read_text())
    missing = [f"{k}_d{d}" for d in DRAWS for k in KINDS if not (results / f"{k}_d{d}_metrics.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(KINDS) * len(DRAWS)} runs missing: {', '.join(missing)}")
    rows, recipes = {k: [] for k in KINDS}, set()
    for k in KINDS:
        for d in DRAWS:
            name = f"{k}_d{d}"
            m = json.loads((results / f"{name}_metrics.json").read_text())
            assert m["split"] == name and m["n_val"] == report[name]["val_images"], f"{name}: metrics are not from this split"
            assert m["seed"] == DRAWS_TRAIN_SEED, f"{name}: trained with seed {m['seed']}, expected {DRAWS_TRAIN_SEED}"
            recipes.add((m["epochs"], m["n_test"]))
            val, test = m["validation"]["balanced_accuracy"], m["test"]["balanced_accuracy"]
            rows[k].append({"draw": d, "share_leaked": report[name]["share_leaked"], "validation": val, "test": test,
                            "gap": val - test, "test_macro_auc": m["test"]["macro_auc"],
                            "test_melanoma_auc": m["test"]["melanoma_auc"],
                            "test_melanoma_sensitivity": m["test"]["melanoma_sensitivity"],
                            "test_melanoma_specificity": m["test"]["melanoma_specificity"],
                            "test_ece_after": m["test_ece_after"]})
    assert len(recipes) == 1, f"runs differ in epochs or test images: {recipes}"
    return rows


def spread(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}


def compare(image, lesion):
    """Difference of means (image - lesion): Welch 95% interval and exact two-sided permutation p."""
    image, lesion = np.asarray(image, float), np.asarray(lesion, float)
    diff = image.mean() - lesion.mean()
    ci = stats.ttest_ind(image, lesion, equal_var=False).confidence_interval(0.95)
    pooled = np.concatenate([image, lesion])
    perms = []
    for idx in combinations(range(len(pooled)), len(image)):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        perms.append(pooled[mask].mean() - pooled[~mask].mean())
    p = float(np.mean(np.abs(perms) >= abs(diff) - 1e-12))
    return {"difference": float(diff), "ci95": [float(ci.low), float(ci.high)], "permutation_p": p}


def main():
    rows = load()
    keys = [k for k in rows["lesion"][0] if k != "draw"]
    summary = {kind: {k: spread([r[k] for r in rows[kind]]) for k in keys} for kind in KINDS}
    effect = {k: compare([r[k] for r in rows["image"]], [r[k] for r in rows["lesion"]]) for k in ["validation", "test", "gap"]}
    save_json({"train_seed": DRAWS_TRAIN_SEED, "draws": rows, "summary": summary, "image_minus_lesion": effect},
              RESULTS / "draws_summary.json")

    def cell(kind, k):
        s = summary[kind][k]
        return f"{s['mean']:.3f} ± {s['std']:.3f} ({s['min']:.3f} to {s['max']:.3f})"

    names = {"share_leaked": "Validation images with a sibling in training (share)",
             "validation": "Validation balanced accuracy", "test": "**Test** balanced accuracy",
             "gap": "**Validation − test gap**", "test_macro_auc": "Test macro AUC", "test_melanoma_auc": "Test melanoma AUC",
             "test_melanoma_sensitivity": "Test melanoma sensitivity (val-chosen 90%-spec threshold)",
             "test_melanoma_specificity": "…achieved test specificity", "test_ece_after": "Test ECE after temperature scaling"}
    g = effect["gap"]
    lo, hi = summary["image"]["gap"]["min"], summary["lesion"]["gap"]["max"]
    lines = ["# HAM10000: does the effect survive redrawing the split?", "",
             f"Five draws of each split, one model per draw, training seed {DRAWS_TRAIN_SEED} throughout. "
             "Mean ± std over draws (min to max).", "",
             f"| | {LABEL['lesion']} | {LABEL['image']} |", "|---|---|---|",
             *[f"| {names[k]} | {cell('lesion', k)} | {cell('image', k)} |" for k in keys], "",
             "| Draw | Lesion: validation, test, gap | Image: validation, test, gap |", "|---|---|---|",
             *["| {} | {} | {} |".format(a["draw"], *[f"{r['validation']:.3f}, {r['test']:.3f}, {r['gap']:+.3f}" for r in (a, b)])
               for a, b in zip(rows["lesion"], rows["image"])], "",
             f"- **Extra gap from the leaky split:** {g['difference']:+.3f} (95% CI {g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f}; "
             f"exact permutation p = {g['permutation_p']:.3f}, smallest possible with five draws each 0.008).",
             "- " + (f"Every leaky draw has a larger gap than every honest draw (smallest leaky {lo:.3f}, largest honest {hi:.3f})."
                     if lo > hi else f"The gaps overlap between the two kinds of split (smallest leaky {lo:.3f}, largest honest {hi:.3f})."),
             f"- Difference on validation {effect['validation']['difference']:+.3f}, on test {effect['test']['difference']:+.3f} "
             f"(95% CI {effect['test']['ci95'][0]:+.3f} to {effect['test']['ci95'][1]:+.3f}), image minus lesion."]
    (RESULTS / "draws_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for y, kind in enumerate(KINDS):
        gaps = [r["gap"] for r in rows[kind]]
        ax.plot(gaps, [y] * len(gaps), "o", color=COLOR[kind], alpha=0.75, ms=8)
        ax.plot([np.mean(gaps)] * 2, [y - 0.22, y + 0.22], color=COLOR[kind], lw=2)
    ax.axvline(0, color="#999", lw=1, ls="--")
    ax.set_yticks(range(len(KINDS)), [LABEL[k] for k in KINDS], fontsize=9)
    ax.set_ylim(-0.6, len(KINDS) - 0.4)
    ax.set_xlabel("validation − test balanced accuracy, one dot per draw", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "draws_gap.png", dpi=200)
    print("\n".join(lines))
    print("DRAWS FINISHED", flush=True)


if __name__ == "__main__":
    main()
