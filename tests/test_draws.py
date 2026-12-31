# Copyright (c) 2026 Janat Yasser. MIT License, see LICENSE.
"""Checks on the split files, step 6's arithmetic and the saved draw checks. No images or GPU needed.

    python -m pytest tests
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import draws_checks  # noqa: E402
import step6_draws as s6  # noqa: E402
from common import DRAWS, RESULTS, SPLITS  # noqa: E402

PAIRS = [("lesion", "image")] + [(f"lesion_d{d}", f"image_d{d}") for d in DRAWS]


def read(name):
    return pd.read_csv(SPLITS / f"{name}.csv")


def leaked(s):
    val = s[s.split == "val"]
    return int(val.lesion_id.isin(set(s.loc[s.split == "train", "lesion_id"])).sum())


@pytest.mark.parametrize("lesion,image", PAIRS)
def test_pair(lesion, image):
    a, b = read(lesion), read(image)
    assert len(a) == 10015 and a.image.is_unique and a.image.equals(b.image)
    assert set(a.split) == set(b.split) == {"train", "val"}
    assert (a.split == "val").sum() == (b.split == "val").sum()
    assert leaked(a) == 0 and leaked(b) > 500


def test_draws_are_stratified_and_distinct():
    names = [n for pair in PAIRS[1:] for n in pair]
    vals = {n: read(n).query("split == 'val'") for n in names}
    counts = np.array([np.bincount(v.label, minlength=7) for v in vals.values()])
    assert (np.ptp(counts, axis=0) <= 2).all()
    for a, b in itertools.combinations(names, 2):
        assert len(set(vals[a].image) & set(vals[b].image)) < 0.25 * len(vals[a])


def test_report_matches_files():
    report = json.loads((SPLITS / "draws_report.json").read_text())
    for n, r in report.items():
        s = read(n)
        assert r["val_images"] == (s.split == "val").sum()
        assert r["val_images_whose_lesion_is_also_in_train"] == leaked(s)


def test_compare():
    r = s6.compare([5, 6, 7, 8, 9], [0, 1, 2, 3, 4])
    assert r["difference"] == 5 and r["permutation_p"] == pytest.approx(2 / 252)
    assert r["ci95"][0] == pytest.approx(5 - 2.306, abs=1e-3)   # t(8), standard error 1
    assert s6.compare([1, 2, 3], [1, 2, 3])["permutation_p"] == 1


def test_load_refuses_missing_and_mismatched_runs(tmp_path):
    with pytest.raises(SystemExit, match="10 of 10"):
        s6.load(results=tmp_path)
    report = json.loads((SPLITS / "draws_report.json").read_text())
    m = {k: 0.5 for k in ["balanced_accuracy", "macro_auc", "melanoma_auc", "melanoma_sensitivity", "melanoma_specificity"]}
    for n, r in report.items():
        (tmp_path / f"{n}_metrics.json").write_text(json.dumps(
            {"split": n, "seed": 42, "epochs": 20, "n_val": r["val_images"], "n_test": 1512, "validation": m, "test": m, "test_ece_after": 0.1}))
    assert s6.load(results=tmp_path)["image"][4]["gap"] == 0
    f = tmp_path / "image_d0_metrics.json"
    f.write_text(f.read_text().replace('"seed": 42', '"seed": 1'))
    with pytest.raises(AssertionError, match="seed"):
        s6.load(results=tmp_path)


def test_draw_checks_match_saved_results():
    saved = json.loads((RESULTS / "draws_checks.json").read_text())["runs"]
    for kind in s6.KINDS:
        for d in DRAWS:
            assert draws_checks.one_run(kind, d) == pytest.approx(saved[kind][d])
