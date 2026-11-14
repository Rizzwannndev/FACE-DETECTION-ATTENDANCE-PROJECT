"""Chooses K and the equalisation method WITHOUT looking at the test split.

The closed-set training split of each dataset is split again per identity
(60% fit / 40% validation, seed+1). Every combination is scored on that inner
validation set; the test split is never used. The Gaussian filter, 50x50 size
and PCA-95% are design choices of the paper and are not tuned here (their
effect is reported separately in ablation.csv).

Output: results/param_selection.csv
"""

import os
from dataclasses import replace

import numpy as np
import pandas as pd

import common as C
import pipeline as P
import eval_accuracy as A


def main():
    rows = []
    for name in ("orl", "lfw"):
        _, y, _ = A.dataset(name)
        tr, _ = C.closed_split(y, A.PROTOCOL[name]["closed_train"])
        fit_rel, val_rel = C.closed_split(y[tr], 0.6, seed=C.SEED + 1)
        fit, val = tr[fit_rel], tr[val_rel]
        for eq in ("he", "clahe"):
            for k in (1, 2, 3, 5, 7):
                cfg = replace(P.OPTIMIZED, name="select", equalization=eq, k=k)
                X, _ = A.features(name, cfg)
                rec = P.Recognizer(cfg).fit(X[fit], y[fit])
                pred, _ = rec.predict_with_distance(X[val])
                rows.append({"dataset": name, "equalization": eq, "k": k,
                             "inner_val_acc": float((pred == y[val]).mean()),
                             "n_fit": len(fit), "n_val": len(val)})
    df = pd.DataFrame(rows)
    mean = df.groupby(["equalization", "k"]).inner_val_acc.mean().rename("mean_over_datasets")
    df = df.merge(mean.reset_index(), on=["equalization", "k"])
    df.to_csv(os.path.join(C.RESULTS, "param_selection.csv"), index=False)
    print(df.pivot_table(index=["equalization", "k"], columns="dataset", values="inner_val_acc").assign(
        mean=mean).round(4).to_string())
    best = mean.idxmax()
    print("best (equalization, k):", best)
    print("Note: with distance weighting K=1 and K=2 always give the same label (the nearer of two "
          "neighbours outweighs the other), so they tie; K=2 is used (matches the paper, and the "
          "rejection distance averages two neighbours).")


if __name__ == "__main__":
    main()
