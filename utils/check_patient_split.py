"""Check train/val/test splits for patient leakage.

Runs on img_labels_ALL.csv only (no images needed):
    python utils/check_patient_split.py

OLD = the per-image split used for the thesis results.
NEW = the patient-level split now used in the notebooks.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CSV = Path(__file__).resolve().parent.parent / "img_labels_ALL.csv"


def old_split(df):
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["score"])
    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df["score"])
    return train_df, val_df, test_df


def patient_split(df):
    test_df = df[df["train_test"] == 1]
    train_df = df[df["train_test"] == 0]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, val_idx = next(sgkf.split(train_df, train_df["score"], groups=train_df["Patient"]))
    return train_df.iloc[tr_idx], train_df.iloc[val_idx], test_df


def report(name, train_df, val_df, test_df):
    tr = set(train_df["Patient"])
    leak_test = test_df["Patient"].isin(tr)
    leak_val = val_df["Patient"].isin(tr)
    print(f"{name}: train {len(train_df)}, val {len(val_df)}, test {len(test_df)} images")
    print(f"  test images whose patient is also in train: {leak_test.sum()} ({leak_test.mean():.0%})")
    print(f"  val images whose patient is also in train:  {leak_val.sum()} ({leak_val.mean():.0%})")
    return leak_test.sum() + leak_val.sum()


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    df = df[df["score"] != 4.0]  # class 4 = bad images, dropped as in the notebooks
    report("OLD per-image split", *old_split(df))
    leaks = report("NEW patient split", *patient_split(df))
    assert leaks == 0, "patient leakage in NEW split"
    print("NEW split: no patient on more than one side.")
