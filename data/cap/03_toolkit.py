"""
Write dataset files that describe the CAP splits (clean/cap_{train,val,test}.csv, from 02_split.py) for the multitask
toolkit (`python -m multitask`, see the top-level README).

Each subtopic becomes a yes/no task, one vs rest. The toolkit binarises the subtopic column when it loads the file
("subtopic==X"), so the CSVs need no extra columns. Only subtopics with at least MIN_SUBTOPIC_TRAIN_ROWS train
sentences and MIN_SUBTOPIC_EVAL_ROWS val and test sentences become tasks. Sentences of the other subtopics stay in the
data as "no" for every task. Two files in toolkit/ differ only in the task groups, which set the model's branches:
  cap_subtopics_by_major.yaml  one group per major topic, so a major topic's subtopics share a branch (the codebook's
                               tree)
  cap_subtopics_flat.yaml      one group for every task (no tree)

The subtopic labels are mutually exclusive, so the toolkit's per-task weighted F1 is dominated by the "no" class. Read
AUC, and score subtopic and major topic as multiclass from a run's predictions.npz (argmax over the heads).

  python 03_toolkit.py
"""
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).parent
CLEAN_DIR = HERE / "clean"
TOOLKIT_DIR = HERE / "toolkit"
SPLITS = ["train", "val", "test"]

# Enough positives to train a head and to tune its cut-off on val. At 100 / 5 this keeps 162 of the 226 subtopics,
# which cover about 98% of train sentences.
MIN_SUBTOPIC_TRAIN_ROWS = 100
MIN_SUBTOPIC_EVAL_ROWS = 5

# CAP master codebook major topics (short names), used as group names
MAJOR_TOPICS = {
    0: "No policy content", 1: "Macroeconomics", 2: "Civil Rights", 3: "Health", 4: "Agriculture", 5: "Labor",
    6: "Education", 7: "Environment", 8: "Energy", 9: "Immigration", 10: "Transportation", 12: "Law and Crime",
    13: "Social Welfare", 14: "Housing", 15: "Domestic Commerce", 16: "Defense", 17: "Technology", 18: "Foreign Trade",
    19: "International Affairs", 20: "Government Operations", 21: "Public Lands", 23: "Culture",
}

VARIANTS = {
    "by_major": "Groups: one per CAP major topic, so subtopics of a major topic share a branch.",
    "flat": "Groups: one for every task (no tree). Compare with cap_subtopics_by_major.yaml.",
}


def load():
    # keep_default_na=False so sentences like "None" or "NA" stay text
    parts = [pd.read_csv(CLEAN_DIR / f"cap_{s}.csv", keep_default_na=False).assign(split=s) for s in SPLITS]
    return pd.concat(parts, ignore_index=True)


def group_name(major):
    return f"t{major:02d}_" + MAJOR_TOPICS[major].lower().replace(" ", "_")


def kept_subtopics(df):
    """Sentences per split of each subtopic that is a task, in code order."""
    counts = pd.crosstab(df["subtopic"], df["split"]).reindex(columns=SPLITS, fill_value=0)
    keep = (counts["train"] >= MIN_SUBTOPIC_TRAIN_ROWS) & (counts[["val", "test"]].min(axis=1) >= MIN_SUBTOPIC_EVAL_ROWS)
    return counts[keep]


def spec(variant, codes, major_of):
    return {
        "name": f"cap_subtopics_{variant}",
        "data_dir": "../clean",
        "files": {s: f"cap_{s}.csv" for s in SPLITS},
        "text_column": "text",
        "source_column": "country",
        "tasks": [
            {
                "name": f"sub_{code}",
                "column": "subtopic",
                "group": group_name(major_of[code]) if variant == "by_major" else "all",
                "binarize": f"=={code}",
            }
            for code in codes
        ],
        "labels": {f"sub_{code}": f"{MAJOR_TOPICS[major_of[code]]}: {code}" for code in codes},
    }


if __name__ == "__main__":
    df = load()
    counts = kept_subtopics(df)
    major_of = df.groupby("subtopic")["majortopic"].first()
    covered = df.loc[df["split"] == "train", "subtopic"].isin(counts.index).mean()

    header = (
        "CAP manifesto and platform sentences (UK, Ireland, US). Written by ../03_toolkit.py: edit that, not this.\n"
        "Each task is one subtopic against the rest, binarised from the subtopic column on load.\n"
        f"Tasks: the {len(counts)} of {df['subtopic'].nunique()} subtopics with at least {MIN_SUBTOPIC_TRAIN_ROWS} "
        f"train and {MIN_SUBTOPIC_EVAL_ROWS} val and test sentences ({covered:.1%} of train\n"
        "sentences). Sentences of other subtopics are 'no' for every task.\n"
        "Labels are mutually exclusive, so weighted F1 per task is dominated by the 'no' class: read AUC, and score\n"
        "the subtopic and major topic as multiclass from predictions.npz (argmax over the heads).\n"
    )
    TOOLKIT_DIR.mkdir(exist_ok=True)
    for variant, grouping in VARIANTS.items():
        with open(TOOLKIT_DIR / f"cap_subtopics_{variant}.yaml", "w") as f:
            f.write("".join(f"# {line}\n" for line in (header + grouping).splitlines()))
            yaml.safe_dump(spec(variant, counts.index, major_of), f, sort_keys=False, allow_unicode=True, width=120)

    print(
        f"Tasks: {len(counts)} of {df['subtopic'].nunique()} subtopics, in {major_of[counts.index].nunique()} major "
        f"topics, covering {covered:.1%} of train sentences"
    )
    print(f"Fewest sentences for a task: {counts.min().to_dict()}")
    print(f"Wrote {', '.join(f'cap_subtopics_{v}.yaml' for v in VARIANTS)} to {TOOLKIT_DIR}")
