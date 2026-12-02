"""
Write the English subtask 3 paragraphs in the layout of the multitask toolkit (`python -m multitask`), plus dataset
files that describe them.

Data, in clean/toolkit/: the toolkit needs labelled train, val and test files, but SemEval's test has no gold labels.
So, as in test_single_multilabel_multitask/compare_task_structures.py, validation is a set of whole articles held out
of train (the same articles: that script's split_by_article is reused) and dev is the test split.

Tasks: the 19 techniques that occur in English (4 of the 23 never do). Task names replace "-" with "_", since they
become layer names. Three dataset files in toolkit/ differ only in the task groups, which set the model's branches:
  semeval_techniques_by_category.yaml  one group per category of the task's taxonomy (the theory tree)
  semeval_techniques_core.yaml         the four techniques that co-occur most share a group (label_correlations.ipynb);
                                       every other technique has a group of its own
  semeval_techniques_flat.yaml         one group for every task (no tree)

Run with the top-level multitask environment (it needs scikit-learn):
  python 03_toolkit.py
"""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "test_single_multilabel_multitask"))
import compare_task_structures as cts  # noqa: E402

DATA_DIR = HERE / "clean" / "toolkit"
TOOLKIT_DIR = HERE / "toolkit"
KEEP_COLUMNS = ["article_id", "paragraph_id", "text"]


def task_name(technique):
    return technique.replace("-", "_")


def group_name(label):
    return task_name(label).lower().replace(" ", "_")


def groups(techniques):
    """{variant: {technique: group}} and a line describing each variant."""
    return {
        "by_category": {t: group_name(cts.CATEGORY[t]) for t in techniques},
        "core": {t: "core" if t in cts.CORE else group_name(t) for t in techniques},
        "flat": {t: "all" for t in techniques},
    }


DESCRIPTIONS = {
    "by_category": "Groups: one per category of the task's taxonomy (Piskorski et al. 2023).",
    "core": "Groups: " + ", ".join(cts.CORE) + " share one; every other technique has its own.",
    "flat": "Groups: one for every task (no tree).",
}


if __name__ == "__main__":
    techniques, fit, val, dev = cts.load_splits()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TOOLKIT_DIR.mkdir(exist_ok=True)
    for split, df in {"train": fit, "val": val, "test": dev}.items():
        df[KEEP_COLUMNS + techniques].to_csv(DATA_DIR / f"semeval_{split}.csv", index=False)

    header = (
        "SemEval 2023 Task 3, English subtask 3: persuasion techniques per paragraph. Written by ../03_toolkit.py:\n"
        "edit that, not this. Test is SemEval's dev split (test has no gold labels); val is held-out train articles.\n"
        "The toolkit scores weighted F1 and AUC per technique. The official SemEval score (micro-F1 over the 23\n"
        "techniques) can be computed from predictions.npz with the scorer in semeval2023task3bundle-v4/scorers.\n"
    )
    for variant, group_of in groups(techniques).items():
        spec = {
            "name": f"semeval_techniques_{variant}",
            "data_dir": "../clean/toolkit",
            "files": {split: f"semeval_{split}.csv" for split in ["train", "val", "test"]},
            "text_column": "text",
            "tasks": [{"name": task_name(t), "column": t, "group": group_of[t]} for t in techniques],
            "labels": {task_name(t): t.replace("_", " ") for t in techniques},
        }
        with open(TOOLKIT_DIR / f"semeval_techniques_{variant}.yaml", "w") as f:
            f.write("".join(f"# {line}\n" for line in (header + DESCRIPTIONS[variant]).splitlines()))
            yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True, width=120)

    print(f"Rows: {len(fit)} train, {len(val)} val, {len(dev)} test (SemEval dev). Wrote them to {DATA_DIR}")
    print("Positives per technique (train / val / test):")
    for t in techniques:
        print(f"  {t:<34} {int(fit[t].sum()):>5} {int(val[t].sum()):>4} {int(dev[t].sum()):>4}")
    print(f"Wrote {', '.join(f'semeval_techniques_{v}.yaml' for v in DESCRIPTIONS)} to {TOOLKIT_DIR}")
