# SemEval toolkit smoke test (2 Dec 2026)

A check that the toolkit trains end to end on the 19 English technique tasks before the GPU grid
(`run_toolkit.sbatch`) is submitted. **The scores are not results:** one epoch, 128 word pieces, on CPU.

## What was run

Midway3, interactive CPU session (`sinteractive --partition=ssd`, 8 CPUs, 16 GB, GPU hidden with
`CUDA_VISIBLE_DEVICES=""`), from this folder, after `python ../03_toolkit.py`:

```bash
python -m multitask train --data semeval_techniques_by_category.yaml --out smoke/by_category \
  --method famo_consf1_m5 --stage2 --stop-metric auc --seeds 42 --epochs 1 --max-length 128
```

`--max-length 128` only made the CPU test faster; the grid uses the default 512. The single-task smoke command
(`--method single_task --tasks Loaded_Language,Doubt`) is not recorded here.

## What it shows

- **The pipeline works:** the 19 tasks in six category branches load, train with FAMO + consistency, go through frozen
  stage 2 (both learning rates; the output below is the 3e-5 pass), and write `result.json` and `predictions.npz` (76
  arrays). The toolkit's own stage-2 check passed: `frozen weights unchanged: True; every variable outside the trained
  blocks unchanged: True`.
- **Weighted F1 is misleading for rare techniques.** Stage 2 picks each task's epoch by validation weighted F1, which
  rewards predicting "no": mean test F1 goes from 73.5 to 86.9 while mean test AUC goes from 60.5 to 65.3. Some tasks
  show it plainly: Red Herring 97.3 F1 with AUC 68.0; Appeal to Popularity 88.9 F1 with AUC 43.8 (below chance).
  Compare structures on AUC and on the official SemEval micro-F1 computed from `predictions.npz`.
- **One epoch has not learned much:** mean test AUC is 60.5 (65.3 after stage 2).
- Logs also show `Local rendezvous is aborting with status: OUT_OF_RANGE: End of sequence` after data passes. That is
  TensorFlow logging the normal end of a dataset iterator, not an error; training continues after it.

## Output

```
Wrote smoke/by_category/famo_consf1_m5_stage2_s42/predictions_stage2_lr3e-5_predictions.npz (76 arrays)
Stage 2 lr 3e-5: assembled val F1 78.65 test F1 83.76  (stage 1: 68.63 / 73.51); chosen epochs {'Appeal_to_Authority': 0, 'Appeal_to_Popularity': 10, 'Appeal_to_Fear_Prejudice': 7, 'Flag_Waving': 9, 'Causal_Oversimplification': 0, 'False_Dilemma_No_Choice': 10, 'Straw_Man': 0, 'Red_Herring': 10, 'Whataboutism': 10, 'Slogans': 10, 'Conversation_Killer': 3, 'Loaded_Language': 7, 'Repetition': 0, 'Exaggeration_Minimisation': 1, 'Obfuscation_Vagueness_Confusion': 10, 'Name_Calling_Labeling': 10, 'Doubt': 7, 'Guilt_by_Association': 5, 'Appeal_to_Hypocrisy': 7}
Stage 2: frozen weights unchanged: True; every variable outside the trained blocks unchanged: True
Wrote smoke/by_category/famo_consf1_m5_stage2_s42/result.json
Dataset         Setup                                       Seeds       Val F1  Test F1  Test AUC  Stage-2 test F1
semeval_techniq famo_consf1_m5_stage2                       42           68.63    73.51     60.49            86.93

== semeval_techniques_by_category / famo_consf1_m5_stage2 (seeds [42]): weighted F1 and AUC x100, mean±sd over seeds ==
Output                             Val F1    Test F1   Test AUC  S2 test F1 S2 test AUC
Appeal to Authority             80.15      85.35      62.91      85.35      62.91
Appeal to Popularity            42.11      50.41      44.30      88.88      43.75
Appeal to Fear-Prejudice        51.56      50.51      56.30      67.14      60.89
Flag Waving                     68.93      71.80      50.87      95.27      60.28
Causal Oversimplification       79.91      88.92      70.35      88.92      70.35
False Dilemma-No Choice         73.43      84.90      41.64      95.12      48.18
Straw Man                       80.86      87.35      70.76      98.71      72.18
Red Herring                     65.60      59.57      45.79      97.31      67.95
Whataboutism                    68.13      64.88      95.10      75.87      96.13
Slogans                         87.47      92.38      58.16      96.43      63.54
Conversation Killer             81.61      80.70      74.68      82.16      78.55
Loaded Language                 39.58      34.13      53.25      77.69      63.76
Repetition                      59.56      70.51      53.73      70.51      53.73
Exaggeration-Minimisation       54.22      67.16      65.00      85.95      66.11
Obfuscation-Vagueness-Confusi   86.57      91.45      59.02      96.89      65.12
Name Calling-Labeling           70.34      75.83      66.92      85.86      70.27
Doubt                           59.71      67.55      53.72      80.61      55.90
Guilt by Association            68.64      80.20      78.60      88.28      89.83
Appeal to Hypocrisy             85.57      93.15      48.19      94.74      50.37
Mean                            68.63      73.51      60.49      86.93      65.25
```
