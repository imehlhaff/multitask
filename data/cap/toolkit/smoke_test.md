# CAP toolkit smoke test (2 Dec 2026)

A check that the toolkit trains end to end on the CAP subtopic tasks before the GPU grid (`run_toolkit.sbatch`) is
submitted. **The scores are not results:** one epoch, UK sentences only, on CPU.

## What was run

Midway3, interactive CPU session (`sinteractive --partition=ssd`, 8 CPUs, 16 GB, GPU hidden with
`CUDA_VISIBLE_DEVICES=""`), from this folder, after `python ../02_split.py && python ../03_toolkit.py`:

```bash
python -m multitask train --data cap_subtopics_by_major.yaml --out smoke/by_major \
  --method famo_consf1_m5 --stage2 --stop-metric auc --max-length 64 --fast-batches 8 \
  --keep-sources uk --seeds 42 --epochs 1
```

The single-task smoke command (`--method single_task --tasks sub_105,sub_1201`) is not recorded here.

## What it shows

- **The pipeline works:** the 162 one-vs-rest subtopic tasks in 22 major-topic branches load, train with FAMO +
  consistency, go through frozen stage 2 (both learning rates; the output below is the 3e-5 pass), and write
  `result.json` and `predictions.npz` (648 arrays). The toolkit's own stage-2 check passed: `frozen weights unchanged:
  True; every variable outside the trained blocks unchanged: True`.
- **NaN AUCs come from `--keep-sources uk`, not from a bug.** 16 of the 162 subtopics have no UK sentence in val or test
  (or only one class there), so their AUC is undefined, and the mean AUC is NaN as a result. Several of them show 100
  F1, which is just "no" for every UK row. The real runs use all three countries; `03_toolkit.py` requires at least 5
  val and 5 test sentences per subtopic over all of them.
- **Weighted F1 is not a usable score here.** Each subtopic is "no" for nearly every sentence, so weighted F1 mostly
  measures the "no" class, and stage 2 (which picks each task's epoch by validation weighted F1) inflates it: the mean
  goes from 63.9 to 81.4 while mean AUC barely moves (stage 1 54.5, stage 2 58.5 over the 146 tasks with an AUC). Some
  tasks show it plainly, e.g. Agriculture 401: stage-2 F1 98.2 with AUC 6.9. Compare structures on AUC and on
  multiclass subtopic and major-topic accuracy and macro-F1 from `predictions.npz` (argmax over the heads).
- **One epoch has not learned much:** mean test AUC is 54.5, close to chance (50).

## Output

```
============================================================
Evaluation Results
============================================================
Classification (averaged over classification tasks):
  ACCURACY            : 0.6742
  PRECISION           : 0.9894
  RECALL              : 0.6742
  F1                  : 0.7705
  AUC                 : nan
  AVERAGE_PRECISION   : 0.0134
============================================================

Wrote smoke/by_major/famo_consf1_m5_only-uk_stage2_s42/predictions_stage2_lr3e-5_predictions.npz (648 arrays)
Stage 2 lr 3e-5: assembled val F1 77.45 test F1 77.05  (stage 1: 64.45 / 63.90); chosen epochs {...}
Stage 2: frozen weights unchanged: True; every variable outside the trained blocks unchanged: True
Wrote smoke/by_major/famo_consf1_m5_only-uk_stage2_s42/result.json
Dataset         Setup                                       Seeds       Val F1  Test F1  Test AUC  Stage-2 test F1
cap_subtopics_b famo_consf1_m5_only-uk_stage2               42           64.45    63.90       nan            81.38

== cap_subtopics_by_major / famo_consf1_m5_only-uk_stage2 (seeds [42]): weighted F1 and AUC x100, mean±sd over seeds ==
Output                             Val F1    Test F1   Test AUC  S2 test F1 S2 test AUC
No policy content: 0            32.57      31.25      59.65      80.56      81.42
Macroeconomics: 100              2.65       6.45      46.03      95.06      52.33
Macroeconomics: 101             72.13      71.58      65.65      71.58      65.65
Macroeconomics: 103             58.02      60.60      36.69      69.89      40.43
Macroeconomics: 104             47.75      48.51      32.48      81.13      73.49
Macroeconomics: 105              5.05       6.48      56.92      84.72      57.49
Macroeconomics: 107             73.00      71.47      64.66      80.97      71.82
Macroeconomics: 108             76.61      78.75      49.37      87.31      59.81
Civil Rights: 200               10.91      13.31      56.48      22.85      56.59
Civil Rights: 201               66.20      63.75      40.82      80.58      45.17
Civil Rights: 202                8.47      11.31      54.02      81.91      43.56
Civil Rights: 204               16.86      17.55      61.89      59.29      67.26
Civil Rights: 205               88.53      86.95      64.39      92.00      71.41
Civil Rights: 206              100.00      99.86      33.67      99.86      33.67
Civil Rights: 207               70.84      67.97      68.92      79.45      73.91
Civil Rights: 208               75.47      74.29      73.32      94.26      72.56
Civil Rights: 299              100.00     100.00        nan     100.00        nan
Health: 300                     70.36      66.89      48.80      78.76      50.76
Health: 301                     32.81      34.09      59.26      81.92      56.62
Health: 302                     70.29      66.03        nan      72.59        nan
Health: 322                    100.00      99.58      59.65      99.58      59.65
Health: 323                     78.21      76.54      49.82      87.53      66.14
Health: 325                     53.96      57.39      49.56      97.91      33.00
Health: 331                     61.47      55.42      57.82      56.39      59.18
Health: 332                     49.98      47.50      57.48      77.81      63.61
Health: 333                     52.76      48.70      62.76      62.43      58.61
Health: 334                     48.95      48.93      50.81      89.30      60.89
Health: 335                    100.00      99.95      60.64      99.95      60.64
Health: 342                    100.00      99.35      53.64      99.35      53.64
Health: 398                    100.00      99.72      76.08      99.72      76.08
Health: 399                     89.41      88.60      36.11      88.87      33.48
Agriculture: 400                36.01      32.03      59.43      32.03      59.43
Agriculture: 401                24.78      24.85      13.82      98.15       6.91
Agriculture: 402                64.75      61.05      48.69      81.65      58.83
Agriculture: 403                44.82      44.60      57.68      72.54      33.90
Agriculture: 405                75.49      75.51      70.15      93.71      52.28
Agriculture: 408                90.57      88.71      64.31      95.51      75.48
Agriculture: 499               100.00     100.00        nan     100.00        nan
Labor: 500                      59.27      64.80      58.44      89.36      59.90
Labor: 501                      55.83      52.98      69.67      78.79      77.81
Labor: 502                      61.96      65.57      62.22      76.82      59.14
Labor: 503                      50.02      51.63      43.53      65.84      48.33
Labor: 504                      33.02      32.91      54.93      82.13      66.02
Labor: 505                       0.00       0.00        nan     100.00        nan
Labor: 506                      39.12      34.60        nan      71.67        nan
Education: 600                  71.18      69.64      68.89      87.92      78.00
Education: 601                  98.00      97.82      35.83      97.82      35.83
Education: 602                  85.15      84.53      76.46      84.53      76.46
Education: 603                  97.24      96.08      40.61      96.08      40.61
Education: 604                  97.48      96.38      43.34      96.38      43.34
Education: 606                  80.99      81.27      44.36      90.54      66.28
Education: 607                  19.41      17.02      26.59      81.79      38.13
Education: 699                 100.00     100.00        nan     100.00        nan
Environment: 700                71.88      68.36      60.28      81.98      75.18
Environment: 701                97.25      97.27      31.80      97.53      32.92
Environment: 703                80.05      80.03       7.16      98.82      56.28
Environment: 704                87.26      84.37       5.36      86.81       7.97
Environment: 705                88.49      87.99      69.18      87.99      69.18
Environment: 707                73.97      73.15      68.57      75.46      69.99
Environment: 709                90.52      88.79      58.66      88.79      58.66
Environment: 711                92.43      92.89      49.57      92.89      49.57
Energy: 800                     57.21      54.49      71.71      86.87      71.58
Energy: 801                     71.87      70.16      75.62      83.53      79.03
Energy: 802                      4.47       5.16      60.13      13.69      59.13
Energy: 803                      5.47       9.49      39.74      75.22      64.87
Energy: 805                     61.92      63.06      40.08      63.06      40.08
Energy: 806                     95.80      93.99      83.05      95.03      85.37
Energy: 807                     43.80      46.09      34.69      46.09      34.69
Immigration: 900                61.31      58.68      52.67      91.04      58.97
Transportation: 1000            74.40      67.23      64.16      73.84      66.66
Transportation: 1001            74.93      72.99      44.23      91.47      54.96
Transportation: 1002            85.91      84.94      59.43      91.72      60.67
Transportation: 1003            61.25      58.32      85.41      82.20      84.95
Transportation: 1005            57.81      52.30      72.84      79.23      77.07
Transportation: 1007            23.37      25.62      64.71      67.70      73.23
Transportation: 1010            65.06      63.67        nan      91.76        nan
Law and Crime: 1200             77.86      76.40      57.21      80.48      65.76
Law and Crime: 1201             55.63      58.21      65.37      71.30      75.06
Law and Crime: 1202             69.68      67.12      64.91      96.63      75.27
Law and Crime: 1203             83.90      83.74      62.39      87.81      72.32
Law and Crime: 1204             73.01      71.34      44.17      85.05      65.77
Law and Crime: 1205             71.69      70.51      73.18      90.80      76.27
Law and Crime: 1206             71.78      68.88      22.73      80.92      20.43
Law and Crime: 1207            100.00     100.00        nan     100.00        nan
Law and Crime: 1208             33.31      29.44      45.26      35.53      49.09
Law and Crime: 1210             43.15      47.14      42.67      87.85      77.39
Law and Crime: 1211             42.47      38.74      67.81      57.46      83.57
Law and Crime: 1299            100.00      99.72      24.57      99.72      24.57
Social Welfare: 1300            70.05      68.97      46.84      88.04      54.98
Social Welfare: 1302            85.75      84.90      56.74      84.90      56.74
Social Welfare: 1303            56.78      57.68      59.61      57.68      59.61
Social Welfare: 1304            98.15      98.06      38.79      98.06      38.79
Social Welfare: 1305            80.41      83.33      72.50      89.86      78.68
Social Welfare: 1308           100.00      98.93      49.33      98.93      49.33
Housing: 1400                   79.74      80.38      68.01      81.76      67.89
Housing: 1401                   67.25      68.20      58.54      84.49      69.27
Housing: 1403                   67.40      68.65      66.37      87.71      70.58
Housing: 1404                   30.99      36.41      32.68      36.41      32.68
Housing: 1405                   75.88      77.08      84.36      77.08      84.36
Housing: 1406                    0.00       0.00      79.94      99.91      80.03
Housing: 1408                   77.86      75.83      54.38      81.79      33.07
Housing: 1409                   47.43      47.08      52.69      74.18      74.18
Housing: 1499                   71.32      67.51      57.53      88.71      47.23
Domestic Commerce: 1500         40.73      36.15      53.18      84.94      49.60
Domestic Commerce: 1501         28.79      25.65      70.95      52.64      71.51
Domestic Commerce: 1504         56.30      56.02      65.21      61.04      54.75
Domestic Commerce: 1505         71.21      69.24        nan      75.14        nan
Domestic Commerce: 1520         32.07      28.86      74.50      71.80      76.10
Domestic Commerce: 1521         46.40      46.78      42.80      62.10      44.71
Domestic Commerce: 1523         81.25      79.57        nan      90.45        nan
Domestic Commerce: 1524         79.26      76.99      46.54      81.81      48.04
Domestic Commerce: 1525         31.10      27.46      43.40      93.34      56.17
Domestic Commerce: 1526         85.05      86.51      95.67      95.11      97.90
Domestic Commerce: 1599         65.22      63.44        nan      80.59        nan
Defense: 1600                   31.56      32.13      31.35      56.86      43.70
Defense: 1602                   24.39      27.28      38.22      38.50      51.66
Defense: 1603                  100.00      99.86      45.45      99.86      45.45
Defense: 1604                   68.14      70.09      78.44      78.92      73.93
Defense: 1605                   70.81      70.13      64.65      84.84      68.15
Defense: 1608                   28.71      29.54      59.88      58.16      55.52
Defense: 1610                  100.00      99.95      58.55      99.95      58.55
Defense: 1615                   83.52      83.23      47.93      98.45      61.90
Defense: 1619                  100.00      99.72      66.44      99.72      66.44
Technology: 1700                70.46      64.51      65.27      73.77      73.27
Technology: 1706                94.42      92.15      64.07      94.84      70.86
Technology: 1707                53.16      54.52      50.62      79.22      70.49
Technology: 1709               100.00      99.58      59.58      99.58      59.58
Technology: 1798                99.41      99.03      51.56      99.55      57.70
Foreign Trade: 1800             72.40      69.01      57.42      74.44      53.32
Foreign Trade: 1802             51.41      48.92      57.41      58.14      74.62
Foreign Trade: 1803             16.12      15.34      41.86      97.81      62.18
Foreign Trade: 1804             57.98      57.91        nan      68.23        nan
Foreign Trade: 1806             78.85      73.47      67.40      89.89      60.58
Foreign Trade: 1808            100.00      99.91      53.93      99.91      53.93
International Affairs: 1900      1.45       2.48      43.20      56.94      50.53
International Affairs: 1901     65.71      63.71      37.79      85.71      43.96
International Affairs: 1902     38.07      36.32      61.50      46.89      68.81
International Affairs: 1905     95.13      94.42      56.15      94.42      56.15
International Affairs: 1906     41.19      40.69      50.56      45.70      53.40
International Affairs: 1910      0.81       1.42      42.87      79.51      47.20
International Affairs: 1921     84.17      81.97      50.43      81.97      50.43
International Affairs: 1925     26.58      24.72      59.16      54.95      62.77
International Affairs: 1926     60.63      60.06      56.34      84.80      64.05
International Affairs: 1927    100.00      99.44      35.76      99.44      35.76
International Affairs: 1929    100.00      99.49      38.29      99.49      38.29
Government Operations: 2000     21.80      27.12      55.33      68.45      55.94
Government Operations: 2001     49.83      50.73      57.27      69.39      59.86
Government Operations: 2002     58.52      61.49      60.08      61.49      60.08
Government Operations: 2003     27.12      31.25      32.85      41.87      24.31
Government Operations: 2004     81.46      78.07      28.68      78.70      31.64
Government Operations: 2007    100.00      99.86      37.05      99.86      37.05
Government Operations: 2008    100.00     100.00        nan     100.00        nan
Government Operations: 2011     63.32      63.64      52.60      80.01      54.71
Government Operations: 2012     76.70      78.65      73.74      88.12      79.81
Government Operations: 2099     21.02      30.19        nan      55.05        nan
Public Lands: 2100              87.82      87.64      69.82      97.01      59.29
Public Lands: 2101              84.03      82.08      71.52      85.97      71.15
Public Lands: 2102             100.00     100.00        nan     100.00        nan
Public Lands: 2103              81.05      78.09      53.08      94.11      53.76
Public Lands: 2104              72.91      71.24        nan      86.00        nan
Public Lands: 2105              47.94      51.35      39.23      87.10      60.15
Culture: 2300                   78.69      78.82      68.21      89.24      70.39
Mean                            64.45      63.90        nan      81.38        nan
```

The full `chosen epochs` dictionary (each task's stage-2 epoch; 0 = kept its stage-1 block) is in the run's
`result.json`.
