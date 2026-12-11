# Censoring-aware slowdown calibration (CASC) for delivery-date promising

Code and reference results for the manuscript "Censoring-Aware Adaptive Conformal Prediction for
Delivery-Date Promising in Multi-Tier E-Commerce Supply Chains".

## Data

The experiments use the public Brazilian E-Commerce Public Dataset by Olist
(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Download it and unzip the CSV files
into one folder. The code looks for the CSV files in the folder one level above this one. To use
another location, set the environment variable `OLIST_DIR` to the folder that holds the CSV files.

## Requirements

Python 3.10 or later with the packages in `requirements.txt`:

    pip install -r requirements.txt

The reference results were produced with Python 3.13, lightgbm 4.7.0, pandas 3.0.5, numpy 2.5.3,
scipy 1.18.1 and matplotlib 3.11.2. No GPU is needed.

## Running

Run every command from inside this folder.

Main experiments, Figures 1 to 4, and the comparison with the reference results:

    python run_all.py

The same plus the controlled stress test (390 simulated slowdowns) on 4 parallel workers:

    python run_all.py stress 4

The steps can also be run one at a time, in this order:

| Step | Command | Output |
|---|---|---|
| 1 | `python features.py` | `orders.pkl` (order table with checkout features) |
| 2 | `python base2.py` | `orders_pred2.pkl` (monthly quantile forecasts) |
| 3 | `python final.py` | `final_results.json`, `final_L.pkl` (all promise rules) |
| 4 | `python analysis.py` | `analysis.json` (bootstrap intervals, sensitivity, regions) |
| 5 | `python cost.py` | `cost.json` (cost per order by penalty ratio, Table 10) |
| 6 | `python figs.py` | `Figure_1` to `Figure_4`, graphical abstract |
| 7 | `python stress.py 30 4` | `stress_results.json` (30 replications, 4 workers) |
| 8 | `python stress_table.py` | `stress_summary.json`, Table 9 printed |
| 9 | `python fig5.py` | `Figure_5` |
| 10 | `python check_results.py` | comparison with `reference/` |

`stress.py` saves its progress every 20 worlds and prints a counter. It is the only long step.

## Checking the results

`check_results.py` compares every number in `final_results.json`, `analysis.json`, `cost.json` and
`stress_summary.json` with the files in `reference/`, which hold the values reported in the
manuscript. It prints the largest difference for each file and lists any number that differs by more
than 0.0005. A different tolerance can be passed as an argument, for example
`python check_results.py 0.005`.

## Files

- `replay3.py`: data loading, disruption windows, empirical and Kaplan-Meier quantiles.
- `final.py`: the promise rules (`run`) and the matched comparisons (`match`).
- `reference/`: results reported in the manuscript.

## Where each result comes from

| Manuscript item | Produced by | Stored in |
|---|---|---|
| Tables 2 to 8 | `final.py`, `analysis.py` | `final_results.json`, `analysis.json` |
| Table 9 | `stress.py`, `stress_table.py` | `stress_summary.json` |
| Table 10 | `cost.py` | `cost.json` |
| Figures 1 to 4, graphical abstract | `figs.py` | `Figure_1` to `Figure_4`, `Graphical_Abstract` |
| Figure 5 | `fig5.py` | `Figure_5` |

## Notes

- The dataset is not redistributed here; download it from the link above under its own licence.
- On Windows, set the data folder with `set OLIST_DIR=C:\path\to\csv\folder` before running.
- All random steps use fixed seeds, so repeated runs give identical results.
