Real-data evaluation (Tables 7 and 8)
=====================================
Needs: aslmi_sim.py, run_realdata.py (and gain.py + PyTorch for GAIN), in one folder.
pip install numpy scipy scikit-learn pandas torch

1. Prepare one CSV per dataset: one row per observation, numeric columns only,
   plus an optional label column (used only for Table 8). Empty cells are allowed.

   SPECTF: download SPECTF.train and SPECTF.test from the UCI repository
   (https://archive.ics.uci.edu/dataset/96/spectf+heart), stack them (267 rows).
   Column 1 is the diagnosis (0/1), columns 2-45 are the 44 features. In Python:
     import pandas as pd
     d = pd.concat([pd.read_csv(f, header=None) for f in ["SPECTF.train", "SPECTF.test"]])
     d.columns = ["diagnosis"] + [f"F{i}" for i in range(1, 45)]
     d.to_csv("spectf.csv", index=False)

2. Run (each command resumes if interrupted; results go to real_<NAME>.jsonl):
     python run_realdata.py --csv spectf.csv --name SPECTF --label-col diagnosis
     python run_realdata.py --csv genes.csv  --name GENE --max-pred 100
     python run_realdata.py --csv air.csv    --name AIR
   Defaults: masking rates 10/20/30%, 10 random maskings, M = 5, T = 4, all 7 methods.
   Useful options: --maskings 5   --methods ASLMI\ \(ridge\ refit\) DURR MissForest
                   --rates 0.2    --max-pred 100

3. Print the table rows (mean and SE over maskings):
     python run_realdata.py --summary SPECTF
   RMSE -> Table 7, ACCURACY -> Table 8, MAE -> supplementary table, TIME -> run times.

Runtime guide (one CPU core): SPECTF is quick except GAIN (about 2-3 min per
imputation). The gene data (p = 2000) is the slowest; always use --max-pred 100
there, and consider --maskings 5 first. Run GAIN separately with
--methods GAIN if you want to leave it running overnight.
