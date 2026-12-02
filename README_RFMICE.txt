RF-MICE comparator for the ASLMI paper (reviewer request: random forest WITHIN multiple imputation)
=================================================================================================
Files: rf_mice.py (method), run_rfmice.py (runs every experiment), compare_rfmice.py (paired comparison).
Put them in the unzipped aslmi_pilot folder (they need aslmi_sim.py, run_realdata.py, run_extra.py and the
result/data files that are already there).

Requirements: Python 3.9+, numpy, scipy, pandas, scikit-learn. CPU only - no GPU is used or needed.

Hardware note: scikit-learn random forests run on the CPU. The Tesla M10 (Maxwell, compute capability 5.0)
cannot be used by RAPIDS cuML, and CUDA 13 builds of PyTorch no longer support Maxwell, so the GPUs do not help.
Speed comes from CPU cores: set --workers to your number of cores (check with: nproc).

Run (from the aslmi_pilot folder):
  python run_rfmice.py --part sim      --workers 16
  python run_rfmice.py --part coverage --workers 16 --power /path/Power_Plant_Data.csv --california /path/california_housing.csv
  python run_rfmice.py --part real     --workers 10
  python compare_rfmice.py                       # writes rfmice_comparison.txt
Fairness check with 100 trees (simulations and coverage only):
  python run_rfmice.py --part sim --trees 100 --workers 16
  python run_rfmice.py --part coverage --trees 100 --workers 16 --power ... --california ...
  python compare_rfmice.py rfmice100
Every part resumes where it stopped. Same datasets and seeds as the paper, so comparisons are paired.
Approximate single-core time: simulations ~20-40 min, coverage ~5 min, real data ~30-60 min
(divide by the number of workers). The default setting and the Power Plant coverage study are already
included (rfmice_sim_default.jsonl, rfmice_cov_power_*.jsonl) and will be skipped.

Method: CALIBERrfimpute-style (Shah et al. 2014; Hong & Lynn 2020): forest fitted to a bootstrap sample of
observed rows, imputation = prediction + N(0, out-of-bag MSE); mtry = p/3, nodesize = 5, 10 trees.
It is a Python re-implementation, not the R package - describe it that way in the paper.
