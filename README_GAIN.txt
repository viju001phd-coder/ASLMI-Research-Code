GAIN baseline for the ASLMI pilot
=================================
Files: gain.py (GAIN in PyTorch), run_gain.py (runner + comparison).
Put them in the same folder as aslmi_sim.py and the ridge_*.jsonl result files.

Install:  pip install torch numpy scipy scikit-learn

Run (resumes automatically if interrupted):
  python run_gain.py default          # 20 replications, default setting (main table)
  python run_gain.py p500             # optional
  python run_gain.py compare default  # GAIN vs ASLMI on the same datasets

Settings follow Yoon et al. (2018): batch 128, hint rate 0.9, alpha 100,
10,000 iterations, Adam lr 0.001. GAIN gives single imputations, so it is
trained M = 5 times with different seeds and pooled with Rubin's rules
(the same treatment as MissForest).

Runtime: about 130 s per imputation on one CPU core at p = 200, so about
11 minutes per replication and about 3.5 hours for 20 replications.
A multi-core machine or a GPU is much faster.

For real data: call gain_impute(X, mask, seed=...) directly, where mask is
True at missing entries; run it 5 times with different seeds and pool.
