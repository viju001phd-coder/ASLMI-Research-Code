How spectf.csv and air.csv were built from the uploaded files
=============================================================
spectf.csv: SPECTF_train.csv and SPECTF_test.csv (no header) stacked = 267 rows;
  column 1 renamed "diagnosis", columns 2-45 named F1..F44.
air.csv: Beijing Multi-Site Air Quality data (UCI; Zhang et al., 2017).
  Year 2016 only; daily means of PM2.5, PM10, SO2, NO2, CO, O3 per station
  (12 stations) -> 366 days x 72 columns; 0.30% genuinely missing (kept, imputed, not scored).
Runs:  python run_realdata.py --csv spectf.csv --name SPECTF --label-col diagnosis --maskings 3
       python run_realdata.py --csv air.csv --name AIR --maskings 3

genes.csv: GSE2034 expression matrix (22,283 probes x 286 samples, no missing values) transposed to
  samples x probes, log2-transformed, keeping the 2,000 probes of highest variance (p/n = 7).
Run:  python run_realdata.py --csv genes.csv --name GENE --max-pred 100 --targets 30 --maskings 3 \
        --methods Mean MICE "Lasso-MI (IURR)" DURR "Elastic Net-MI" MissForest "ASLMI (ridge refit)"
  --targets 30: entries are masked only in 30 randomly chosen probes (fixed by --seed); GAIN was not run.
