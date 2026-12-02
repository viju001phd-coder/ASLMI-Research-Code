# ASLMI Research Code

## Additive Square-Root Lasso Multiple Imputation

### Overview

This repository contains the source code and experimental resources associated with the research study on Additive Square-Root Lasso Multiple Imputation (ASLMI).

The project includes Python implementations, simulation experiments, real-world data evaluations, comparison methods, Jupyter notebooks, and experimental results.

### Repository Structure

| File / Resource | Description |
|---|---|
| `aslmi_v2.py` | ASLMI implementation |
| `aslmi_sim.py` | Simulation and imputation framework |
| `run_all.py` | Simulation experiment runner |
| `run_realdata.py` | Real-world data experiments |
| `rf_mice.py` | RF-MICE implementation |
| `run_rfmice.py` | RF-MICE experiment runner |
| `gain.py` | GAIN implementation |
| `run_gain.py` | GAIN experiment runner |
| `*.ipynb` | Jupyter notebooks |
| `*.csv` | Experimental datasets |
| `*.json` and `*.jsonl` | Experimental outputs and results |
| `*.txt` | Supporting documentation |

### Software Requirements

- Python 3.9 or later
- NumPy
- SciPy
- Pandas
- Scikit-learn
- PyTorch (for GAIN experiments)

Install the main dependencies:

```bash
pip install numpy scipy pandas scikit-learn
```

For GAIN experiments:

```bash
pip install torch
```

### Experimental Documentation

The following files provide additional instructions:

- `README_DATA_PREP.txt` – Dataset preparation.
- `README_REALDATA.txt` – Real-world experimental evaluation.
- `README_GAIN.txt` – GAIN baseline implementation and experiments.
- `README_RFMICE.txt` – RF-MICE comparison methodology and experiments.

### Datasets and Results

The repository contains datasets and experimental outputs used in the simulation and real-world evaluation studies.

Please refer to the accompanying dataset documentation and original dataset sources for details regarding data preparation and usage permissions.

### Reproducibility

The source code, experimental scripts, notebooks, and saved results are provided to support the examination and reproducibility of the proposed ASLMI methodology.

For reproducibility, use the corresponding experimental scripts, datasets, configurations, and random seeds described in the research paper.

### Citation

If you use this implementation, please cite the associated research publication.

**Research paper:** Additive square-root Lasso multiple imputation for
non-linear relationships: a simulation study and
real-data evaluation

**Authors:** [Dr.G.V.Suresh]

**Publication:** [BMC]

### Code Availability

The source code is publicly available at:

https://github.com/viju001phd-coder/ASLMI-Research-Code