# Simulation and quantification of DSC perfusion: robustness of SVD deconvolution

*Work in progress. Sections are completed as each step is validated.*

## Objective
Build a fully reproducible Python pipeline that simulates Dynamic Susceptibility
Contrast (DSC) MRI data with a known ground truth, quantifies CBF, CBV and MTT
by standard truncated SVD deconvolution (sSVD), and measures how bias and
variability depend on SNR, truncation threshold P and sampling interval Δt.
Motivation: low SNR is a key limitation of spinal-cord DSC at 7 T.

## Repository layout
| File | Role |
|---|---|
| `config.py` | all constants and parameters, with units |
| `simulation.py` | forward model: AIF, tissue curve, MR signal, noise |
| `deconvolution.py` | ΔR2* conversion, sSVD, perfusion parameters |
| `monte_carlo.py` | Monte-Carlo study (fixed seeds) |
| `figures.py` | regenerates every figure |
| `tests/` | pytest validation tests |

## Reproduction
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest        # validation tests
python figures.py       # regenerates all figures in figures/
```

## Model and equations
*(step 1-5)*

## Parameters
*(see `config.py`; justification added with each step)*

## Results
*(step 6)*

## Limitations
*(completed throughout)*

## Perspectives for spinal-cord DSC at 7 T
*(end of project)*

## References
*(only real, verified references)*
