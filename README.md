# TA-POD-NN: transport-aware reduced models of shallow-water wetting fronts

Code of the paper *Transport-aware reduced-order models for wetting fronts in the 2D
shallow-water equations* (M. Allabou).

A wetting front issued from an inflow boundary does not travel with a fixed shape: it
stretches the wetted region behind it. The snapshots are therefore registered by a
**dilation** of the streamwise coordinate, $\xi = x / s_f$, before a POD and a neural network
learn them (**TA-POD-NN**). The front $s_f$ is then obtained from **mass conservation**: the
stored volume is proportional to $s_f$ under the dilation.

## Start here: the tutorial

```bash
python example.py
```

The whole method on a small channel, in one file of about 100 lines that reads from top to
bottom (about 1 minute): simulations, registration, POD, networks, mass closure, and a
comparison with the standard POD-NN. Typical output:

```
3. raw     POD: 23 modes for 99.9 % of the energy
3. dilated POD: 8 modes for 99.9 % of the energy
6. error on h: POD-NN 6.22 %, TA-POD-NN 1.63 %
   front error of the TA-POD-NN: 17 m on average
   volume error of the TA-POD-NN: 0.002 % (mass closure), POD-NN: 4.06 %
```

## Reading order

| step | file | in the paper |
|---|---|---|
| 1 | `example.py` | the whole method |
| 2 | `cases.py` | all parameters (test cases A and B, settings of the models) |
| 3 | `tapodnn/solver.py` | high-fidelity finite-volume solver (Sec. 5.1) |
| 4 | `tapodnn/registration.py` | dilation $\xi = x / s_f$, registration and de-registration (Sec. 4.1) |
| 5 | `tapodnn/pod.py` | POD by the eigenvectors of the correlation matrix (Sec. 3.1) |
| 6 | `tapodnn/network.py` | multilayer perceptron and its input / output scalings (Sec. 5.4) |
| 7 | `tapodnn/closure.py` | mass-conservative front closure (Sec. 4.3) |
| 8 | `tapodnn/rom.py` | POD-NN and TA-POD-NN predictions (Sec. 3.1, 4.2) |
| 9 | `tapodnn/analysis/` | error-aware correction (Sec. 3.2), diagnostics of the closure |
| 10 | `workflow/` | one file per step of the paper (below) |
| 11 | `figures/` | one file per figure, common style in `figures/style.py` |

## Reproducing the paper

```bash
python main.py <case> <step>          # case: ramp (test case A) or gaussian (test case B)
```

| step | what it does | time (laptop) |
|---|---|---|
| `geometry` | figure of the channel | seconds |
| `check` | the 4 corners of the parameter range | 1 min |
| `snapshots` | the 400 high-fidelity simulations, in parallel | 3-6 min |
| `reduce` | registration and POD of the 3 splits, compressibility figure | 15 min |
| `registration` | figure of the registered profiles (Sec. 4.1) | seconds |
| `train` | the 21 training runs (3 splits x 3 seeds, data-scarcity study) | 3 h |
| `ea` | error-aware ablation | 2 h |
| `tables` | LaTeX tables of the paper | seconds |
| `figures` | figures of the results | minutes |
| `diagnose` | diagnostics of the mass closure | 10 min |
| `cost` | online cost on one core (run with `OMP_NUM_THREADS=1`) | 1 min |
| `ensemble` | ensemble flood forecast (10 000 members, 50 with the solver) | 5-10 min |
| `curves` | learning curves of one run, retrained (reproducibility check) | 20 min |
| `verify` | verification of the solver (Appendix A) | 10 min |

Every step reads what is already computed and only computes what is missing, so a step can
be interrupted and started again. All results go to `results_eig/<case>/` (another folder
can be chosen with the environment variable `TAPODNN_RESULTS`).

## Tests

```bash
python tests/test_pod.py         # exact POD against a direct SVD by NumPy (a few seconds)
python tests/check_py311.py      # syntax compatible with Python 3.11
```

Training is deterministic: retraining a run reproduces its test errors exactly (step `curves`).

## Installation

Python >= 3.11 with NumPy, SciPy, Matplotlib and PyTorch:

```bash
pip install -r requirements.txt
```

The exact POD of the paper builds a correlation matrix of about 22 500 x 22 500
(4-5 GB of memory).

## Licence and citation

MIT licence. If you use this code, please cite the paper (see `CITATION.cff`).
