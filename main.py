"""
TA-POD-NN: the workflow of the paper.

    python main.py <case> <step> [n]

    <case>  ramp      test case A (rise towards a plateau, 20 km)
            gaussian  test case B (Gaussian flood wave, 30 km)
            mini      small case for tests (6 km, 20 scenarios, 2 minutes)

    <step>  geometry     figure of the channel
            check        the 4 corners of the parameter range (about 1 min)
            snapshots    the simulations (skips those already done), then the figure
            snapshots 8  only the first 8 scenarios (quick try)
            reduce       registration and POD of the 3 splits (reads them if already done),
                         summary and figures
            train        the 21 runs of networks (reads those already done)
            train 2      only the first 2 runs (quick try)
            ea           error-aware ablation by projection errors (Allabou et al. 2024)
            tables       tables of the paper (CSV per case, LaTeX for all trained cases)
            figures      figures of the results (profiles, maps, along time, data scarcity)
            curves       learning curves of one run, trained again (reproducibility check)
            registration figure of Section 4: physical and registered depth profiles
            diagnose     diagnostics of the mass closure (table tab:closure)
            ensemble     application: ensemble flood forecast (10 000 members, 50 with the solver)
            graphical    graphical abstract (after 'ensemble' of case B)
            cost         online cost on one core (table tab:cost); run it with
                         OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python main.py <case> cost
            verify       verification of the solver (Appendix A, about 10 minutes)
            verify 1     same, on coarser grids (quick check of the code)

All parameters are in cases.py; all results go to results/<case>/.
"""
import sys

from cases import CASES
from workflow import (check, cost, curves, diagnose, ea, ensemble, figures_results, geometry,
                      graphical_abstract, reduce, registration_figure, snapshots, tables, train,
                      verify)

STEPS = {"geometry": geometry.run, "check": check.run, "snapshots": snapshots.run,
         "reduce": reduce.run, "train": train.run, "ea": ea.run, "verify": verify.run, "tables": tables.run,
         "figures": figures_results.run, "curves": curves.run,
         "registration": registration_figure.run, "diagnose": diagnose.run, "cost": cost.run,
         "ensemble": ensemble.run, "graphical": graphical_abstract.run}

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in CASES or sys.argv[2] not in STEPS:
        sys.exit(__doc__)
    case, step = sys.argv[1], sys.argv[2]
    options = [int(a) for a in sys.argv[3:]]
    STEPS[step](case, *options)
