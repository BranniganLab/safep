# Test assessment and record

The initial assessment ran 24 tests successfully and reported 59% total branch-inclusive coverage. Existing tests include approval snapshots and numerical spot checks; large gaps include processing, plotting, and file input. The evaluation script runs in an isolated copy, and its mutation report distinguishes killed, survived, and untested mutants.

New tests:

- `test_numerical_contracts.py`: normal distribution helpers, moving averages, harmonic wall energies and finite-difference derivatives, restraint configuration parsing, moving-wall stage boundaries and forces, nonuniform trapezoidal integration, BAR extraction and error propagation, CSV round trips and overwrite protection, TI integration, exponential estimation and bootstrap, and grouped sample statistics.
- `test_plot_contracts.py`: plotted values, convergence labels and limits, and classic/line hysteresis with histogram/KDE output.

The expanded assessment reported 81% branch-inclusive total (including test files); 41 tests passed and one parser test was expected to fail. Additional tests cover processing option dispatch, sample counts, reduced-energy conversion, and empirical statistics. Mutation assessment is pending.

Potential issues or unclear contracts found during review:

- `TI.process_TI` ignores its supplied lambda schedule and calculates error using the first interval's width even for nonuniform schedules (including an appended endpoint).
- `helpers.get_Rsq` normalizes residuals by the variance of X rather than Y, which differs from the usual coefficient of determination.
- `fileIO.initialize_global_conf` appears unable to detect a nonempty log with no Colvars initialization because its end-of-loop condition cannot be true.
- `fileIO.read_FEPOUT` fails on the bundled sample because it passes a parsed lambda string to `np.isnan` (strict xfail). Its stride condition also admits two residue classes and warrants investigation.
- `processing.get_empirical_CI` uses indices that can exceed the final element for small samples and uses CI and 1-CI as quantiles, leaving ambiguity about whether CI is intended as a central interval.
- `plotting.plot_general` scales free-energy estimates by RT but does not scale their errors; `plot_hysteresis` and `processing.get_PDF` attempt to raise strings for invalid options.
- `processing.do_convergence` averages the last forward and backward EXP estimates without reversing the backward sign, unlike `do_estimation` and `bootstrap_estimate`.
