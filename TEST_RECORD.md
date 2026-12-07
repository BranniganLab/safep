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

## Additional mutation-focused tests

- `test_plot_properties.py` checks plotted series, axis reuse and limits, errors, legends, histogram data, annotations, TI plots, and wall factory defaults.
- `test_analysis_contracts.py` checks gradient conversion, trajectory filenames, summary ordering, and convergence sampling. The convergence test records current EXP averaging; the sign concern above remains unresolved.
- Before these additions, the fresh single-threaded run reported 1,098 survivors out of 4,407 mutants (24.9% overall), and 1,042 mutants with no selected tests. A new mutation assessment is needed to measure the changes.

The subsequent fresh assessment reported 899 survivors of 4,407 mutants (20.4% of all mutants; 26.7% of mutants with selected tests), 1,042 without selected tests, and 2,466 killed. Tests added afterward cover convergence error bars and sampling, discrepancy line data, textbox statistics, and log initialization; their mutation impact awaits assessment.

The next fresh assessment reported 862 survivors of 4,407 mutants (19.6% overall; 25.6% among mutants with selected tests), 1,042 without selected tests, and 2,503 killed. Additional tests cover FEP parsing when lambda is inferred from the filename, unexpected records, and maximum-likelihood PDF results. The real-file lambda-string failure remains an expected failure.

The following fresh assessment reported 729 survivors of 4,407 mutants (16.5% overall; 21.7% of the 3,365 mutants with selected tests), 2,636 killed, and 87.1% combined coverage. New tests exercise per-window convergence, bootstrap sampling and aggregation, combined BAR/EXP output, and replica cache/raw selection; their mutation impact awaits assessment.

The next assessment reported 687 survivors of 4,407 total (15.6%) and 687 of 3,365 tested mutants (20.4%), with 87.7% combined coverage. Additional tests check changing-bias selection and FEP file-size reporting; their mutation impact awaits assessment.

The latest fresh assessment meets the under-20% survival target: 671 of 3,365 mutants with selected tests survived (19.94%); 2,694 were killed and 1,042 had no selected tests. Survival among all 4,407 mutants was 15.23%. Combined statement and branch coverage was 87.9%, including test files. Pytest reported 76 passed and one expected failure; the expected failure documents the bundled FEP parser bug described above.

## Previously untested active paths

`test_previously_untested.py` covers CLI defaults and conversion, sample plots, aggregate and shared convergence figures, figure creation and filenames, equilibrium selection, alternative convergence, reading/decorrelation, and batch aggregation. Each test uses Given-When-Then documentation. The user excluded the legacy plotting function from testing; its mutants remain in the assessment denominator.

Potential issue: `processing.batch_process` unpacks `read_and_process` into two values, but `read_and_process` returns only a dataframe. The batch aggregation test substitutes a tuple-returning reader to exercise downstream aggregation; it does not demonstrate that the real integration works.

The next full assessment reported 3,232 killed, 860 survived and 315 with no tests: 1,175 of 4,407 undetected (26.66%). The 315 untested included 287 legacy-plot mutants, which the user excluded from testing. Additional tests now check the AFEP entry point, convergence error bars, KDE curves and general plot uncertainty intervals; the effect awaits assessment.

The next fresh assessment reported 3,311 killed, 809 survived and 287 untested, all in excluded legacy plotting: 1,096 of 4,407 undetected (24.87%) overall and 809 of 4,120 (19.64%) outside legacy. New tests cover CLI validation and help, all parsed FEP record fields, aggregate statistics and shared convergence traces. Their mutation impact awaits assessment.
