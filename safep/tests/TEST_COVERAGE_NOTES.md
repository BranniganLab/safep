# Test coverage notes

## First round: estimator tests

Run: `conda run -n safep python -m pytest -q -p no:cacheprovider --tb=short safep/tests/test_estimators_priority.py`

Result: 3 passed, 2 failed in the `safep` conda environment.

### Failures and uncertainty

- `test_do_estimation_constant_state_offsets[BAR]` and `[both]`: PyMBAR raises `BoundsError: WARNING: Cannot determine bound on free energy` while fitting constant, perfectly overlapping energy differences; its false-position calculation also emits an invalid division warning. The analytical differences are known, but whether this degenerate input is intended to be supported by `do_estimation` is unresolved; the failure originates in the dependency and is not by itself evidence of a defect in SAFEP's calculation.
- The passing `test_do_estimation_bar_output_and_sorting` uses a stand-in BAR result to check sorting, output layout, differences, and uncertainty propagation independently of that solver failure; it does not validate the numerical BAR fit.

### Overlap with existing tests

- `test_do_estimation_constant_state_offsets[EXP]` overlaps the constant-energy cases in `test_exponential.py`, but checks `do_estimation`'s assembled per-window and cumulative outputs, signs, and indexes; it does not supersede those direct `get_exponential` tests.
- `test_afep_parse.py` exercises `do_estimation` indirectly through `FepRun` and its summary and cache tests. The new focused tests overlap that path but use known results and check individual output fields; they do not supersede the end-to-end tests.

### Existing test issue

- `test_rfep_parse.py::test_RFEP_figure` does not assert the return value of `matplotlib.testing.compare.compare_images`, so an image mismatch can pass silently. The existing test was not changed.

## Second round: restraint TI

`test_ti_priority.py` checks analytical wall energies and derivatives for coupling and decoupling, and the exact integral of a linear gradient over a uniform schedule. It overlaps the existing RFEP end-to-end test but does not supersede it; the existing moving-wall tests exercise a different TI implementation.

`test_process_ti_nonuniform_window_uncertainty` fails: for lambda [0, 0.2, 1], the final uncertainty is 0.565685 instead of 1.649242 because the implementation uses the first interval width for both intervals. The user confirmed that each contribution should use its corresponding interval width.

`test_process_ti_missing_endpoint_warns` confirms the zero-gradient endpoint is added, but fails because no warning is emitted; the user confirmed a warning is expected.

## Sample preprocessing

`test_processing_priority.py` checks preprocessing option selection, natural file ordering, decorrelation of each window, and percentile subsampling. All 6 cases pass in the `safep` environment. These focused checks overlap preprocessing indirectly exercised by `test_afep_parse.py` but do not supersede its replica workflow coverage.

`test_equilibrium_detection_aligns_energy_series_with_sorted_samples` fails for reverse-ordered inputs: the energy series is passed in reverse time order while the data frame is sorted in ascending time order. A stand-in checks argument alignment without relying on Alchemlyb's behavior.

## File input and cache

`test_read_fepout_assigns_forward_and_backward_lambdas` fails with a `TypeError`: a parsed lambda is a string when passed to `numpy.isnan`. The three `read_UNK` and `save_UNK` tests pass, covering numeric round-trip, overwrite safety and missing files; the existing FepRun cache test exercises a separate serialization path and is not superseded.

## EXP convergence

The user confirmed that the convergence plot should use the accumulated free energy difference and that forward and backward estimates must point in the same direction before averaging. Alchemlyb documents `fep-lambda` as the sampled state and columns as evaluated state energies: https://alchemlyb.readthedocs.io/en/latest/parsing/alchemlyb.parsing.namd.html. The analytical `test_exp_convergence_recovers_total_free_energy` exercises two and three states with constant offsets; it fails for both, returning zero instead of 2 or 3, respectively. For these inputs `get_exponential` returns opposite signs for forward and backward transitions, while `do_convergence` averages them directly. Also, `get_exponential` returns adjacent-window values (as corroborated by `do_estimation` accumulating them); its final element alone is not cumulative for the three-state case. The test checks the documented total rather than assuming a particular implementation. It overlaps the existing direct exponential estimator tests but does not supersede them.

## RFEP and statistics

All 5 tests in `test_rfep_priority.py` pass, checking coupling and decoupling gradient conversions, a quadratic endpoint, and trajectory path selection. The existing RFEP tests exercise one end-to-end case; these focused tests overlap it without superseding it.

Three tests in `test_statistics_priority.py` pass, covering grouped means and standard deviations, rejection of an unknown bootstrap estimator, and EXP bootstrap estimates with known energy differences. `test_empirical_ci_contains_central_95_percent` fails: the lower bound for samples 0 through 200 is 10 rather than 5. The user confirmed that a 95% interval should use the 2.5th and 97.5th percentiles; the implementation currently selects approximately the 5th and 95th percentiles.

## Diagnostics

`test_diagnostics_priority.py` covers the moving-window slope and both PDF fitting modes. The linear slope and maximum-likelihood fit cases pass; `test_pdf_least_squares_returns_finite_fit` fails with `NameError: name 'cumFn' is not defined` in the default least-squares branch. These tests do not supersede the existing RFEP figure test, which exercises a different plotting path.

## Replica processing

All 4 cases in `test_replicas_priority.py` pass. They cover cached, raw and missing replicas, plus reading with equilibrium detection enabled or disabled. They overlap the AFEP replica workflow fixture in `test_afep_parse.py` but do not supersede its end-to-end coverage.

## Per-window convergence

The user confirmed that `do_per_lambda_convergence` should report per-window differences between the first and last halves, and that its existing docstring is poorly worded. `test_per_lambda_convergence_compares_trajectory_halves` passes with stand-in BAR estimates, checking the existing last-minus-first direction and combined uncertainties without testing the BAR numerical fit. This is additional focused coverage of behavior indirectly exercised by the AFEP replica fixture; it does not supersede that test.

The current percentile selection includes a midpoint sample in both halves: with times 0 through 3, the selections are [0, 1] and [1, 2, 3]. The user confirmed that the inclusive bounds of `subsample` should be maintained; the test checks those selections.

## Numerical helpers and conversion

`test_numerical_helpers_priority.py` covers reduced-potential scaling and equilibration filtering, normal distribution wrappers, and coefficient of determination. The conversion and normal cases pass; `test_r_squared_uses_variation_in_observations` fails because `get_Rsq` normalizes residuals using variation in `X`, yielding -11.5 rather than the expected 0.875 for the test data. These focused tests do not supersede existing tests.

`test_read_files_combines_windows_and_computes_vdw_difference` passes using stand-in parsed records to check combining files and forwarding the stride; it does not exercise or supersede the failing raw `read_FEPOUT` case.

## Moving-wall boundaries

All 8 cases in `test_moving_wall_priority.py` pass. They cover required configuration fields, unsupported nonlinear schedules, force at and around the wall, and integration over nonuniform wall positions. These complement, but do not supersede, `test_TI.py`, which already tests moving-wall numerical and end-to-end examples.

## Reporting and batch processing

Both cases in `test_reporting_priority.py` pass, checking conversion of replica summaries to kcal/mol and sample-count plot data. They overlap the existing AFEP summary workflow without superseding it.

`test_batch_process_builds_results_for_one_replica` fails because `batch_process` unpacks the energy DataFrame returned by `read_and_process` as if it also returned an affix; with two columns this stores a column label as the replica data and raises `AttributeError` during sorting. Its expected affix is recorded as an open question.

## Restraint configuration

All 3 cases in `test_restraint_config_priority.py` pass, covering default coupling/decoupling selection, conversion of Colvars values and schedules, and rejection of a wall acting on multiple coordinates. These complement existing RFEP end-to-end tests and do not supersede them.

`test_bootstrap_bar_samples_each_window_at_requested_size` passes using a stand-in estimator to verify per-window resampling counts and output. `test_fep_run_uses_supplied_results_without_reestimating` passes and complements the existing FepRun serialization round trip by checking construction from complete precomputed results.

The focused RFEP selection tests pass for fixed and changing biases. `test_colvar_columns_are_read_from_header` fails: a normal header ending immediately after its last label loses that label, because `get_colvar_column_names` removes the last split element. These tests complement the existing RFEP end-to-end test, which uses a different header format, and do not supersede it.

## Decisions from review

- Functions not called internally are outside the current testing scope. `u_nk_from_DF` and `batch_process` were identified by the user as unused; their previously added tests remain in place. The documentation for `u_nk_from_DF` may be inaccurate, and `batch_process` is broken where it unpacks a DataFrame as two values.
- RFEP trajectory processing should remove the first sample; whether this applies once or per stage remains in `TEST_QUESTIONS.md`.
- `do_convergence` does not use its documented `tau` parameter; this is a known weakness.
- Insufficient samples for a meaningful empirical confidence interval should raise an error; the threshold and interpolation remain open questions.
- A harmonic wall at zero is valid in general. `test_harmonic_wall_at_zero_is_active` fails because the current truth-value check treats zero as absent.
- `get_precomputed_gradients` must not change input data. `test_precomputed_gradients_do_not_change_input` fails because the endpoint is replaced in the input list.
- An unknown `do_estimation` method should return empty DataFrames. `test_unknown_estimator_returns_empty_dataframes` fails with a pandas `TypeError` constructing an empty MultiIndex.
- Multiple changing biases are unsupported. The earlier `test_changing_bias_selects_first_changing_restraint` covers an unsupported case and should not be taken as a requirement; it remains unchanged under the instruction to preserve existing tests.
- Moving-wall stages include their lower bound and exclude their upper bound. `test_moving_wall_stage_boundaries_exclude_upper_bound` passes.

`test_bar_convergence_tracks_forward_and_backward_time` passes using a stand-in BAR fit to check time selection, reported uncertainties, and agreement when all samples are included; it complements the indirect convergence exercise in the AFEP fixture without superseding it.

`test_equilibrium_detection_selects_neighboring_state_energies` passes using a stand-in equilibrium detector to check the two endpoint windows. It complements the existing AFEP integration fixture and does not supersede it.

The combined run of the added tests with the workspace explicitly selected via `PYTHONPATH` had 60 passes and 16 failures before the endpoint-window case was added. A separate full-suite attempt from a temporary working directory accidentally imported a different installed checkout and its results are invalid; its generated untracked artifacts were removed.

## Stage filtering and confidence interval sample counts

The user confirmed that RFEP processing should discard the first sample of each stage. `test_ti_data_discards_first_sample_in_each_stage` fails: the implementation discards two initial rows and retains a later stage's first sample.

The user confirmed that each confidence interval tail must have at least one sample, requiring at least 4 samples for 50% and 40 for 95%. `test_empirical_ci_rejects_insufficient_tail_samples` fails for both 3 samples at 50% and 39 at 95% because no error is raised. `test_empirical_ci_accepts_minimum_tail_samples` passes for 40 samples at 95% but fails for 4 at 50% because its lower bound exceeds the mean. When an endpoint falls between observations, the user confirmed that the nearest observation should be used with normal rounding. `test_empirical_ci_uses_nearest_observation_between_percentiles` expects bounds [1, 4] for observations 0 through 5 at 50%; it fails because the function returns a lower bound of 3.

`test_single_replica_standard_error_uses_replica_uncertainty` passes and extends the existing tests for two and five replicas; it does not supersede them.

## Test lint review

Pylint was run on all added Python test files in the `safep` environment with the workspace placed first on its import path. Error-level checks and selected functional checks (including undefined names, unused imports, unreachable code, and invalid calls) reported no findings. An initial run without that path adjustment resolved a different installed checkout and reported misleading errors. Replica and RFEP tests now patch `safep` directly instead of accessing it through another module's imported binding. The changed test files produced 12 passes and the previously documented trajectory-header failure.
