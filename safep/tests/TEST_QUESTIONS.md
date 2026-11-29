# Open test questions

Questions here do not block other test work. Resolved expectations are recorded in `TEST_COVERAGE_NOTES.md`.

1. `safep/processing.py:373`: What minimum number of samples is sufficient for a meaningful empirical confidence interval, and which percentile interpolation convention should be used above that threshold?
2. `safep/RFEP_analysis.py:118`: Does removing "the first sample" mean the first sample of the full trajectory after equilibration, or the first sample of every stage? The code comment mentions every window.
