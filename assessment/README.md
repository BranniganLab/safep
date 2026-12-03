# Assessment

Run `assessment/evaluate.sh [--fresh] [REPORT_DIR]` from any directory. The script assesses
the repository containing it, using `python` (or the interpreter specified by
`PYTHON`). Install the project's dependencies, pytest, pytest-cov, and mutmut
in that environment first.

The default report directory is `assessment/evaluation-results` and is ignored
by Git. A custom report directory may be inside or outside the repository, but
cannot be the repository root. Each run uses a new retained workspace there;
the report directory is excluded when the repository is copied. Mutmut's
`mutants` directory is copied from the latest run, allowing mutmut to manage
its own incremental cache and resume interrupted runs. Use `--fresh` to start
with an empty cache. When dependencies, test data, or configuration change,
use `--fresh` if cached results might no longer be valid.

Each workspace retains its pytest, coverage, and mutation reports, including
a summary of at most 100 lines. The report directory also contains copies of
the latest available reports. Add any custom in-repository report directory
to `.gitignore` if desired. Do not run multiple assessments concurrently in
the same report directory.
