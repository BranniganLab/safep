# Assessment

Run `assessment/evaluate.sh [--fresh] [REPORT_DIR]` from any directory. The script assesses
the repository containing it, using `python` (or the interpreter specified by
`PYTHON`). Install the project's dependencies, pytest, pytest-cov, and mutmut
in that environment first.

The default report directory is `assessment/evaluation-results` and is ignored
by Git. A custom report directory may be inside or outside the repository, but
cannot be the repository root. Each run uses a new retained workspace there;
the report directory is excluded when the repository is copied. Completed
mutation results are reused from a previous workspace in the same report
directory when the copied project, assessment scripts, Python environment, and
environment variables match. Changes to these inputs cause a fresh mutation run.
Use `--fresh` to bypass the cache and regenerate mutants; the completed run can
then be reused by later runs. Runs created before caching was added do not have
the metadata needed for reuse. The directory also contains the full
pytest, coverage, and mutmut reports and a summary of at most 100 lines. Add
any custom in-repository report directory to `.gitignore` if desired.
