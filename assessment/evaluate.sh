#!/usr/bin/env bash
# Run from any directory: evaluate.sh [--fresh] [report-directory]
set -uo pipefail

fresh=0
if [[ ${1:-} == --fresh ]]; then
    fresh=1
    shift
fi
if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [--fresh] [REPORT_DIR]" >&2
    exit 2
fi

assessment_dir=$(cd "$(dirname "$0")" && pwd -P) || exit 2
project=$(cd "$assessment_dir/.." && pwd -P) || exit 2
report_dir=${1:-"$assessment_dir/evaluation-results"}
python=${PYTHON:-python}
report_dir=$("$python" -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$report_dir") || exit 2
if [[ "$report_dir" == "$project" ]]; then
    echo "Report directory cannot be the project root; choose a separate directory." >&2
    exit 2
fi
mkdir -p "$report_dir" || exit 2
report_dir=$(cd "$report_dir" && pwd) || exit 2

for module in pytest pytest_cov mutmut; do
    if ! "$python" -c "import $module"; then
        echo "Missing $module; install pytest, pytest-cov, and mutmut in the project environment." >&2
        exit 2
    fi
done

# Run in a retained copy: tests can write arbitrary files, including inside
# existing directories, and must not modify the original project.
workspace=$(mktemp -d "$report_dir/workspace.XXXXXXXX") || exit 2
if ! "$python" - "$project" "$workspace" "$report_dir" <<'PY'
from pathlib import Path
import shutil
import sys

report = Path(sys.argv[3]).resolve()
ignore_generated = shutil.ignore_patterns('.git', 'mutants', '__pycache__', '.pytest_cache', '.coverage*')

def ignore(directory, names):
    ignored = set(ignore_generated(directory, names))
    ignored.update(name for name in names if (Path(directory) / name).resolve() == report)
    return ignored

shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True,
                ignore=ignore)
PY
then
    echo "Could not copy project into $workspace." >&2
    exit 2
fi
cd "$workspace" || exit 2
export PYTHONDONTWRITEBYTECODE=1
if (( fresh )); then
    echo "Fresh mutation run requested; cached mutants will not be used."
elif [[ -f "$report_dir/.latest-workspace" ]]; then
    IFS= read -r previous < "$report_dir/.latest-workspace" || exit 2
    if [[ "$previous" != workspace.* || "$previous" == */* || ! -d "$report_dir/$previous" ]]; then
        echo "Invalid mutation cache reference in $report_dir/.latest-workspace." >&2
        exit 2
    fi
    if [[ -d "$report_dir/$previous/mutants" ]]; then
        cp -pR "$report_dir/$previous/mutants" "$workspace/mutants" || exit 2
        echo "Reusing mutmut cache from $report_dir/$previous."
    else
        echo "Previous mutation run did not create a cache; starting fresh."
    fi
fi
pytest_status=not-run
mutation_status=not-run
results_status=not-run
summarize() {
    "$python" "$assessment_dir/summarize.py" "$workspace" "$workspace" "$pytest_status" "$mutation_status" "$results_status" || return 1
    for name in pytest.txt coverage.json mutmut-run.txt mutmut-results.txt summary.txt; do
        if [[ -f "$workspace/$name" ]]; then
            cp "$workspace/$name" "$report_dir/$name" || return 1
        fi
    done
}
trap 'status=$?; summarize || status=1; exit "$status"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$python" -m pytest safep/tests --cov=safep --cov-branch \
    --cov-report=term-missing --cov-report="json:$workspace/coverage.json" \
    2>&1 | tee "$workspace/pytest.txt"
pytest_status=${PIPESTATUS[0]}
if (( pytest_status != 0 )); then
    echo "Baseline tests failed (exit $pytest_status); mutation testing skipped." >&2
    exit "$pytest_status"
fi

# Mutmut reads setup.cfg in the project directory unless pyproject.toml has
# its own [tool.mutmut] section. Never overwrite project configuration.
if ! "$python" -c 'import importlib, pathlib, sys; toml = importlib.import_module("tomllib" if sys.version_info >= (3, 11) else "toml"); p = pathlib.Path("pyproject.toml"); raise SystemExit(bool(p.exists() and "mutmut" in toml.loads(p.read_text()).get("tool", {})))'; then
    echo "Project already has [tool.mutmut] configuration; cannot apply assessment settings." >&2
    exit 2
fi
if ! (set -o noclobber; : > setup.cfg) 2>/dev/null; then
    echo "setup.cfg already exists or cannot be created; cannot apply assessment settings." >&2
    exit 2
fi
if ! printf '%s\n' '[mutmut]' 'source_paths=safep/' 'do_not_mutate=safep/tests/*' 'pytest_add_cli_args_test_selection=safep/tests' 'pytest_add_cli_args=' '    -p' '    approval_reset' 'also_copy=Sample_Notebooks' > setup.cfg; then
    echo "Could not write temporary mutmut configuration." >&2
    exit 2
fi

# Publish before mutmut starts so interrupted runs can also be resumed.
printf '%s\n' "$(basename "$workspace")" > "$report_dir/.latest-workspace.$$" || exit 1
mv "$report_dir/.latest-workspace.$$" "$report_dir/.latest-workspace" || exit 1
MPLBACKEND=Agg PYTHONPATH="$assessment_dir${PYTHONPATH:+:$PYTHONPATH}" \
    "$python" -m mutmut run --max-children 2 2>&1 | tee "$workspace/mutmut-run.txt"
mutation_status=${PIPESTATUS[0]}
"$python" -m mutmut results 2>&1 | tee "$workspace/mutmut-results.txt"
results_status=${PIPESTATUS[0]}
if (( mutation_status != 0 || results_status != 0 )); then
    echo "Mutation testing failed or reported surviving mutants; inspect the reports." >&2
    exit 1
fi
