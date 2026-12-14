#!/usr/bin/env bats

setup() {
  # Load your script without triggering its CLI block
  source "$BATS_TEST_DIRNAME/dev_workflow.sh"
}

@test "install_deps installs project and extras" {
  run install_deps
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }

  # Assert intermediate state right after installation
  run python -c "import nifreeze, pytest, sphinx, ruff"
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
}

@test "build_docs generates version file and html docs" {
  local repo_dir="$BATS_TEST_DIRNAME/../.."

  run build_docs "$repo_dir"
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }

  [ -f "$repo_dir/src/nifreeze/_version.py" ]
  [ -d "$repo_dir/docs/_build/html" ]
}

@test "collect_non_slow_non_e2e_tests collects regular tests and excludes e2e and slow tests" {
  local repo_dir="$BATS_TEST_DIRNAME/../.."
  cd "$repo_dir"

  run python - <<'PY'
import runpy

motions = list(runpy.run_path("test/test_registration.py")["_b0_motions"]())

def is_slow(case):
    return any(mark.name == "slow" for mark in case.marks)

for slow in (True, False):
    case = next(case for case in motions if is_slow(case) == slow)
    motion_id = "-".join(map(str, case.values))
    print(f"test_ANTs_config_b0[hcph-{motion_id}]")
PY

  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
  local slow_case="${lines[0]}"
  local regular_case="${lines[1]}"

  run bash -c '
    set -euo pipefail
    source "$1"
    cd "$2"
    collect_non_slow_non_e2e_tests
  ' _ "$repo_dir/docs/developers/dev_workflow.sh" "$repo_dir"

  # [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
  if [ "$status" -ne 0 ]; then
  printf 'Exit status: %s\n' "$status" >&2
  printf '%s\n' "$output" | tail -n 150 >&2
  return 1
  fi

  [[ "$output" == *"test/test_main.py::test_nifreeze_call"* ]]
  [[ "$output" != *"test/test_e2e_motion.py::test_e2e_registration_oracle"* ]]
  [[ "$output" != *"$slow_case"* ]]
  [[ "$output" == *"$regular_case"* ]]

  run pytest --collect-only -qq -m slow test/test_registration.py
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
  [[ "$output" == *"$slow_case"* ]]
  [[ "$output" != *"$regular_case"* ]]
}

@test "collect_e2e_tests sets registration env var and collects e2e motion test" {
 local repo_dir="$BATS_TEST_DIRNAME/../.."

  run bash -c '
    set -euo pipefail
    source "$1"
    cd "$2"
    unset NIFREEZE_E2E_REGISTRATION

    pytest() {
      if [[ "${NIFREEZE_E2E_REGISTRATION:-}" != ants ]]; then
        echo "Expected NIFREEZE_E2E_REGISTRATION=ants" >&2
        return 1
      fi
      command pytest "$@"
    }

    collect_e2e_tests
  ' _ "$repo_dir/docs/developers/dev_workflow.sh" "$repo_dir"

  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }

  [[ "$output" == *"test_e2e_motion[trivial]"* ]]
}
