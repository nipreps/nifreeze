#!/usr/bin/env bash
set -euo pipefail

install_deps() {
# [dev-installation-start]
python -m pip install -e . --group test --group doc --group dev
# [dev-installation-end]
}

build_docs() {
local repo_dir="${1:-.}"
# [documentation-build-start]
cd "$repo_dir"
python -m pip install -e . --group doc
python -m hatch version  # This will generate ``src/nifreeze/_version.py``
python tools/fetch_gallery.py  # The gallery's pages (needs ``gh auth``); placeholders otherwise
make -C docs/ html
# [documentation-build-end]
}

collect_non_slow_non_e2e_tests() {
# [deselect-e2e-slow-tests-start]
pytest --collect-only -qq -m "not e2e and not slow" test/
# [deselect-e2e-slow-tests-end]
}

collect_e2e_tests() {
# [e2e-tests-start]
NIFREEZE_E2E_REGISTRATION=ants pytest --collect-only -q -m e2e test/test_e2e_motion.py
# [e2e-tests-end]
}

# Only run when executed directly, not when sourced by bats
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  case "${1:-all}" in
    install) install_deps ;;
    docs) build_docs "${2:-.}" ;;
    unit) run_unit_tests ;;
    e2e) run_e2e_tests ;;
    all)
      install_deps
      build_docs "${2:-.}"
      run_unit_tests
      run_e2e_tests
      ;;
    *)
      echo "Usage: $0 {install|docs|unit|e2e|all} [repo_dir]" >&2
      exit 2
      ;;
  esac
fi

