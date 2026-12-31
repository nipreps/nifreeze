#!/usr/bin/env bats

setup() {
  # Isolate the test from packages installed in CI or on the host
  unset PYTHONPATH PYTHONHOME
  python -m venv "$BATS_TEST_TMPDIR/venv"
  export VIRTUAL_ENV="$BATS_TEST_TMPDIR/venv"
  export PATH="$VIRTUAL_ENV/bin:$PATH"
  export PYTHONNOUSERSITE=1

  # Load the installation functions
  source "$BATS_TEST_DIRNAME/installation.sh"

  # Avoid importing the repository checkout
  cd "$BATS_TEST_TMPDIR"
}

@test "install_package installs nifreeze and makes it importable" {
  run install_package
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }

  run python -c "import nifreeze"
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
}

@test "check_install prints nifreeze version" {
  run install_package
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }

  run check_install
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
  [ -n "$output" ]
  [[ "$output" != *"Traceback"* ]]
}

@test "export_ants2path prepends ANTs bin directory to PATH" {
  export PATH="/usr/bin:/bin"

  export_ants2path

  [[ "$PATH" == "/path/to/ants/bin:/usr/bin:/bin" ]]
}
