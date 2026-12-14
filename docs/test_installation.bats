#!/usr/bin/env bats

setup() {
  # Load the script without triggering its CLI block
  source "$BATS_TEST_DIRNAME/installation.sh"
}

@test "install_package installs nifreeze and makes it importable" {
  run install_package
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }

  run python -c "import nifreeze"
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
}

@test "check_install prints nifreeze version" {
  run check_install
  [ "$status" -eq 0 ] || { printf '%s\n' "$output" >&2; return 1; }
  [ -n "$output" ]
  [[ "$output" != *"Traceback"* ]]
}

@test "export_ants2path prepends ANTs bin directory to PATH" {
  local orig_path="$PATH"
  export PATH="/usr/bin:/bin"

  export_ants2path
  local updated_path="$PATH"

  export PATH="$orig_path"
  [[ "$updated_path" == "/path/to/ants/bin:/usr/bin:/bin" ]]
}
