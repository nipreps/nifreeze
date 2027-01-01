#!/usr/bin/env bash
set -euo pipefail

install_package() {
# [package-installation-start]
python -m pip install nifreeze
# [package-installation-end]
}

check_install() {
# [check-install-start]
python -c "from nifreeze import __version__; print(__version__)"
# [check-install-end]
}

export_ants2path() {
# [export-ants-path-start]
export PATH=/path/to/ants/bin:$PATH
# [export-ants-path-end]
}
