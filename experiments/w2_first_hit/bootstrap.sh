#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# Debian's runtime library is the only system dependency of the network filter.
if ! /opt/venv/bin/python -I -c 'import ctypes; ctypes.CDLL("libseccomp.so.2")' 2>/dev/null; then
  apt-get -qq update
  apt-get -qq install -y --no-install-recommends libseccomp2
fi
exec /opt/venv/bin/python -I -B worker.py "$@"
