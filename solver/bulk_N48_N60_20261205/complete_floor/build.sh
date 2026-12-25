#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
compiler="${CXX:-c++}"
"$compiler" -O3 -std=c++17 -pthread packed.cpp -o packed
"$compiler" -O3 -std=c++17 -pthread floor_audit.cpp -o floor_audit
"$compiler" -O3 -std=c++17 -pthread probe.cpp -o probe
if [[ "$(uname -s)" == Darwin ]]; then
  "$compiler" -O3 -std=c++17 -pthread -dynamiclib packed.cpp -o libpacked.dylib
else
  "$compiler" -O3 -std=c++17 -pthread -shared -fPIC packed.cpp -o libpacked.so
fi
