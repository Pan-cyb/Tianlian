#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -e .venv ]]; then
  printf '%s\n' '.venv already exists; use it or move it aside before rebuilding.' >&2
  exit 1
fi
stage=$(mktemp -d "${TMPDIR:-/tmp}/tianlian-dmp.XXXXXXXX")
archive="$stage/movement_primitives-0.9.1.tar.gz"
trap 'status=$?; if (( status == 0 )); then rm -r -- "$stage"; else printf "Setup failed; kept evidence at %s and any partial .venv\\n" "$stage" >&2; fi' EXIT

curl -fLSs -o "$archive" \
  https://files.pythonhosted.org/packages/76/c9/325989a78f0e70646d4b721f2e783942ce8727fc502b21560bae9f06122e/movement_primitives-0.9.1.tar.gz
printf '%s  %s\n' e674f09eea7899e3a4d23af3d6f959d962696d2ea17eab51bdb4c00cf92738c2 "$archive" |
  sha256sum --check --strict -

export UV_CACHE_DIR="$stage/uv-cache"
uv --no-config venv --no-python-downloads --python /usr/bin/python3.10 .venv
uv --no-config pip install --python .venv/bin/python --link-mode copy --only-binary :all: \
  --default-index https://pypi.org/simple --require-hashes -r requirements.lock
uv --no-config --offline pip install --python .venv/bin/python --link-mode copy \
  --no-deps --no-build-isolation "$archive"
uv --no-config pip check --python .venv/bin/python
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -c 'from movement_primitives.dmp import CartesianDMP; print(CartesianDMP.__name__)'
