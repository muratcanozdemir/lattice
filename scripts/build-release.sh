#!/usr/bin/env bash
# Build the release files for version $1 into dist/ and sbom/, and check
# them, exactly as the release does: release.yml runs this before attesting,
# and CI runs it on every pull request, so a broken build, package metadata
# or SBOM fails there rather than on a tag.
#
#   dist/lattice_polars-$1-py3-none-any.whl   wheel
#   dist/lattice_polars-$1.tar.gz             sdist
#   sbom/lattice_polars-$1.cdx.json           CycloneDX SBOM (runtime dependencies)
#
# Needs uv. Replaces .venv with the runtime dependencies only.
set -euo pipefail

version=${1:?usage: build-release.sh VERSION}
twine_version=${TWINE_VERSION:-7.0.0}
cyclonedx_bom_version=${CYCLONEDX_BOM_VERSION:-9.0.1}

rm -rf dist sbom
uv build --out-dir dist
for f in "lattice_polars-$version-py3-none-any.whl" "lattice_polars-$version.tar.gz"; do
  test -f "dist/$f" || { echo "::error::expected dist/$f"; ls -l dist; exit 1; }
done
ls -l dist

# what PyPI will render and accept: README markup, required fields
uvx --from "twine==$twine_version" twine check --strict dist/*

# SBOM of the runtime dependencies, outside dist/ so it is not itself a
# subject of the attestations
mkdir -p sbom
uv sync --locked --no-dev
uvx --from "cyclonedx-bom==$cyclonedx_bom_version" cyclonedx-py environment .venv \
  --spec-version 1.6 \
  --output-format JSON \
  --output-file "sbom/lattice_polars-$version.cdx.json" \
  --pyproject pyproject.toml \
  --mc-type library

# actions/attest requires bomFormat, specVersion and serialNumber
# (cyclonedx-py's --output-reproducible leaves serialNumber out, which
# failed the first v0.1.0 release run)
python3 - "sbom/lattice_polars-$version.cdx.json" <<'PY'
import json, sys
bom = json.load(open(sys.argv[1]))
missing = [k for k in ("bomFormat", "specVersion", "serialNumber") if not bom.get(k)]
if missing:
    sys.exit(f"SBOM lacks {missing}: actions/attest would reject it")
print(f"SBOM ok: {bom['bomFormat']} {bom['specVersion']}, {len(bom.get('components', []))} components")
PY
