#!/usr/bin/env bash
# Run the Linux checks (cargo tests, parity gate, R CMD check) inside Docker.
#
#   ./scripts/docker-check.sh            # everything
#   ./scripts/docker-check.sh rust       # cargo tests + parity only
#   ./scripts/docker-check.sh r          # R CMD build / check only
#
# Set DOCKER=/path/to/docker if the CLI is not on PATH.
set -euo pipefail

ROOT=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
DOCKER=${DOCKER:-docker}
IMAGE=${HARMORUST_IMAGE:-harmorust-dev}
WHAT=${1:-all}
case "$WHAT" in
  all|rust|r) ;;
  *) echo "Usage: $0 [all|rust|r]" >&2; exit 2 ;;
esac

"$DOCKER" build -t "$IMAGE" "$ROOT/docker"

# The parity tests locate CRAN harmony via R_LIBS_USER; rocker installs it in site-library.
"$DOCKER" run --rm \
  -v "$ROOT":/src:ro \
  -v harmorust-cargo-registry:/usr/local/cargo/registry \
  -v harmorust-target:/cache/target \
  -e WHAT="$WHAT" \
  -e HARMORUST_REQUIRE_PARITY=1 \
  -e R_LIBS_USER=/usr/local/lib/R/site-library \
  -e RAYON_NUM_THREADS=1 \
  "$IMAGE" bash -euo pipefail -c '
    # Work on a copy so the host checkout (and its macOS target/) is untouched.
    tar -C /src --exclude=./target --exclude="*.Rcheck" --exclude="harmorust_*.tar.gz" \
      --exclude=./r/harmorust/tools/rust --exclude=./r/harmorust/inst/bin -cf - . \
      | tar -C /work -xf -

    if [ "$WHAT" = all ] || [ "$WHAT" = rust ]; then
      export CARGO_TARGET_DIR=/cache/target
      cargo test --workspace
      cargo run -p harmorust --release -- parity --check --cells 200,500 --nclust 1,5 --ncores 1
      unset CARGO_TARGET_DIR
    fi

    if [ "$WHAT" = all ] || [ "$WHAT" = r ]; then
      sh r/harmorust/tools/prepare-rust.sh

      echo "== wasm skip: configure must succeed without building the CLI"
      (cd r/harmorust && EM_HOST_CARGO=/bin/false Rscript tools/build-kernel.R)
      test ! -e r/harmorust/inst/bin/harmorust

      R CMD build r/harmorust
      _R_CHECK_FORCE_SUGGESTS_=false _R_CHECK_CRAN_INCOMING_=false \
        R CMD check harmorust_*.tar.gz --as-cran --no-manual \
        || { cat harmorust.Rcheck/00install.out; exit 1; }
    fi
  '
