#!/usr/bin/env bash
# Regression checks for scripts/sync-r-universe.sh.
# Ensures harmorust upserts never drop or rewrite seurust (or other neighbors).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
sync="$root/scripts/sync-r-universe.sh"
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

pass=0
fail=0

assert_eq() {
  local label="$1" got="$2" want="$3"
  if [[ "$got" == "$want" ]]; then
    echo "PASS: $label"
    pass=$((pass + 1))
  else
    echo "FAIL: $label" >&2
    echo "  got:  $got" >&2
    echo "  want: $want" >&2
    fail=$((fail + 1))
  fi
}

# Shared registry shaped like production: seurust + harmorust.
cat >"$tmpdir/before.json" <<'JSON'
[
  {
    "package": "seurust",
    "url": "https://github.com/NebilI/seurust",
    "subdir": "seurust",
    "branch": "v0.3.0"
  },
  {
    "package": "harmorust",
    "url": "https://github.com/NebilI/harmony-rs",
    "subdir": "r/harmorust",
    "branch": "v0.1.0"
  }
]
JSON

"$sync" v0.1.1 \
  --from-file "$tmpdir/before.json" \
  --to-file "$tmpdir/after.json"

python3 - "$tmpdir/before.json" "$tmpdir/after.json" <<'PY'
import json, sys
before = json.load(open(sys.argv[1]))
after = json.load(open(sys.argv[2]))
b = {p["package"]: p for p in before}
a = {p["package"]: p for p in after}
assert list(a) == ["seurust", "harmorust"], list(a)
assert a["harmorust"]["branch"] == "v0.1.1"
assert a["seurust"] == b["seurust"], (a["seurust"], b["seurust"])
print("OK upsert preserves seurust bit-for-bit")
PY
assert_eq "seurust still present after harmorust bump" \
  "$(python3 -c 'import json,sys; print("seurust" in {p["package"] for p in json.load(open(sys.argv[1]))})' "$tmpdir/after.json")" \
  "True"

# Idempotent when already on the tag.
"$sync" v0.1.1 \
  --from-file "$tmpdir/after.json" \
  --to-file "$tmpdir/again.json"
assert_eq "idempotent upsert leaves JSON unchanged" \
  "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))==json.load(open(sys.argv[2])))' "$tmpdir/after.json" "$tmpdir/again.json")" \
  "True"

# Missing packages.json (404 path) creates harmorust-only registry.
"$sync" v0.1.1 \
  --from-file "$tmpdir/does-not-exist.json" \
  --to-file "$tmpdir/fresh.json"
assert_eq "404 path creates harmorust-only array" \
  "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d)==1 and d[0]["package"]=="harmorust")' "$tmpdir/fresh.json")" \
  "True"

# Empty / non-array must refuse (would otherwise risk wiping neighbors).
printf '%s\n' '{}' >"$tmpdir/object.json"
if "$sync" v0.1.1 \
    --from-file "$tmpdir/object.json" \
    --to-file "$tmpdir/bad-out.json" 2>"$tmpdir/bad.err"; then
  echo "FAIL: object packages.json should have been rejected" >&2
  fail=$((fail + 1))
else
  if grep -q 'must be a JSON array' "$tmpdir/bad.err"; then
    echo "PASS: rejects non-array packages.json"
    pass=$((pass + 1))
  else
    echo "FAIL: unexpected error for object packages.json" >&2
    cat "$tmpdir/bad.err" >&2
    fail=$((fail + 1))
  fi
fi

# Preserve arbitrary neighbors, their metadata, and their relative order.
cat >"$tmpdir/neighbors.json" <<'JSON'
[
  {"package": "seurust", "branch": "v0.3.0", "metadata": {"enabled": true}},
  {"package": "harmorust", "branch": "v0.1.0"},
  {"package": "another-package", "url": "https://example.org/repo", "extra": [1, 2]},
  {"package": "harmorust", "branch": "stale-duplicate"}
]
JSON
"$sync" v0.1.1 \
  --from-file "$tmpdir/neighbors.json" \
  --to-file "$tmpdir/neighbors-after.json"
python3 - "$tmpdir/neighbors.json" "$tmpdir/neighbors-after.json" <<'PY'
import json, sys
before = json.load(open(sys.argv[1]))
after = json.load(open(sys.argv[2]))
assert [p for p in before if p["package"] != "harmorust"] == [
    p for p in after if p["package"] != "harmorust"
]
assert [p["package"] for p in after] == ["seurust", "harmorust", "another-package"]
assert after[1]["branch"] == "v0.1.1"
PY
echo "PASS: arbitrary neighbors survive duplicate harmorust cleanup"
pass=$((pass + 1))

# Authentication failures must stop before cloning or writing a registry.
mkdir "$tmpdir/bin"
cat >"$tmpdir/bin/curl" <<'SH'
#!/usr/bin/env bash
printf '%s' "$TEST_HTTP_CODE"
SH
cat >"$tmpdir/bin/git" <<'SH'
#!/usr/bin/env bash
touch "$TEST_GIT_MARKER"
exit 1
SH
chmod +x "$tmpdir/bin/curl" "$tmpdir/bin/git"
for code in 401 403; do
  if PATH="$tmpdir/bin:$PATH" \
      TEST_HTTP_CODE="$code" TEST_GIT_MARKER="$tmpdir/git-called" \
      R_UNIVERSE_REGISTRY_TOKEN="test-invalid-token" UNIVERSE_TOKEN="test-invalid-token" \
      PACKAGES_JSON_URL="" \
      "$sync" v0.1.1 >"$tmpdir/auth.out" 2>"$tmpdir/auth.err"; then
    echo "FAIL: HTTP $code should have stopped the sync" >&2
    fail=$((fail + 1))
  else
    assert_eq "HTTP $code gives actionable token error" \
      "$(grep -c '::error::.*R_UNIVERSE_REGISTRY_TOKEN' "$tmpdir/auth.err")" "1"
    assert_eq "HTTP $code never calls git" \
      "$([[ ! -e "$tmpdir/git-called" ]] && echo True || echo False)" "True"
    assert_eq "HTTP $code never reports a successful update" \
      "$(grep -c 'harmorust entry' "$tmpdir/auth.out" || true)" "0"
  fi
done

echo
echo "Passed: $pass  Failed: $fail"
[[ "$fail" -eq 0 ]]
