#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PAPER_DIR/../.." && pwd)"
echo "=== Verifying replication package: $(basename "$PAPER_DIR") ==="

for req in \
  LICENSE LICENSE-DATA CITATION.cff \
  data/MANIFEST.json data/expected_input_hashes.json \
  data/engine_results.json data/power.json data/slot_audit.json \
  paper/numbers.tex paper/main.pdf \
  paper/tables/tab1_design_balance.tex paper/tables/tab2_mechanical_simulator.tex \
  paper/tables/tab3_primary_outcomes.tex paper/tables/tab4_schedules_and_ladder.tex \
  paper/figures/fig1_balance_and_slots.pdf paper/figures/fig2_mechanical_decomposition.pdf \
  paper/figures/fig3_dynamic_effects.pdf paper/figures/fig4_bw_sensitivity.pdf; do
  if [[ ! -f "$PAPER_DIR/$req" ]]; then
    echo "FAIL: Missing required artifact: $req" >&2
    exit 1
  fi
done

python3 - "$PAPER_DIR" << 'PY'
import hashlib, json, re, sys
from pathlib import Path

pdir = Path(sys.argv[1])
res = json.loads((pdir / "data" / "engine_results.json").read_text())
expected_macros = res["macros"]
tex = (pdir / "paper" / "numbers.tex").read_text()
found_macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", tex))

if found_macros != expected_macros:
    missing = set(expected_macros) - set(found_macros)
    extra = set(found_macros) - set(expected_macros)
    diff = {k: (expected_macros[k], found_macros[k]) for k in set(expected_macros) & set(found_macros) if expected_macros[k] != found_macros[k]}
    raise SystemExit(f"FAIL: numbers.tex mismatch! missing={missing} extra={extra} diff={diff}")

manifest = json.loads((pdir / "data" / "MANIFEST.json").read_text())
outs = manifest.get("output_files", [])
if not outs:
    raise SystemExit("FAIL: MANIFEST.json has no output_files checksums!")
for rec in outs:
    fp = pdir / rec["file"]
    h = hashlib.sha256(fp.read_bytes()).hexdigest()
    if h != rec["sha256"]:
        raise SystemExit(f"FAIL: SHA-256 mismatch for {rec['file']}")

print(f"OK: {len(found_macros)} macros verified against engine_results.json; {len(outs)} output SHA-256 checksums verified.")
PY

if grep -rnI --exclude="*.pdf" --exclude="*.gz" -E "(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)" \
    "$PAPER_DIR/paper" "$PAPER_DIR/src" "$PAPER_DIR/README.md" "$PAPER_DIR/CITATION.cff" "$PAPER_DIR/LICENSE" "$PAPER_DIR/LICENSE-DATA" 2>/dev/null; then
  echo "FAIL: Hardcoded local home path found in package!" >&2
  exit 1
fi

if [[ -f "$REPO_ROOT/scripts/check_writing.py" ]]; then
  python3 "$REPO_ROOT/scripts/check_writing.py" "$PAPER_DIR" --ssrn
fi

echo "PASS: All replication package and writing-quality checks succeeded."
