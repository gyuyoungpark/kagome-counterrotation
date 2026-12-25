"""Evaluate the requested residual interval test after each group of buckets."""

import json
from pathlib import Path
import sys


folder = Path(sys.argv[1])
probe = json.loads((folder / "probe_3000.json").read_text())
response = json.loads((folder / "response.e.json").read_text())
audit_path = folder / "audit_b64_t0/summary.json"
audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
indices = probe["indices"]
details = [audit.get(f"response_{i}", {}) for i in indices]
lower = [
    max(sample, row.get("external_lower", 0.0))
    for sample, row in zip(probe["external_lower"], details)
]
upper = [row.get("external_upper") if row.get("audited_buckets") == 64 else None for row in details]
internals = [response["inner_residual"][i] for i in indices]
verified = folder / "verified_inner.json"
if verified.exists():
    reread = json.loads(verified.read_text())["response"]
    internals = [reread[str(i)] for i in indices]

# Off-diagonal entries are rounded on a 1e-10 grid. There are at most
# 4 spin moves for each of the 2*N bonds, so 8*N times a 1e-10 complex
# error per entry bounds the matrix error in spectral norm via row sums.
size = json.loads((folder / "config.json").read_text())["N"]
packed_rounding_allowance = 8 * size * 1e-10
gap = probe["gap"]
radius = [
    external + internal + packed_rounding_allowance if external is not None else None
    for external, internal in zip(upper, internals)
]
radius_sum = sum(radius) if all(x is not None for x in radius) else None
if radius_sum is not None:
    verdict = ("disjoint" if verified.exists() else "requires_saved_vector_check") if radius_sum < gap else "overlapping"
elif sum(lower) >= gap:
    verdict = "lower_bound_rejects_disjoint_intervals"
else:
    verdict = "requires_more_buckets"

output = dict(
    status=verdict,
    indices=indices,
    gap=gap,
    internal_residual=internals,
    per_state_packed_rounding_allowance=packed_rounding_allowance,
    external_lower=lower,
    external_upper=upper,
    radius=radius,
    radius_sum=radius_sum,
    audited_response_buckets=[row.get("audited_buckets", 0) for row in details],
    ground_audit=audit.get("ground_0"),
)
path = folder / "audit_decision.json"
tmp = path.with_suffix(".tmp")
tmp.write_text(json.dumps(output, indent=2) + "\n")
tmp.replace(path)
print(verdict)
