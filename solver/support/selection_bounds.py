"""Report lower bounds for the input vectors used in an advance step."""

import json
import math
from pathlib import Path
import sys


new = Path(sys.argv[1])
config = json.loads((new / "config.json").read_text())
groups = {}
for file in sorted((new / "selection").glob("*.json")):
    row = json.loads(file.read_text())
    group = file.stem.rsplit("_", 1)[0]
    groups.setdefault(group, []).append(row)
rows = {}
for group, files in groups.items():
    assert len({row["bucket"] for row in files}) == len(files)
    raw = math.sqrt(sum(row["sample_norm_raw"] ** 2 for row in files))
    remainder = max(row["dropped_vector_bound"] for row in files)
    rows[group] = dict(external_lower=max(0.0, raw - remainder), audited_buckets=len(files),
                       total_buckets=config["selection_buckets"], omitted_parent_bound=remainder)
data = dict(input_checkpoint=config["warm_start"], parent_amplitude_threshold=config["selection_threshold"],
            bounds=rows)
temp = new / "selection_bounds.tmp"
temp.write_text(json.dumps(data, indent=2) + "\n")
temp.replace(new / "selection_bounds.json")
print(json.dumps(data, ensure_ascii=False, indent=2))
