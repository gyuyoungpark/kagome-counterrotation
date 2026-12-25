"""Invoke an archive command with the targets selected by vector overlap."""

import json
from pathlib import Path
import runpy
import subprocess
import sys


FLOOR = (Path(__file__).resolve().parents[1] / "bulk_N48_N60_20261205" / "complete_floor")
entry, folder, *args = sys.argv[1:]
if entry not in {"advance.py", "probe.py", "audit.py"}:
    raise SystemExit("Choose advance.py, probe.py, or audit.py")
path = Path(folder)
sys.path.insert(0, str(FLOOR))

if (path / "tracked_indices.json").exists():
    import audit

    indices = json.loads((path / "tracked_indices.json").read_text())["indices"]

    def tracked_targets(spectrum):
        poles = [spectrum["transitions"][i] for i in indices]
        return sorted(poles, key=lambda pole: pole["energy"])

    audit.targets = tracked_targets

if entry in {"advance.py", "audit.py"} and (FLOOR / "floor_audit_batch").is_file():
    run_original = subprocess.run

    def run_batch(command, *run_args, **run_kwargs):
        if Path(command[0]) != FLOOR / "floor_audit":
            return run_original(command, *run_args, **run_kwargs)
        buckets, bucket = int(command[10]), int(command[11])
        estimate = int(command[15])
        select = int(command[16]) if len(command) > 16 else 0
        temp = Path(command[14])
        stem, digits = temp.stem.rsplit("_", 1)
        assert int(digits) == bucket
        stop = buckets if select else min(buckets, int(sys.argv[sys.argv.index("--stop") + 1]))
        basis_size = Path(command[5]).stat().st_size // 16
        memory_available_kib = next(
            int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        width = 4
        if not select and basis_size >= 125_000_000:
            # An N60 round 52 exact four-bucket traversal used 61,795,608 KiB.
            audit_peak_kib = (61_795_608 * basis_size + 130_927_458) // 130_927_459
            if audit_peak_kib + 4 * 1024**2 > memory_available_kib:
                width = 2
        if select and basis_size > 25_000_000:
            # Three N60 buckets at a 64.6-million-state basis peaked near 62 GiB.
            if basis_size >= 62_000_000 or memory_available_kib < 55 * 1024**2:
                width = 2
            elif basis_size >= 48_000_000:
                width = 3
            if width == 2 and basis_size >= 80_000_000:
                # N60 round 27 selection peaked at 61,607,096 KiB for 82,872,270 states.
                batch_peak_kib = (61_607_096 * basis_size + 82_872_269) // 82_872_270
                if batch_peak_kib + 2 * 1024**2 > memory_available_kib:
                    width = 1
        extras = []
        for b in range(bucket + 1, min(stop, bucket + width)):
            partial = temp.with_name(f"{stem}_{b:04d}{temp.suffix}")
            meta = partial.with_suffix(".json")
            keys = Path(str(meta) + ".next")
            if meta.exists() and (not select or keys.exists()):
                break
            extras.append(partial)
        if not extras:
            return run_original(command, *run_args, **run_kwargs)
        print(f"  Shared traversal for buckets {bucket} through {bucket + len(extras)}", flush=True)
        batched = [FLOOR / "floor_audit_batch", *command[1:15], estimate, select, *extras]
        try:
            result = run_original(list(map(str, batched)), *run_args, **run_kwargs)
        except subprocess.CalledProcessError:
            print("  Shared traversal failed. Retrying one bucket.", flush=True)
            return run_original(command, *run_args, **run_kwargs)
        for partial in extras:
            meta = partial.with_suffix(".json")
            if select:
                Path(str(partial) + ".next").replace(str(meta) + ".next")
            partial.replace(meta)
        return result

    subprocess.run = run_batch

def execute(cli):
    sys.argv = [str(FLOOR / entry), folder, *cli]
    runpy.run_path(sys.argv[0], run_name="__main__")


if entry == "audit.py" and (path / "probe_3000.json").exists():
    support = Path(__file__).resolve().parent
    start_at = args.index("--start") + 1
    stop_at = args.index("--stop") + 1
    if int(args[start_at]) == 0 and int(args[stop_at]) == 64:
        for start in range(0, 64, 4):
            args[start_at] = str(start)
            args[stop_at] = str(start + 4)
            execute(args)
            decision = subprocess.check_output(
                [sys.executable, support / "audit_decision.py", folder], text=True
            ).strip()
            if decision != "requires_more_buckets":
                break
    else:
        execute(args)
        decision = subprocess.check_output(
            [sys.executable, support / "audit_decision.py", folder], text=True
        ).strip()
    if decision == "requires_saved_vector_check":
        subprocess.run([sys.executable, support / "recheck_inner.py", folder], check=True)
        subprocess.run([sys.executable, support / "audit_decision.py", folder], check=True)
else:
    execute(args)
