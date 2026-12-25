"""Track the two checkpoint states by a distinct-column overlap assignment."""

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = (Path(__file__).resolve().parents[1] / "bulk_N48_N60_20261205")
sys.path.insert(0, str(ROOT / "complete_floor"))
from audit import targets
from overlap import load_floor, overlap
from prepare import atomic_json


def load_selected(size, stage):
    prefix = ROOT / f"results/N{size}_A6/stage_{stage:03d}"
    result = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz")) as saved:
        indices = saved["vector_indices"].tolist()
        vectors, keys = saved["vectors"], saved["response_rep"]
    transitions = [
        dict(
            index=i,
            energy=result["poles"][i]["energy"],
            eta=result["poles"][i]["eta"],
            Bplus_weight=result["poles"][i]["W_B_plus"],
            Bplus_fraction=result["poles"][i]["B_plus_complete_trial_fraction"],
        )
        for i in indices
    ]
    rows = [indices.index(i) for i in result["doublet_indices"]]
    return transitions, keys, vectors, rows


def measure(previous, current):
    if previous.startswith("stage:"):
        _, size, stage = previous.split(":")
        old, ka, va, rows = load_selected(int(size), int(stage))
        new, kb, vb = load_floor(current)
        assert new["N"] == int(size)
    else:
        folder = Path(previous)
        old_record, ka, va = load_floor(folder)
        new, kb, vb = load_floor(current)
        assert old_record["N"] == new["N"]
        old = old_record["transitions"]
        prior = folder / "tracked_indices.json"
        rows = (
            json.loads(prior.read_text())["indices"]
            if prior.exists()
            else [p["index"] for p in targets(old_record)]
        )

    squared = abs(overlap(ka, va, kb, vb)) ** 2
    old_poles = [old[r] for r in rows]
    assignments = list(itertools.permutations(range(len(new["transitions"])), 2))
    assignments.sort(key=lambda columns: squared[rows, list(columns)].sum(), reverse=True)
    columns = list(assignments[0])
    matched = squared[np.ix_(rows, columns)]
    new_poles = [new["transitions"][c] for c in columns]
    delta_e = [abs(a["energy"] - b["energy"]) for a, b in zip(old_poles, new_poles)]
    delta_w = [
        abs(a["Bplus_fraction"] - b["Bplus_fraction"]) for a, b in zip(old_poles, new_poles)
    ]
    old_gap = abs(old_poles[1]["energy"] - old_poles[0]["energy"])
    gap = abs(new_poles[1]["energy"] - new_poles[0]["energy"])
    gap_change = abs(gap - old_gap)
    eta = [
        p["eta"][0] * p["eta"][1] < 0 and p["eta"][2] * p["eta"][1] < 0
        for p in new_poles
    ]
    eligible = [
        p["index"] for p in new["transitions"]
        if 9.15 < p["energy"] < 10.4 and p["Bplus_weight"] > 1e-7
        and p["eta"][0] * p["eta"][1] < 0 and p["eta"][2] * p["eta"][1] < 0
    ]
    checks = {
        "gap_and_energies": max([gap_change, *delta_e]) <= .005,
        "each_Bplus_fraction": max(delta_w) <= .01,
        "each_squared_overlap": bool(min(matched.diagonal()) >= .99),
        "opposite_local_circularity": all(eta),
        "covers_target_window": new["covers_target_window"],
    }
    adjacent = [
        {
            "index": c,
            "below": (new_poles[j]["energy"] - new["transitions"][c - 1]["energy"]) if c else None,
            "above": (new["transitions"][c + 1]["energy"] - new_poles[j]["energy"])
            if c + 1 < len(new["transitions"]) else None,
        }
        for j, c in enumerate(columns)
    ]
    result = dict(
        N=new["N"],
        previous=previous,
        old=old_poles,
        new=new_poles,
        row_indices=[p["index"] for p in old],
        column_indices=[p["index"] for p in new["transitions"]],
        full_squared_overlap=squared.tolist(),
        squared_overlap=matched.tolist(),
        assignment_second_best_indices=assignments[1],
        assignment_score_margin=float(
            squared[rows, columns].sum() - squared[rows, list(assignments[1])].sum()
        ),
        energy_order_changed=(old_poles[0]["energy"] < old_poles[1]["energy"])
        != (new_poles[0]["energy"] < new_poles[1]["energy"]),
        absolute_fraction_changes=delta_w,
        absolute_energy_changes=delta_e,
        absolute_gap_change=gap_change,
        gap=gap,
        Bplus_sum_fraction=sum(p["Bplus_fraction"] for p in new_poles),
        adjacent_spacings=adjacent,
        additional_opposite_peaks=[i for i in eligible if i not in columns],
        checks=checks,
        passes_pairwise_stability_check=all(checks.values()),
    )
    atomic_json(current / "comparison.json", result)
    atomic_json(current / "tracked_indices.json", {"indices": columns})
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous")
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        measure(args.previous, args.current)
