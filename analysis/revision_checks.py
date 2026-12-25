"""Regenerate the N60 tracking table and the additional checks from saved records.

Python 3.10+ and NumPy. Run after compare.py and polarization.py.
Optional --archive verifies the original ZIP, restores missing input JSON files
and checks the computed transitions in all 91 bases. No diagonalization is run.
"""
from pathlib import Path
from zipfile import ZipFile
from itertools import permutations
import argparse
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
INPUTS = HERE / "inputs"
FINAL = {48: 28, 60: 61}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13)


def folder(n, r):
    return f"complete_floor/N{n}_full6_7" + (f"_round{r}" if r else "")


def check_inputs(archive, counts):
    manifest = read(HERE / "revision_inputs.json")
    digest = manifest["quantum_results_zip_sha256"]
    assert digest == read(HERE / "input_checksums.json")["quantum_results_zip_sha256"]
    records = manifest["records"]
    if archive:
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
        with ZipFile(archive) as z:
            for name, expected in records.items():
                data = z.read(name)
                assert hashlib.sha256(data).hexdigest() == expected
                p = INPUTS / name
                if not p.exists():
                    assert p.resolve().is_relative_to(INPUTS.resolve())
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
            for (n, r), count in counts.items():
                base = folder(n, r)
                transitions = json.loads(z.read(base + "/response.json"))["transitions"]
                assert len(transitions) == count
                window = [t for t in transitions if 9.15 < t["energy"] < 10.40]
                assert [t["index"] for t in window] == [1, 2]
                assert all(min(t["eta"][::2]) > 0 and t["eta"][1] < 0
                           and t["Bplus_weight"] > 1e-7 for t in window)
                if r:
                    comp = json.loads(z.read(base + "/comparison.json"))
                    assert comp["passes_pairwise_stability_check"] and not comp["energy_order_changed"]
        print(f"Archive verified. Two computed transitions in the window at each of {len(counts)} steps.")
    for name, expected in records.items():
        assert hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() == expected, name


def amplitudes(t):
    z = np.array(t["amplitude_real"]) + 1j * np.array(t["amplitude_imag"])
    return z.reshape(3, 2)  # A, B, C with raising first


def n60_row(stage, rec):
    pre = "poles" in rec
    if pre:
        assert rec["doublet_indices"] == [1, 2]
        norm = rec["complete_source_norms_of_trial_ground"][2]
        dim = rec["response_dimension"]
    else:
        norm = rec["source_norm_B_plus"]
        dim = rec["response"]["dimension"]
    pair = rec["poles" if pre else "transitions"][1:3]
    e = [t["energy"] for t in pair]
    assert e[0] < e[1] and norm > 0
    weight = [t["W_B_plus" if pre else "Bplus_weight"] for t in pair]
    close(weight, [abs(amplitudes(t)[1, 0])**2 for t in pair])
    f = [w / norm for w in weight]
    close(f, [t["B_plus_complete_trial_fraction" if pre else "Bplus_fraction"] for t in pair])
    return dict(stage=stage, dim_odd=dim, E_L=e[0], E_H=e[1], gap=e[1]-e[0],
                fraction_L=f[0], fraction_H=f[1], fraction_sum=sum(f), source_norm_sq=norm)


def initial_tracking(history):
    zero = INPUTS / folder(60, 0)
    comp = read(zero / "comparison.json")
    assert comp["previous"] == "stage:60:5" and not comp["energy_order_changed"]
    assert not comp["passes_pairwise_stability_check"]
    rows = [n60_row("preliminary", read(INPUTS / "results/N60_A6/stage_005.json")),
            n60_row("step 0", read(zero / "response.json")),
            n60_row("step 61", read(INPUTS / folder(60, 61) / "response.json"))]
    for row, h in zip(rows[1:], (history[0], history[-1])):
        for key in row.keys() - {"stage"}:
            close(row[key], float(h[key]))
    for row, name in zip(rows, ("old", "new")):
        close([row["fraction_L"], row["fraction_H"]], [t["Bplus_fraction"] for t in comp[name]])
    # Compare every distinct-column assignment, including the two neighboring computed transitions.
    m = np.asarray(comp["full_squared_overlap"])[1:3]
    best = max(permutations(range(m.shape[1]), 2), key=lambda ij: m[0, ij[0]] + m[1, ij[1]])
    assert best == (1, 2)
    close(m[:, best], comp["squared_overlap"])
    assert rows[0]["fraction_L"] > rows[0]["fraction_H"] and rows[1]["fraction_L"] < rows[1]["fraction_H"]
    change = {k: 100 * (rows[1][k] - rows[0][k]) for k in ("fraction_L", "fraction_H", "fraction_sum")}
    with (DATA / "initial_N60.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return dict(source_norm_sq=[row["source_norm_sq"] for row in rows],
                preliminary_to_zero_pp=change, squared_overlap_old_rows_new_columns=m[:, best].tolist(),
                preliminary_to_zero_checks=comp["checks"])


def cosine(x, y):
    return float(abs(np.vdot(x, y))**2 / (np.vdot(x, x).real * np.vdot(y, y).real))


def final_pair(n, history, sw):
    rec = read(INPUTS / folder(n, FINAL[n]) / "response.json")
    ts = rec["transitions"]
    d = np.array([amplitudes(t) for t in ts[1:]])  # L, H, upper neighbor
    w = abs(d)**2
    eta = (w[:, :, 1] - w[:, :, 0]) / w.sum(axis=2)
    close(eta, [t["eta"] for t in ts[1:]])
    close(w[:, 1, 0] / rec["source_norm_B_plus"], [t["Bplus_fraction"] for t in ts[1:]])
    axes = np.angle(d[:, 1, 0] / d[:, 1, 1], deg=True) / 2
    e = eta[:2, 1]
    limits = (1 + e.prod() + np.array([-1, 1]) * np.sqrt((1-e**2).prod())) / 2
    fb = cosine(d[0, 1], d[1, 1])
    close(fb, limits.mean() + (limits[1]-limits[0])/2 * np.cos(2*np.deg2rad(axes[1]-axes[0])))
    compare = next(t for t in read(HERE / "polarization.json")["clusters"] if t["N"] == n)
    close(fb, compare["pair"]["F_site"][1])
    nearby = [cosine(x[1], d[2, 1]) for x in d[:2]]
    close(nearby, [row["F_site"][1] for row in compare["vs_upper_neighbor"]])
    mu = abs(np.vdot(d[0], d[1] * [-1, 1])) / (np.linalg.norm(d[0]) * np.linalg.norm(d[1]))
    bound = (1 + np.sqrt(1 - mu**2))/2
    close([mu, bound], [compare["pair"]["mu"], compare["pair"]["max_smaller_fit"]])
    individual = [cosine(sw, x) for x in d[:2]]
    assert min(individual) > 0.998 and bound < 0.554

    # O_s^- adds one deviation. Only the bare vacuum contributes to the m=1 term.
    sectors = next(t for t in read(HERE / "sector_weights.json") if t["N"] == n)
    p0 = sectors["ground"][0]["normalized_by_m"]["0"]
    coeff = np.array([np.array(t["real"]) + 1j*np.array(t["imag"])
                      for t in sectors["one_flip_amplitudes_ABC"]]).T[1:3]
    coeff /= np.sqrt([t["norm_sq"] for t in sectors["response"][1:3]])[:, None]
    ac_ratio = np.sqrt(2*p0)*abs(coeff[:, ::2]) / abs(d[:2, ::2, 1])
    ac_share = w[:2, ::2, 1].sum(axis=1) / w[:2].sum(axis=(1, 2))
    gram = next(t for t in read(HERE / "sector_gram.json") if t["N"] == n)
    def overlap(row):
        return complex(row["overlap_real"], row["overlap_imag"])
    c1 = np.vdot(*coeff)*np.exp(1j*gram["relative_phase_rad"])
    close(c1, overlap(gram["sectors"][0]))
    c21, c111 = map(overlap, gram["m3_patterns"])
    close(c21 + c111, overlap(gram["sectors"][1]))
    cancel = -c21.real / c1.real
    close(cancel, compare["cancellation_fractions"]["2,1"])
    source = next(t for t in read(HERE / "source_projection.json") if t["N"] == n)
    close(source["source_norm_sq"], rec["source_norm_B_plus"])
    close(sum(source["source_norm_sq_by_m"]), source["source_norm_sq"])
    def drift(k):
        return abs(float(history[-1][k]) - float(history[-11][k]))
    return dict(N=n, step=FINAL[n], axes_B_deg_L_H_upper=axes.tolist(), eta_B_L_H_upper=eta[:, 1].tolist(),
                F_B=fb, F_B_fixed_eta_range=limits.tolist(), F_B_vs_upper=nearby,
                F_all=cosine(*d[:2]), individual_SW_squared_cosines=individual, mu=mu,
                joint_weaker_fit_upper_bound=bound, signed_cancellation_21_fraction=cancel,
                m1_amplitude_ratio_minus_rows_L_H_columns_A_C=ac_ratio.tolist(),
                Aminus_Cminus_share_of_norm_squared=ac_share.tolist(),
                Bplus_source_norm_sq=source["source_norm_sq"],
                Bplus_source_m1_fraction=source["source_norm_sq_by_m"][0]/source["source_norm_sq"],
                ten_step_endpoint_abs_gap_change_J=drift("gap"),
                ten_step_endpoint_max_fraction_change_pp=100*max(drift("fraction_L"), drift("fraction_H")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python with assertions enabled. Remove -O or -OO.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional original Kagome_N48_N60_results.zip")
    args = parser.parse_args()
    with (DATA / "enlargements.csv").open(encoding="utf8", newline="") as f:
        saved = list(csv.DictReader(f))
    history = {n: [r for r in saved if int(r["N"]) == n] for n in FINAL}
    for n, h in history.items():
        assert [int(r["round"]) for r in h] == list(range(FINAL[n]+1))
        assert all(r["step_pass"] == "True" for r in h[1:])
    counts = {(int(r["N"]), int(r["round"])): int(r["n_transitions"]) for r in saved}
    assert len(counts) == 91 and counts[48, 0] == 3 and sum(k == 4 for k in counts.values()) == 90
    check_inputs(args.archive, counts)
    sw = amplitudes(read(HERE / "comparison.json")["records"][0]["transitions"][1])
    result = dict(N60=initial_tracking(history[60]), clusters=[final_pair(n, history[n], sw) for n in FINAL])
    (DATA / "revision_checks.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                                encoding="utf8", newline="\n")
    print("Verified initial tracking, B ellipses, harmonic fits, source amplitudes, cancellation and drift.")
