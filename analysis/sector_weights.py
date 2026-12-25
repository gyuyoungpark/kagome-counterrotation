"""Optional read-only analysis of the original translation-reduced spin vectors."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT = Path('complete_floor')


def analyze(base, N, r):
    d = base / f'N{N}_full6_7_round{r}'
    resp = json.loads((d / 'response.json').read_text())
    assert resp['N'] == N
    target = json.loads((d / 'tracked_indices.json').read_text())['indices']
    out = dict(N=N, round=r, indices=target, excitations_J=[t['energy'] for t in resp['transitions']])
    for label, parity in [('ground', 0), ('response', 1)]:
        dim, n = resp[label]['dimension'], len(resp[label]['energies'])
        v = np.memmap(d / (label + '.v'), dtype='<c8', mode='r').reshape(dim, n)
        keys = np.memmap(d / (label + '.rep'), dtype='<u8', mode='r').reshape(dim, 2)
        m = np.memmap(d / (label + '.m'), dtype='u1', mode='r').reshape(dim)
        # Histograms of m = sum_i(1 - Sz_i) and l = number of sites in Sz=-1.
        # Orbit representatives already refer to orthonormal Bloch sums.
        bins = (2*N+1)*(N+1)
        hist = np.zeros((n, bins))
        one = {}
        chunk = 2**19
        for start in range(0, dim, chunk):
            sel = slice(start, min(start+chunk, dim))
            k = keys[sel]
            l = np.bitwise_count(k[:, 1])
            count = np.bitwise_count(k[:, 0]) + l
            assert np.array_equal(count, m[sel])
            assert np.all(count % 2 == parity) and not np.any(k[:, 1] & ~k[:, 0])
            flat = count.astype('int64')*(N+1) + l
            powers = np.abs(v[sel].astype('complex128'))**2
            for j in range(n):
                hist[j] += np.bincount(flat, powers[:, j], minlength=bins)
            for i in np.flatnonzero(count == 1):
                site = int(k[i, 0]).bit_length() - 1
                assert site in (0,1,2) and site not in one
                z = v[start+i].astype('complex128')
                one[site] = {'real':z.real.tolist(), 'imag':z.imag.tolist()}
        norm = hist.sum(axis=1)
        assert np.max(np.abs(norm - 1)) < 1e-5
        p = (hist/norm[:,None]).reshape(n, 2*N+1, N+1)
        pm = p.sum(axis=2)
        rows = []
        for j in range(n):
            rows.append(dict(index=j, norm_sq=float(norm[j]),
                       normalized_by_m={int(b): float(pm[j,b]) for b in np.flatnonzero(pm[j])},
                       by_m_and_double_sites=[dict(m=int(b), sites_Sz_minus_one=int(a), probability=float(p[j,b,a]))
                                              for b,a in zip(*np.nonzero(p[j]))],
                       mean_m=float(pm[j] @ np.arange(2*N+1))))
            if parity:
                print(f'N{N} state {j}   m=1 {pm[j,1]:.9f}   m=3 {pm[j,3]:.9f}   m=3 with Sz=-1 {p[j,3,1]:.9f}   m>=5 {pm[j,5:].sum():.9f}')
        if parity:
            assert len(one) == 3
            out['one_flip_amplitudes_ABC'] = [one[s] for s in range(3)]
        else:
            assert abs(1 - rows[0]['mean_m']/N - resp[label]['mean_Sz']) < 2e-6
        out[label] = rows
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = [analyze(args.root, N, r) for N,r in [(48,28), (60,61)]]
    (ROOT/'sector_weights.json').write_text(json.dumps(result, indent=2)+'\n')
