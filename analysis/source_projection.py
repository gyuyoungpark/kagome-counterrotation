"""Decompose the B+ source by m. Only m=2,4 ground rows are needed for m'=1,3."""
import argparse
import json
import numpy as np
from sector_weights import DEFAULT, ROOT


def orbit(key, N):
    mask = (1<<N)-1
    b = key
    best, step = key, 0
    for r in range(1,N//3+1):
        x,y = b
        b = ((x<<3 & mask) | x>>(N-3), (y<<3 & mask) | y>>(N-3))
        if b == key:
            return best,r,(-step)%r
        if b < best:
            best,step = b,r
    raise ValueError(key)


def selected(d,label,mset,ncols):
    m = np.memmap(d/(label+'.m'), 'u1', 'r')
    keys = np.memmap(d/(label+'.rep'), '<u8', 'r').reshape(len(m),2)
    v = np.memmap(d/(label+'.v'),'<c8','r').reshape(len(m),ncols)
    indices = np.flatnonzero((m==mset[0]) | (m==mset[1]))
    return m[indices],keys[indices],v[indices].astype(complex)


def analyze(root,N,r):
    d = root / f'N{N}_full6_7_round{r}'
    rec = json.loads((d/'response.json').read_text())
    n = len(rec['transitions'])
    full = np.array([complex(t['amplitude_real'][1][0], t['amplitude_imag'][1][0]) for t in rec['transitions']])
    m,gkeys,gv = selected(d,'ground',[2,4],1)
    mp,ekeys,ev = selected(d,'response',[1,3],n)
    index = {tuple(map(int,key)):i for i,key in enumerate(ekeys)}
    src = np.zeros(len(ekeys),complex)
    cells = N//3
    for (x,y),a in zip(gkeys,gv[:,0]):
        x,y = int(x),int(y)
        key,p,_ = orbit((x,y),N)
        assert key == (x,y)
        for t in range(cells):
            bit = 1 << (3*t+1)
            if not x&bit:
                continue
            target = (x,y^bit) if y&bit else (x^bit,y)
            rep,p1,shift = orbit(target,N)
            if p1%4:
                continue
            src[index[rep]] += a * np.sqrt(2*p/(cells*p1)) * 1j**((t-shift)%4)
    w1,w3 = [float(np.linalg.norm(src[mp==b])**2) for b in (1,3)]
    z1,z3 = [ev[mp==b].conj().T @ src[mp==b] for b in (1,3)]
    rest = full-z1-z3
    norm = rec['source_norm_B_plus']
    assert w1+w3 < norm and w1 > .5*norm
    assert np.vdot(rest,rest).real < norm-w1-w3
    print(f'N{N}   B+ source m=1 {w1/norm:.8f}  m=3 {w3/norm:.8f}  rest {1-(w1+w3)/norm:.8f}')
    one = src[mp==1]
    assert np.array_equal(ekeys[mp==1,0],[1,2,4])
    result = dict(N=N,round=r,source_norm_sq=norm,source_norm_sq_by_m=[w1,w3,norm-w1-w3],
                  source_m1_ABC_real=one.real.tolist(),source_m1_ABC_imag=one.imag.tolist(),projections=[])
    for j in range(n):
        ratios = np.array([z1[j],z3[j],rest[j]])/full[j]
        print('state',j,'complex amplitude ratios', ratios)
        result['projections'].append(dict(index=j, terms=['m=1','m=3','m>=5'],
                relative_real=ratios.real.tolist(),relative_imag=ratios.imag.tolist()))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=type(DEFAULT), default=DEFAULT)
    root = parser.parse_args().root
    output = [analyze(root,N,r) for N,r in [(48,28),(60,61)]]
    (ROOT/'source_projection.json').write_text(json.dumps(output,indent=2)+'\n')
