"""Optional one-pass read of both saved quantum Ritz pairs. No solver calls."""
import argparse, json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = Path('complete_floor')


def read_pair(base, prev):
    n, r = prev['N'], prev['round']
    d = base / f'N{n}_full6_7_round{r}'
    rec = json.loads((d/'response.json').read_text())
    assert [t['energy'] for t in rec['transitions']] == prev['excitations_J']
    a,b=prev['indices']
    m=np.memmap(d/'response.m',dtype='u1',mode='r')
    v=np.memmap(d/'response.v',dtype='<c8',mode='r').reshape(len(m),len(rec['transitions']))
    rep=np.memmap(d/'response.rep',dtype='<u8',mode='r').reshape(len(m),2)
    gram=np.zeros((2*n+1,2,2),complex)
    groups=np.zeros((2,2,2),complex)
    for step in range(0,len(m),2**19):
        s=slice(step,step+2**19)
        x=v[s,a].astype(complex)
        y=v[s,b].astype(complex)
        cross=x.conj()*y
        # Within m=3, the second site mask distinguishes (2,1) from (1,1,1).
        idx=np.flatnonzero(m[s]==3)
        if idx.size:
            count=np.bitwise_count(rep[s][idx])
            assert np.all(count.sum(axis=1)==3) and np.max(count[:,1])<=1
            for l in [0,1]:
                j=idx[count[:,1]==l]
                z=np.stack((x[j],y[j]),axis=1)
                groups[l]+=z.conj().T @ z
        def collect(z):
            return np.bincount(m[s],weights=z,minlength=2*n+1)
        gram[:,0,0]+=collect(abs(x)**2)
        gram[:,1,1]+=collect(abs(y)**2)
        gram[:,0,1]+=collect(cross.real)+1j*collect(cross.imag)
    gram[:,1,0]=gram[:,0,1].conj()
    scale=np.sqrt(gram.sum(0).diagonal().real)
    gram/=np.outer(scale,scale)
    groups/=np.outer(scale,scale)
    np.testing.assert_allclose(groups.sum(0),gram[3],atol=2e-12,rtol=0)
    for j,k in enumerate([a,b]):
        for row in prev['response'][k]['by_m_and_double_sites']:
            if row['m']==3:
                assert abs(groups[row['sites_Sz_minus_one'],j,j]-row['probability'])<1e-11
    for j,k in enumerate([a,b]):
        for sector,p in prev['response'][k]['normalized_by_m'].items():
            assert abs(gram[int(sector),j,j]-p) < 1e-10
    angle=np.angle(gram[1,0,1])
    phase=np.exp(-1j*angle)
    rows=[]
    for label,g in [('1',gram[1]),('3',gram[3]),('>=5',gram[5:].sum(0)),('all',gram.sum(0)),
                    ('2,1',groups[1]),('1,1,1',groups[0])]:
        pl,ph=g.diagonal().real
        z=g[0,1]*phase
        rows.append(dict(m=label,P_low=float(pl),P_high=float(ph),overlap_real=float(z.real),
            overlap_imag=float(z.imag),cosine_squared=float(abs(z)**2/(pl*ph))))
        print(n,label,rows[-1])
    assert abs(gram.sum(0)[0,1])<1e-3
    return dict(N=n,round=r,relative_phase_rad=float(-angle),sectors=rows[:4],m3_patterns=rows[4:])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    src=parser.parse_args().root
    data=[read_pair(src,k) for k in json.loads((HERE/'sector_weights.json').read_text())]
    (HERE/'sector_gram.json').write_text(json.dumps(data,indent=2)+'\n')
