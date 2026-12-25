"""Kagome FM spin waves and comparison with archived selected-basis spectra.

python compare.py        (uses bundled small inputs, or sibling results zip)
No quantum solver or checkpoint modification. Energies in J, hbar = 1.
"""
from pathlib import Path
import csv
import json
import platform
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / 'Kagome_N48_N60_results.zip'
S, J, F, A, h = 1., 1., 1., 6., .1
Q = np.array([np.pi/2, np.pi])
G = np.diag([1.,1.,1.,-1.,-1.,-1.])
WINDOW = (9.15, 10.40)
GEO = {48: (16,1,10,4), 60: (20,1,6,5)}
ROUNDS = {48:28, 60:61}
BONDS = [(0,1,(0,0),0), (0,1,(-1,0),0),
         (0,2,(0,0),1), (0,2,(0,-1),1),
         (1,2,(0,0),2), (1,2,(1,-1),2)]


def layer(q, onsite):
    # Basis (a_q, a^dagger_-q), a_q = sum_R exp(-iqR) a_R / sqrt(Ncell).
    T = np.eye(3, dtype=complex) * onsite
    B = np.zeros((3,3), complex)
    for i,j,dr,p in BONDS:
        z = np.exp(1j * (q @ dr))
        t = -S*(J+F/2)
        b = -S*F/2 * np.exp(2j*np.pi*p/3)
        T[i,j] += t*z
        T[j,i] += t*z.conjugate()
        B[i,j] += b*z
        B[j,i] += b*z.conjugate()
    return T,B


def bdg(q, onsite):
    T,B = layer(q, onsite)
    Tm,Bm = layer(-q, onsite)
    assert np.allclose(Bm.T, B, atol=1e-14)
    H = np.block([[T, B],[B.conj().T, Tm.T]])
    assert np.linalg.norm(H - H.conj().T) < 1e-13
    assert np.linalg.eigvalsh(H).min() > 0.
    ev, w = np.linalg.eig(G @ H)
    assert abs(ev.imag).max() < 1.e-12
    ids = np.argsort(ev.real)
    assert np.sum(ev.real > 0) == 3
    e, w = ev.real[ids[-3:]], w[:,ids[-3:]]
    nrm = np.diag(w.conj().T @ G @ w).real
    assert np.all(nrm > 0)
    w /= np.sqrt(nrm)
    # Choose a reproducible phase, with the A particle component real.
    w *= np.exp(-1j*np.angle(w[0]))
    residual = float(np.linalg.norm(G @ H @ w - w*e))
    para_error = float(np.linalg.norm(w.conj().T @ G @ w - np.eye(3)))
    # Creation amplitudes of O^+(q) = sqrt(2S) a_-q and O^-(q) = sqrt(2S) a_q^dagger.
    d = np.sqrt(2*S)*np.stack([w[3:].T.conj(), w[:3].T.conj()],axis=-1)
    return e,d,dict(eigen_residual=residual, metric_error=para_error)


def realspace(N, onsite, E, d):
    """Independent check using real transverse Cartesian Hessian on each torus."""
    nc,l1,l2,k = GEO[N]
    phase = 2*np.pi*k/nc
    assert np.allclose(np.exp(1j*phase*np.array([l1,l2])),np.exp(1j*Q))
    K = np.eye(2*N)*onsite
    for t in range(nc):
        for a,b,(x,y),p in BONDS:
            u = (t+l1*x+l2*y)%nc
            i,j = 2*(3*t+a), 2*(3*u+b)
            theta = np.pi*p/3
            bond = np.array([np.cos(theta),np.sin(theta)])
            block = -S*(J*np.eye(2) + F*np.outer(bond,bond))
            K[i:i+2,j:j+2] += block
            K[j:j+2,i:i+2] += block.T
    P = np.kron(np.eye(N), np.array([[0.,-1.],[1.,0.]]))
    C = np.kron((np.exp(1j*phase*np.arange(nc))/np.sqrt(nc))[:,None], np.eye(6))
    D = -1j*P @ K
    e,w = np.linalg.eig(C.conj().T @ D @ C)
    ids = np.argsort(e.real)[-3:]
    w, e = w[:,ids], e[ids]
    M = C.conj().T @ (-1j*P) @ C
    w /= np.sqrt(np.diag(w.conj().T @ M @ w).real)
    x,y = w.T[:,0::2],w.T[:,1::2]
    dcart = np.sqrt(S)*np.stack([(x-1j*y).conj(),(x+1j*y).conj()],axis=-1)
    dcart *= np.exp(-1j*np.angle(dcart[:,0,1]))[:,None,None]
    err = dict(max_energy_error=float(abs(e-E).max()),
               max_complex_amplitude_error=float(abs(dcart-d).max()),
               realspace_mode_residual=float(np.linalg.norm(D @ C @ w - (C @ w)*e)))
    assert max(err.values()) < 1e-11
    return dict(geometry=GEO[N], minimum_stiffness=float(np.linalg.eigvalsh(K).min()), **err)


def cosine2(d1,d2):
    return float(abs(np.vdot(d1,d2))**2 / (np.vdot(d1,d1).real*np.vdot(d2,d2).real))


def mode(i, e, d, source):
    wp,wm = (abs(d)**2).T
    eta = (wm-wp)/(wm+wp)
    return dict(index=i,energy=float(e), Bplus_weight=float(wp[1]), Bplus_fraction=float(wp[1]/source),
                eta=eta.tolist(), ABC=''.join('+' if x>0 else '-' if x<0 else '0' for x in eta),
                in_window=bool(WINDOW[0] <= e <= WINDOW[1]),
                amplitude_real=d.real.tolist(), amplitude_imag=d.imag.tolist())


def harmonic(name, onsite):
    e,d,checks = bdg(Q, onsite)
    em,dm,_ = bdg(-Q, onsite)
    commutator = (abs(d[:,:,1])**2).sum(0) - (abs(dm[:,:,0])**2).sum(0)
    checks['commutator_error'] = float(abs(commutator-2*S).max())
    checks['reciprocal_energy_error'] = float(abs(e-em).max())
    assert max(checks.values()) < 1e-11
    for N in GEO:
        checks[f'N{N}'] = realspace(N, onsite, e, d)
    norm = float(np.sum(abs(d[:,1,0])**2))
    rows = [mode(i,ei,di,norm) for i,(ei,di) in enumerate(zip(e,d))]
    assert [t['ABC'] for t in rows] == ['+++','+-+','+++']
    assert abs(sum(t['Bplus_fraction'] for t in rows)-1) < 1e-13
    print(name, 'onsite', onsite, 'full B+ norm squared', norm)
    for row in rows:
        print(row['energy'], row['Bplus_weight'], row['Bplus_fraction'], row['eta'])
    print('validation',checks)
    return dict(label=name, onsite_J=onsite, source_norm_B_plus=norm, transitions=rows,
                target_count=sum(t['in_window'] for t in rows), gap_J=None, checks=checks), d


def load_record(N,r,filename):
    name = f'complete_floor/N{N}_full6_7_round{r}/{filename}'
    p = ROOT/'inputs'/name
    if ARCHIVE.exists():
        with zipfile.ZipFile(ARCHIVE) as z:
            data = z.read(name)
        if p.exists():
            assert p.read_bytes()==data
        else:
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(data)
    return json.loads(p.read_bytes())


def quantum(N, ref):
    r = ROUNDS[N]
    rec = load_record(N,r,'response.json')
    decision = load_record(N,r,'audit_decision.json')
    audit = load_record(N,r,'audit_b64_t0/summary.json')
    comp = [load_record(N,j,'comparison.json') for j in (r-1,r)]
    assert all(c['passes_pairwise_stability_check'] and all(c['checks'].values()) for c in comp)
    assert rec['covers_target_window'] and rec['N']==N
    norm = rec['source_norm_B_plus']
    rows,ds = [],[]
    for t in rec['transitions']:
        d = np.array(t['amplitude_real'])+1j*np.array(t['amplitude_imag'])
        m = mode(t['index'],t['energy'],d,norm)
        for key in ['Bplus_fraction','Bplus_weight','eta']:
            assert np.max(abs(np.array(m[key])-t[key])) < 1.e-12
        m['polarization_cosine_sq'] = cosine2(ref,d)
        rows.append(m)
        ds.append(d)
    pair = [t for t in rows if t['in_window']]
    assert [t['index'] for t in pair] == decision['indices'] == [1,2]
    assert [t['ABC'] for t in pair] == ['+-+','+-+']
    gap = pair[1]['energy']-pair[0]['energy']
    assert abs(gap - decision['gap']) < 1e-12
    for j,i in enumerate(decision['indices']):
        a = audit[f'response_{i}']
        assert a['audited_buckets'] == decision['audited_response_buckets'][j]
        assert abs(a['external_lower']-decision['external_lower'][j]) < 1e-12
        assert a.get('external_upper') == decision['external_upper'][j]
    if N==48:
        total = sum(decision['external_upper'])+sum(decision['internal_residual'])+2*decision['per_state_packed_rounding_allowance']
        assert decision['audited_response_buckets']==[64,64] and total < gap
        assert abs(total-decision['radius_sum']) < 1e-12
    else:
        assert sum(decision['external_lower']) > gap and decision['radius_sum'] is None
    w = sum(t['Bplus_weight'] for t in pair)
    centroid = sum(t['energy']*t['Bplus_weight'] for t in pair)/w
    obs = dict(label=f'N{N}_round{r}', dimension=rec['response']['dimension'], source_norm_B_plus=norm,
               gap_J=gap, pair_Bplus_weight=w,pair_Bplus_fraction=w/norm, pair_centroid_J=centroid,
               pair_polarization_cosine_sq=cosine2(ds[1],ds[2]),
               last_two_steps_max_fraction_change_pp=100*max(max(c['absolute_fraction_changes']) for c in comp),
               last_two_steps_max_energy_change_J=max(max(c['absolute_energy_changes']) for c in comp),
               last_two_steps_max_gap_change_J=max(c['absolute_gap_change'] for c in comp),
               last_two_steps_min_squared_overlap=min(min(np.diag(c['squared_overlap'])) for c in comp))
    print(obs)
    for t in pair:
        print(t['energy'],t['Bplus_fraction'],t['eta'],t['polarization_cosine_sq'])
    return dict(**obs, transitions=rows, audit_decision=decision)


def main():
    print('Python', platform.python_version(), 'NumPy', np.__version__)
    normal, ref = harmonic('normal_ordered_S1', 4*J*S+(2*S-1)*A+h)
    strict, _ = harmonic('leading_LSWT', 4*J*S+2*S*A+h)
    assert normal['target_count']==1 and strict['target_count']==0
    records = [normal, strict]+[quantum(N,ref[1]) for N in GEO]
    if (ROOT/'sector_weights.json').exists() and (ROOT/'source_projection.json').exists():
        vectors = json.loads((ROOT/'sector_weights.json').read_text())
        sources = json.loads((ROOT/'source_projection.json').read_text())
        for data,vec,src in zip(records[2:],vectors,sources):
            assert data['label'] == f"N{vec['N']}_round{vec['round']}"
            assert src['N'] == vec['N'] and src['source_norm_sq']==data['source_norm_B_plus']
            assert vec['excitations_J'] == [t['energy'] for t in data['transitions']]
            columns = np.array([np.array(z['real'])+1j*np.array(z['imag']) for z in vec['one_flip_amplitudes_ABC']])
            bsrc = np.array(src['source_m1_ABC_real'])+1j*np.array(src['source_m1_ABC_imag'])
            for j,t in enumerate(data['transitions']):
                s = vec['response'][j]
                p = s['normalized_by_m']
                assert abs(np.linalg.norm(columns[:,j])**2/s['norm_sq']-p['1']) < 1.e-12
                dplus = complex(t['amplitude_real'][1][0],t['amplitude_imag'][1][0])
                ratios = src['projections'][j]
                ratio = complex(ratios['relative_real'][0],ratios['relative_imag'][0])
                assert abs(np.vdot(columns[:,j],bsrc)/dplus-ratio) < 1.e-12
                t.update(P1=p['1'],P3=p['3'],P_ge5=1-p['1']-p['3'],
                         one_flip_cosine_sq_to_u=cosine2(columns[:,j],ref[1,:,1].conj()),
                         Bplus_m1_to_full_amplitude_modulus=abs(ratio))
                if t['in_window']:
                    print(data['label'],j,'P1,P3',t['P1'],t['P3'],'one-flip cosine squared',
                          t['one_flip_cosine_sq_to_u'],'B+ m1/full amplitude modulus',abs(ratio))
    sets = dict(parameters=dict(S=S,J=J,F=F,A=A,h=h,q_dot_a=Q.tolist(),window_J=WINDOW),
                channel_order=['A+','A-','B+','B-','C+','C-'],records=records)
    (ROOT/'comparison.json').write_text(json.dumps(sets,indent=2,allow_nan=False)+'\n')
    with (ROOT/'peaks.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['method','index0','energy_J','in_window','Bplus_weight','full_Bplus_norm_squared',
                     'Bplus_pct','eta_A','eta_B','eta_C','window_pair_gap_J','polarization_cosine_sq_to_S1_middle',
                     'P1','P3','P_ge5','one_flip_cosine_sq_to_u','Bplus_m1_to_full_amplitude_modulus'])
        for r in records:
            for t in r['transitions']:
                wr.writerow([r['label'],t['index'],t['energy'],t['in_window'],t['Bplus_weight'],
                             r['source_norm_B_plus'],100*t['Bplus_fraction'],*t['eta'],
                             r['gap_J'] if t['in_window'] else None,t.get('polarization_cosine_sq'),
                             t.get('P1'),t.get('P3'),t.get('P_ge5'),t.get('one_flip_cosine_sq_to_u'),
                             t.get('Bplus_m1_to_full_amplitude_modulus')])
    print('PASS harmonic, real-space, q, source, quantum, convergence and archived audit checks')


if __name__ == '__main__':
    main()
