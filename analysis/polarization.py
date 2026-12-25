"""Compare complex transition profiles and the signed overlap of the saved states."""
from itertools import combinations
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))

def amp(t):
    a=np.array(t['amplitude_real'])+1j*np.array(t['amplitude_imag'])
    assert a.shape==(3,2)
    w=abs(a)**2
    np.testing.assert_allclose((w[:,1]-w[:,0])/w.sum(axis=1),t['eta'],rtol=0,atol=1e-12)
    return a

def unit(x):
    return x/np.linalg.norm(x)

def squared(a,b):
    return float(abs(np.vdot(unit(a),unit(b)))**2)

def profiles(x,y):
    a,b=amp(x),amp(y)
    # Interleaved raising, lowering channels. G reverses the sign on raising.
    u,v=unit(a).ravel(),unit(b*[-1,1]).ravel()
    mu=float(abs(np.vdot(u,v)))
    assert abs(mu-abs(np.vdot(a[:,1],b[:,1])-np.vdot(a[:,0],b[:,0]))/
               (np.linalg.norm(a)*np.linalg.norm(b)))<1e-14
    diff=np.outer(u,u.conj())-np.outer(v,v.conj())
    ev=np.linalg.eigvalsh(diff)[-1]
    assert abs(ev-np.sqrt(1-mu**2))<2e-13
    return dict(F=squared(a,b),F_site=[squared(z,w) for z,w in zip(a,b)],
                B_share=[float(np.linalg.norm(unit(d)[1])**2) for d in (a,b)],
                mu=mu,max_smaller_fit=float((1+ev)/2))

def analyze():
    calc=read('comparison.json')
    assert calc['channel_order']==['A+','A-','B+','B-','C+','C-']
    sw_record=next(r for r in calc['records'] if r['label']=='normal_ordered_S1')
    sw=sw_record['transitions'][1]
    assert sw['index']==1 and sw['ABC']=='+-+'
    sw_amp=amp(sw)
    harmonic=[]
    for ref in calc['records'][:2]:
        m=[profiles(x,y)['mu'] for x,y in combinations(ref['transitions'],2)]
        assert max(m)<1e-12
        harmonic.append(dict(label=ref['label'],metric_overlaps=m))
    out=[]
    for rec,gram in zip(calc['records'][2:],read('sector_gram.json')):
        n,r=gram['N'],gram['round']
        ts=rec['transitions']
        assert [t['index'] for t in ts]==[0,1,2,3]
        assert [t['in_window'] for t in ts]==[False,True,True,False]
        # Eq. (7) for the middle harmonic reference vs each line, not L vs H.
        # Slice both complex vectors BEFORE normalization on B.
        sw_comparison={}
        for name,t in zip(('L','H','U'),ts[1:4]):
            a=amp(t)
            fb=squared(sw_amp[1],a[1])
            # Independent expression using the determinant of the two spinors.
            x,y=sw_amp[1],a[1]
            orth=abs(x[0]*y[1]-x[1]*y[0])**2/(np.vdot(x,x).real*np.vdot(y,y).real)
            assert abs(fb+orth-1)<1e-12
            sw_comparison[name]=dict(F_B=float(fb),F_all=squared(sw_amp,a))
        pair=profiles(*ts[1:3])
        assert abs(pair['F']-rec['pair_polarization_cosine_sq'])<1e-13
        changes=[]
        distance=0.
        for j in [r-1,r]:
            c=read(f'inputs/complete_floor/N{n}_full6_7_round{j}/comparison.json')
            assert all([t['index'] for t in c[k]]==[1,2] for k in ['old','new'])
            old,new=[profiles(*c[k]) for k in ['old','new']]
            tracked=np.diag(c['squared_overlap'])
            assert np.all((tracked>0.9999998)&(tracked<=1))
            distance+=float(np.sum(np.sqrt(2-2*np.sqrt(tracked))))
            changes.append(dict(step=j,F=abs(new['F']-old['F']),
                F_B=abs(new['F_site'][1]-old['F_site'][1]),mu=abs(new['mu']-old['mu'])))
        assert abs(new['F']-pair['F'])<1e-13
        near=[profiles(t,ts[3]) for t in ts[1:3]]
        one,three,more,total=gram['sectors']
        double,single=gram['m3_patterns']
        def z(t):
            return complex(t['overlap_real'],t['overlap_imag'])
        for g in gram['sectors']+gram['m3_patterns']:
            assert abs(g['cosine_squared']-abs(z(g))**2/(g['P_low']*g['P_high']))<1e-13
        assert abs(z(double)+z(single)-z(three))<2e-12
        assert abs(z(one)+z(three)+z(more)-z(total))<2e-12
        assert z(one).real>0 and abs(z(one).imag)<1e-13
        frac={g['m']:-z(g).real/z(one).real for g in [three,double,single,more]}
        # Compare either of the last two preceding bases with the final one.
        assert distance<abs(z(one))
        limit=distance*(1+abs(z(double)/z(one)))/(abs(z(one))-distance)
        out.append(dict(N=n,step=r,pair=pair,vs_upper_neighbor=near,
                    vs_middle_SW=sw_comparison,
                    step_changes=changes,cancellation_fractions=frac,
                    F1=one['cosine_squared'],F3=three['cosine_squared'],
                    accumulated_distance=distance,max_ratio_difference=limit,
                    absolute_state_overlap=abs(z(total))))
    return dict(harmonic=harmonic,clusters=out)

if __name__=='__main__':
    result=analyze()
    s=json.dumps(result,indent=2)
    (ROOT/'polarization.json').write_text(s+'\n',encoding='utf8')
    with (ROOT.parent/'data'/'B_only_SW.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['N','step','line','reference','squared_overlap_B','squared_overlap_all'])
        for d in result['clusters']:
            for name,row in d['vs_middle_SW'].items():
                w.writerow([d['N'],d['step'],name,'normal_ordered_S1_middle',row['F_B'],row['F_all']])
    print(s)
