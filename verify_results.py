"""Check the archived spin response and the residual sums with the Python standard library."""
from pathlib import Path
import csv
import json
import math
import sys

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
def read_json(name):
    return json.loads((BASE / name).read_text(encoding='utf-8-sig'))
def read_csv(name):
    with (BASE / name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def amplitudes(t):
    return [complex(x,y) for re,im in zip(t['amplitude_real'],t['amplitude_imag']) for x,y in zip(re,im)]
def norm2(x):
    return sum(abs(z)**2 for z in x)
def F(x,y,metric=False):
    signs = [-1,1]*3 if metric else [1]*len(x)
    assert len(x)==len(y)==len(signs)
    return abs(sum(i.conjugate()*j*sign for i,j,sign in zip(x,y,signs)))**2/(norm2(x)*norm2(y))
def eta(x):
    return (abs(x[3])**2-abs(x[2])**2)/norm2(x[2:4])
def exterior(blocks,n,key,count):
    sub = [r for r in blocks if r['N']==str(n) and r['vector']==key]
    assert sorted(int(r['bucket']) for r in sub)==list(range(count))
    return math.sqrt(math.fsum(float(r['norm'])**2 for r in sub))

local=read_csv('data/B_only_SW.csv')
assert len(local)==6
spec=read_json('analysis/comparison.json')
assert spec['channel_order']==['A+','A-','B+','B-','C+','C-']
recs={r['label']:r for r in spec['records']}
sw=amplitudes(recs['normal_ordered_S1']['transitions'][1])
grams={v['N']:v for v in read_json('analysis/sector_gram.json')}
hist=read_csv('data/enlargements.csv')
blocks=read_csv('data/external_blocks.csv')
assert len(hist)==91 and len(blocks)==264
for n,last,count in [(48,28,64),(60,61,24)]:
    print(f'\nN={n}, round {last}')
    r=recs[f'N{n}_round{last}']
    t=r['transitions']
    assert [v['index'] for v in t]==[0,1,2,3]
    assert [v['in_window'] for v in t]==[False,True,True,False]
    L,H,U=map(amplitudes,t[1:])
    print('SW vs target: whole profile F, B-only F, B-only kinematic min/max, B share (%)')
    for name,x in zip('LHU',(L,H,U)):
        a,b=eta(sw),eta(x)
        term=math.sqrt((1-a*a)*(1-b*b))
        lo,hi=(1+a*b-term)/2,(1+a*b+term)/2
        fb=F(sw[2:4],x[2:4])
        assert lo-1e-12<=fb<=hi+1e-12
        row,=[v for v in local if int(v['N'])==n and v['line']==name]
        assert int(row['step'])==last and row['reference']=='normal_ordered_S1_middle'
        assert abs(fb-float(row['squared_overlap_B']))<1e-12
        assert abs(F(sw,x)-float(row['squared_overlap_all']))<1e-12
        print(f'  {name}: {F(sw,x):.9f}  {fb:.9f}  [{lo:.9f}, {hi:.9f}]  {100*norm2(x[2:4])/norm2(x):.5f}')
    mu2=F(L,H,True)
    print(f'L-H F_B={F(L[2:4],H[2:4]):.8f} mu={math.sqrt(mu2):.8f} s*={(1+math.sqrt(1-mu2))/2:.8f}')
    g=grams[n]
    c1=next(v['overlap_real'] for v in g['sectors'] if v['m']=='1')
    c21=next(v['overlap_real'] for v in g['m3_patterns'] if v['m']=='2,1')
    print(f'Cancellation -Re(c21)/c1 = {-c21/c1:.9f}')
    seq=[v for v in hist if v['N']==str(n)]
    assert [int(x['round']) for x in seq]==list(range(last+1))
    assert all(v['step_pass']=='True' for v in seq[-2:])
    gap=t[2]['energy']-t[1]['energy']
    assert abs(gap-float(seq[-1]['gap']))<1e-12
    for v,x in zip('LH',[L,H]):
        f=abs(x[2])**2/r['source_norm_B_plus']
        assert abs(f-float(seq[-1]['fraction_'+v]))<1e-9
        print(f'  {v} B+ fraction (%) = {100*f:.6f}')
    a,b=[exterior(blocks,n,f'response_{i}',count) for i in (1,2)]
    print('  Ground exterior (partial if N=60)', exterior(blocks,n,'ground_0',count))
    if count==64:
        inner=read_json('data/verified_inner_48.json')['response']
        total=a+b+inner['1']+inner['2']+2*8*n*1e-10
        assert total<gap
        print(f'  gap={gap:.10f}, radius sum={total:.10f}, positive margin={gap-total:.10f}')
    else:
        assert a+b>gap
        print(f'  gap={gap:.10f}, exterior LOWER bound sum={a+b:.10f}, excess={a+b-gap:.10f}')
m=read_json('analysis/inputs/complete_floor/N60_full6_7/comparison.json')['squared_overlap']
print('\nN60 preliminary to step 0. Mean diagonal and half-sum of 2x2 squared overlaps')
print((m[0][0]+m[1][1])/2,sum(map(sum,m))/2)
p,q,r=[float(v['fraction_sum']) for v in read_csv('data/initial_N60.csv')]
print('Combined B+ change (percentage points), preliminary to step 0 and to final',100*(q-p),100*(r-p))
print('PASS. The six B-only and full-profile overlaps, peak fractions and residual tests agree with the supplied records.')
