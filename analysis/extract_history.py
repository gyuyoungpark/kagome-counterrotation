"""Extract the expansion history and final residual records from the original results ZIP.
The resulting CSV files are already included for stand-alone analysis.
"""
import json, csv, math, sys, zipfile
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'data'
DATA.mkdir(exist_ok=True)
rows=[]
res=[]
def write(name,rows):
    with (DATA/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

with zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else HERE.parents[1]/'Kagome_N48_N60_results.zip') as z:
    def read(name):
        return json.loads(z.read(name))
    for N,last in [(48,28),(60,61)]:
        initial=f'complete_floor/N{N}_full6_7'
        for r in range(last+1):
            prefix=initial+(f'_round{r}' if r else '')+'/'
            s=read(prefix+'response.json')
            conf=s['config']
            if r:
                assert (conf['selection_buckets'],conf['selection_per_bucket'],conf['selection_threshold'])==(16,60000,2e-7)
            indices=read(prefix+'tracked_indices.json')['indices'] if prefix+'tracked_indices.json' in z.namelist() else [1,2]
            assert indices==[1,2]
            a,b=[s['transitions'][i] for i in indices]
            assert a['energy']<b['energy']
            comp=read(prefix+'comparison.json') if r else None
            if r:
                assert abs(comp['gap']-(b['energy']-a['energy']))<1e-10
            dg=s['ground']['dimension']
            de=s['response']['dimension']
            row=dict(N=N,round=r,dim_even=dg,dim_odd=de,n_transitions=len(s['transitions']),
                     E_L=a['energy'],E_H=b['energy'],gap=b['energy']-a['energy'],eta_L_B=a['eta'][1],eta_H_B=b['eta'][1],
                     source_norm_sq=s['source_norm_B_plus'],fraction_L=a['Bplus_fraction'],fraction_H=b['Bplus_fraction'],
                     fraction_sum=a['Bplus_fraction']+b['Bplus_fraction'],
                     overlap_L_sq=comp['squared_overlap'][0][0] if r else '',
                     overlap_H_sq=comp['squared_overlap'][1][1] if r else '',
                     step_pass=comp['passes_pairwise_stability_check'] if r else '')
            rows.append(row)
            if r in [0,1,3,8,16,last-2,last-1,last]:
                print(N,r,dg,de,*[round(row[k],8) for k in ('E_L','E_H','gap','fraction_L','fraction_H','fraction_sum')])
        print('Steps',Counter((x['n_transitions'],x['step_pass']) for x in rows if x['N']==N))
        decision=read(prefix+'audit_decision.json')
        for label in ['ground_0','response_1','response_2']:
            path=prefix+'audit_b64_t0/'+label+'/'
            parts=[read(k) for k in z.namelist() if k.startswith(path) and k.endswith('.json')]
            parts.sort(key=lambda x:x['bucket'])
            assert [v['bucket'] for v in parts]==list(range(64 if N==48 else 24))
            for v in parts:
                assert v['buckets']==64 and v['dropped_vector_bound']==0.
                assert abs(v['sample_norm_raw']-v['sample_norm_lower'])<1e-13
                res.append(dict(N=N,round=last,vector=label,bucket=v['bucket'],norm=v['sample_norm_raw'],coordinates=v['coordinate_count']))
            norm=math.sqrt(math.fsum(v['sample_norm_raw']**2 for v in parts))
            print('external',N,label,norm)
            assert abs(norm-read(prefix+'audit_b64_t0/summary.json')[label]['external_lower'])<1e-12
        if N==48:
            inner=read(prefix+'verified_inner.json')
            assert [inner['response'][str(j)] for j in [1,2]]==decision['internal_residual']
            (DATA/'verified_inner_48.json').write_text(json.dumps(inner,indent=2)+'\n')
    for k in ('complete_floor/validation.json','N12_backend_validation.json'):
        (DATA/Path(k).name).write_bytes(z.read(k))
write('enlargements.csv',rows)
write('external_blocks.csv',res)
