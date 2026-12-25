"""Check compressed matrix, six source elements, and exact residual partitions."""
import json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
from solve import Packed
from prepare import HERE,ROOT,run
sys.path.insert(0,str(ROOT))
from run import KEY,matrix,backend

def main():
    with tempfile.TemporaryDirectory(prefix='packed_test_') as tmp:
        p=Path(tmp)
        run('seed',4,1,2,0,0,4,p/'ground.rep')
        run('seed',4,1,2,1,1,5,p/'response.rep')
        run('packed',4,1,2,1,p/'response.rep',6.,.1,p/'compact')
        backend('matrix',(4,1,2),1,p/'response.rep',6.,.1,p/'standard')
        H=matrix(p/'standard')
        P=Packed(p/'compact',1)
        rng=np.random.default_rng(251)
        v=(rng.normal(size=H.shape[0])+1j*rng.normal(size=H.shape[0])).astype(np.complex64)
        v/=np.linalg.norm(v)
        ref=H@v
        packed=P.multiply(v,np.complex128)
        err=float(np.max(abs(packed-ref)))
        assert err<1e-9
        ng=(p/'ground.rep').stat().st_size//16
        g=(rng.normal(size=ng)+1j*rng.normal(size=ng)).astype(np.complex64);g/=np.linalg.norm(g)
        g.astype(np.complex128).tofile(p/'exact.vec')
        g.tofile(p/'ground.v');v.tofile(p/'response.v')
        backend('source',(4,1,2),1,p/'ground.rep',p/'response.rep',p/'exact.vec',p/'source')
        B=np.fromfile(p/'source',np.complex128).reshape(-1,6)
        run('compact-source',4,1,2,1,p/'ground.rep',p/'response.rep',p/'ground.v',p/'response.v',1,p/'observed')
        amps=np.fromfile(p/'observed.amp',np.complex128)
        amp_err=float(np.max(abs(amps-v.conj()@B)))
        assert amp_err<1e-12
        backend('source-norm',(4,1,2),1,p/'ground.rep',p/'exact.vec',p/'ref_norm')
        norm_err=float(abs(np.fromfile(p/'observed.norm')[0]-np.fromfile(p/'ref_norm')[2]))
        assert norm_err<1e-12
        v.astype(np.complex128).tofile(p/'exterior.vec')
        bucket_error=[]
        total=0.
        for j in range(4):
            subprocess.run([str(HERE/'floor_audit'),*map(str,(4,1,2,1,p/'response.rep',p/'response.v',
                          1,0,5,4,j,0.,2,p/'normal.json',0,16))],check=True)
            backend('audit',(4,1,2),1,p/'response.rep',p/'exterior.vec',j,4,16,7,0.,0,200000,p/'exact')
            a=json.loads((p/'normal.json').read_text())
            b=json.loads((p/'exact.json').read_text())
            bucket_error.append(abs(a['sample_norm_lower']-np.sqrt(b['squared_norm'])/np.linalg.norm(v.astype(np.complex128))))
            total+=a['sample_norm_raw']**2
            picked=np.fromfile(p/'normal.json.next',KEY)
            reference=np.sort(np.fromfile(p/'exact.next',KEY))
            np.testing.assert_array_equal(picked,reference)
        assert max(bucket_error)<1e-12
        np.column_stack((v,1j*v)).tofile(p/'two.v')
        subprocess.run([str(HERE/'probe'),*map(str,(4,1,2,1,p/'response.rep',p/'two.v',
                        2,0,1,5,len(v),2,p/'probe.json'))],check=True)
        probe=np.array(json.loads((p/'probe.json').read_text())['external_lower'])
        probe_error=float(np.max(np.abs(probe-np.sqrt(total))))
        assert probe_error<1e-12
        out=dict(packed_matrix_max_error=err,source_amplitude_max_error=amp_err,
                 full_Bplus_norm_error=norm_err,max_bucket_error=max(bucket_error),
                 exact_top16_exterior_keys_match_in_all_four_buckets=True,
                 probe_matches_complete_forward_audit=probe_error)
        (HERE/'validation.json').write_text(json.dumps(out,indent=2)+'\n')
        print(out)

if __name__=='__main__':main()
