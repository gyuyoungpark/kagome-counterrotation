"""Compare the two-word implementation to the independent Cartesian-N12 backend."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np

from run import backend, binary, combine, KEY, matrix, seed, HERE

def main():
    sys.path.insert(0,str(HERE.parent))
    from quantum_ed import Cluster
    c=Cluster(4,(1,2))
    geo=(4,1,2)
    rng=np.random.default_rng(274)
    residuals={}
    qgs={}
    with tempfile.TemporaryDirectory(prefix='wide_basis_test_') as tmp:
        path=Path(tmp)
        def compare(k,p,m):
            b=c.basis(k,p)
            keys=seed(geo,k,p,m,path/f'r{p}.bin')
            occ,two=keys['occ'],keys['two']
            digits=((occ[:,None] >> np.arange(c.n,dtype=np.uint64))&1)+                   ((two[:,None] >> np.arange(c.n,dtype=np.uint64))&1)
            code=(digits.astype(np.int64)@c.powers)
            old=b['row'][code]
            assert len(set(old))==len(old) and min(old)>=0
            phase=np.exp(-1j*b['k']*c.shift[code])
            H=c.hamiltonian(c.components(b),1.,6.)
            newpath=path/f'h{p}'
            backend('matrix',geo,k,path/f'r{p}.bin',6,.1,newpath)
            new=matrix(newpath).toarray()
            expected=phase.conj()[:,None]*H[old][:,old].toarray()*phase[None,:]
            expected+=np.eye(len(old))*8.1*c.n
            error=float(abs(new-expected).max())
            assert error<1.e-12
            residuals['matrix_'+str(p)]=error
            return b,old,phase,H,keys
        bg,gi,gphase,gH,gkeys=compare(0,0,4)
        be,ei,ephase,eH,ekeys=compare(1,1,5)
        g=rng.normal(size=len(gi))+1j*rng.normal(size=len(gi))
        g/=np.linalg.norm(g)
        g.tofile(path/'ground.vec')
        oldg=np.zeros(bg['dim'],complex)
        oldg[gi]=g*gphase
        source,_=c.sources(oldg,bg,be)
        backend('source',geo,1,path/'r0.bin',path/'r1.bin',path/'ground.vec',path/'source')
        new=binary(path/'source',np.complex128).reshape(-1,6)
        error=float(abs(new-source[ei]*ephase.conj()[:,None]).max())
        assert error<1e-12
        residuals['all_six_sources']=error
        backend('source-norm',geo,1,path/'r0.bin',path/'ground.vec',path/'total_norms')
        assert np.max(abs(np.sum(abs(source)**2,axis=0)-binary(path/'total_norms',np.float64)))<1e-10
        v=rng.normal(size=len(ei))+1j*rng.normal(size=len(ei))
        v/=np.linalg.norm(v)
        v.tofile(path/'resp.vec')
        exact=np.linalg.norm(eH[np.setdiff1d(np.arange(be['dim']),ei)][:,ei]@(v*ephase))
        rows=[]
        for i in range(4):
            out=path/f'audit{i}'
            backend('audit',geo,1,path/'r1.bin',path/'resp.vec',i,4,0,9,0,int(i==0),200000,out)
            rows.append(json.loads(Path(str(out)+'.json').read_text()))
        reconstructed=combine(rows)
        error=abs(reconstructed['external_upper']-exact)
        assert error<1e-12
        residuals['bucketed_external_norm_error']=error
        residuals['sketch_test_relative_deviation']=float(reconstructed['external_sketch_estimate']/exact-1)
        assert abs(residuals['sketch_test_relative_deviation'])<.02
    (HERE/'N12_backend_validation.json').write_text(json.dumps(residuals,indent=2)+'\n')
    print(residuals)

if __name__=='__main__':main()
