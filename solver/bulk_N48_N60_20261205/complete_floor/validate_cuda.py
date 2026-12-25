"""Run on the CUDA workstation before solving the large response."""
import tempfile
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
import cupy as cp
from prepare import run
from solve import Packed
from cuda_solver import CudaPacked,cuda_eigh

def main():
    with tempfile.TemporaryDirectory(prefix='cuda_matvec_') as td:
        p=Path(td)
        run('seed',4,1,2,1,1,3,p/'rep')
        run('packed',4,1,2,1,p/'rep',6,.1,p/'check')
        C=Packed(p/'check',1)
        G=CudaPacked(C)
        rng=np.random.default_rng(136)
        x=(rng.normal(size=C.n)+1j*rng.normal(size=C.n)).astype(np.complex64)
        x/=np.linalg.norm(x)
        err=float(np.linalg.norm(cp.asnumpy(G.multiply(cp.asarray(x)))-C.multiply(x,np.complex64)))
        assert err<2e-5,err
        dense=np.column_stack([C.multiply(v,np.complex128) for v in np.eye(C.n)])
        e,_=cuda_eigh(C,x,3,16)
        np.testing.assert_allclose(np.sort(e),eigvalsh(dense)[:3],atol=4e-5,rtol=0)
        print('CUDA compact operator and three lowest eigenvalues validated',err)

if __name__=='__main__':main()
