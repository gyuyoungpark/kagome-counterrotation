"""Optional CuPy solver for the same compact Hermitian operator."""
import numpy as np

KERNEL=r'''
extern "C" __global__
void gather(const unsigned long long n, const int bits,
            const unsigned long long* ptr, const unsigned int* entries,
            const float* diagonal, const float2* coeff, const float2* x, float2* y){
    unsigned long long row=blockIdx.x*(unsigned long long)blockDim.x+threadIdx.x;
    if(row>=n)return;
    const unsigned int mask=(1U<<bits)-1;
    float2 out=make_float2(diagonal[row]*x[row].x,diagonal[row]*x[row].y);
    for(unsigned long long j=ptr[row];j<ptr[row+1];j++){
        unsigned int word=entries[j];
        float2 a=coeff[word>>bits], v=x[word&mask];
        out.x+=a.x*v.x-a.y*v.y;
        out.y+=a.x*v.y+a.y*v.x;
    }
    y[row]=out;
}
'''

class CudaPacked:
    def __init__(self,parent,ncv=16):
        import cupy as cp
        from cupyx.scipy.sparse.linalg import LinearOperator
        self.cp=cp
        self.n=parent.n
        self.bits=parent.bits
        required=parent.words.nbytes+parent.pointer.nbytes+self.n*(4+8*(ncv+8))
        free,_=cp.cuda.runtime.memGetInfo()
        if required>free*.86:
            raise MemoryError(f'Packed matrix and Lanczos workspace need about {required/2**30:.1f} GiB; {free/2**30:.1f} GiB CUDA free')
        self.ptr=cp.asarray(parent.pointer)
        self.words=cp.asarray(parent.words)
        self.diagonal=cp.asarray(parent.diagonal,dtype=cp.float32)
        self.coeff=cp.asarray(parent.coeff,dtype=cp.complex64)
        self.kernel=cp.RawKernel(KERNEL,'gather')
        self.operator=LinearOperator((self.n,self.n),matvec=self.multiply,dtype=cp.dtype('complex64'))

    def multiply(self,x):
        cp=self.cp
        block=128
        x=cp.ascontiguousarray(x,dtype=cp.complex64).ravel()
        out=cp.empty_like(x)
        self.kernel(((self.n+block-1)//block,),(block,),
                    (np.uint64(self.n),np.int32(self.bits),self.ptr,self.words,
                     self.diagonal,self.coeff,x,out))
        return out

def cuda_eigh(parent,v0,k,ncv):
    import cupy as cp
    from cupyx.scipy.sparse.linalg import eigsh
    G=CudaPacked(parent,ncv=ncv)
    e,v=eigsh(G.operator,k=k,which='SA',v0=cp.asarray(v0),
              ncv=ncv,maxiter=1500,tol=2e-6)
    e,v=cp.asnumpy(e),cp.asnumpy(v)
    del G
    cp.get_default_memory_pool().free_all_blocks()
    return e,v
