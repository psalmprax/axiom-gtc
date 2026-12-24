"""Generate CUDA projections. Each warp reads adjacent INT8 output columns.

The host wrapper exercises the same scalar index logic without a device.
It cannot measure hardware performance or establish CUDA compiler support.
"""
import numpy as np


def projection(tile, *, host=False):
    if type(tile) is not int or tile not in (1, 2, 4, 6, 8) or type(host) is not bool:
        raise ValueError("unsupported token group")
    common = f"""
#define TILE {tile}
#ifdef HOST_TEST
#define DEVICE inline
#else
#define DEVICE __device__ __forceinline__
#endif
DEVICE void project(const signed char *w,const float *sc,const float *x,float *out,
                    int rows,int n,int cols,int t,int col) {{
    if (col>=cols || t>=rows) return;
    float acc[TILE]={{0}};
    for(int j=0;j<n;++j) {{
        const float q=(float)w[j*cols+col];
        #pragma unroll
        for(int i=0;i<TILE;++i)
            if(t+i<rows) acc[i]=fmaf(x[(t+i)*n+j],q,acc[i]);
    }}
    #pragma unroll
    for(int i=0;i<TILE;++i)
        if(t+i<rows) out[(t+i)*cols+col]=acc[i]*sc[col];
}}
"""
    if host:
        return "#include <math.h>\n#define HOST_TEST\n"+common+"""
extern "C" void apply(const signed char *w,const float *s,const float *x,float *y,
                      int rows,int n,int cols) {
    for(int i=0;i<rows;i+=TILE)
        for(int c=0;c<((cols+127)/128)*128;c++)
            project(w,s,x,y,rows,n,cols,i,c);
}
"""
    return common+"""
extern "C" __global__ void apply(const signed char *w,const float *s,
                                 const float *x,float *y,int rows,int n,int cols) {
    project(w,s,x,y,rows,n,cols,blockIdx.y*TILE,blockIdx.x*blockDim.x+threadIdx.x);
}
"""


def fixture(seed, rows=47, n=256, cols=768):
    # Dyadic inputs keep all FP32 products and partial sums exact.
    rng = np.random.default_rng(seed)
    q = rng.integers(-127, 128, (n, cols), dtype=np.int8)
    scales = np.exp2(rng.integers(-9, -1, cols)).astype("f")
    x = rng.integers(-16, 17, (rows, n)).astype("f")/np.float32(8.)
    expected = ((x.astype("d") @ q)*scales).astype("f")
    return q, scales, x, expected
