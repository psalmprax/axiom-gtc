"""Exact removal of tensor-product stabilizer factors, with explicit witnesses."""
from .sparse_geometry_qec import span_basis,independent_rows
def _drop(v,indices,n):
    return sum((v>>i&1)<<j for j,i in enumerate(i for i in range(n) if i not in indices))

def strip(n,sx,sz):
    x=list(sx);z=list(sz);steps=[]
    if type(n) is not int or n<1 or any(type(v) is not int or not 0<v<1<<n for v in (*x,*z)):raise ValueError("CSS width")
    if len(span_basis(x))!=len(x) or len(span_basis(z))!=len(z) or any((a&b).bit_count()%2 for a in x for b in z):raise ValueError("CSS basis")
    while True:
        def words(rows):
            out=[0]
            for r in rows:out += [v^r for v in out]
            return out
        xx=set(words(x));zz=set(words(z));one=next(((axis,v) for axis,ws in enumerate((xx,zz)) for v in sorted(ws) if v.bit_count()==1),None)
        if one:
            axis,v=one;rows=(x,z)[axis]
            i=v.bit_length()-1
            if not any(r&v for r in rows):raise AssertionError("span")
            # Replace chosen row by actual unit stabilizer; all other rows clear bit.
            new=list(independent_rows([r^v if r&v else r for r in rows]))
            if axis==0:x=new
            else:z=new
            idx={i};steps.append(dict(kind="single",axis=axis,mask=v,n=n))
        else:
            v=next((v for v in sorted(xx&zz) if v.bit_count()==2),None)
            if v is None:break
            idx={i for i in range(n) if v>>i&1}
            # Both axes have equal bits on the Bell pair by commutation;
            # pivot deletion preserves the factor complement's rank.
            def clear(rows):
                return list(independent_rows([r^v if r&v else r for r in rows]))
            x,z=clear(x),clear(z);steps.append(dict(kind="bell",mask=v,n=n))
        x=[_drop(r,idx,n) for r in x];z=[_drop(r,idx,n) for r in z]
        n-=len(idx)
        if any(not r for r in (*x,*z)) or len(span_basis(x))!=len(x) or len(span_basis(z))!=len(z):raise AssertionError("factor rank")
    return dict(n=n,sx=sorted(x),sz=sorted(z),factors=steps)
