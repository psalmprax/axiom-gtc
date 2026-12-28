"""Finite field conjugations and exact integer-lift diagnostics for binary tensors."""
from .axiom_ir_ff import _validate, _terms_match, _apply, _polynomial_product
from .omega_actual_tower import invcols


def conjugates(field, tensor, terms):
    """Apply the same field automorphism to both operands and undo on output."""
    d = _validate(field, tensor)
    _terms_match(d, tensor, terms)
    a, b, out = (field[k] for k in ("left_to_poly","right_to_poly","poly_to_out"))
    ai, bi, oi = map(invcols, (a, b, out))
    power = [1 << i for i in range(d)]
    def compose(maps, x):
        for matrix in reversed(maps):
            x = _apply(matrix, x)
        return x
    def pull(mask, columns):
        return sum(((mask & c).bit_count() & 1) << j for j,c in enumerate(columns))
    for k in range(d):
        left = [compose((ai,power),x) for x in a]
        right = [compose((bi,power),x) for x in b]
        undo = invcols(power)
        forms = tuple((pull(u,left),pull(v,right),compose((out,undo,oi),w))
                      for u,v,w in terms)
        _terms_match(d,tensor,forms)
        yield k, forms
        power = [_polynomial_product(x,x,field["polynomial"]) for x in power]


def minor_screen(tensor):
    """Find an odd full-row minor in each flattening of the 0/1 lift.

    An odd determinant remains nonzero for every integral lift with the same
    parity. This obstructs lower matrix rank only for those congruent lifts.
    """
    n = len(tensor)
    if not 1<=n<=24 or any(len(row)!=n or any(type(x) is not int or
            not 0<=x<1<<n for x in row) for row in tensor):
        raise ValueError("binary tensor")
    answer=[]
    for axis in range(3):
        def entry(i,j,k):
            xyz = [j,k]
            xyz.insert(axis,i)
            a,b,c = xyz
            return (tensor[a][b] >> c)&1
        rows = [[entry(i,j,k) for j in range(n) for k in range(n)] for i in range(n)]
        pivots = {}
        selected = []
        for j in range(n*n):
            x = sum(row[j]<<i for i,row in enumerate(rows))
            while x and x.bit_length() in pivots:
                x ^= pivots[x.bit_length()]
            if x:
                pivots[x.bit_length()] = x
                selected.append(j)
        det = None
        if len(selected)==n:
            det = _determinant([[row[j] for j in selected] for row in rows])
            if not det%2:
                raise ArithmeticError("minor did not lift")
        answer.append(dict(axis=axis, rank_mod_2=len(selected), columns=selected,
                           determinant=det, max_row_l1=max(map(sum,rows))))
    return answer


def _determinant(rows):
    """Fraction-free elimination on a fresh square matrix."""
    sign = previous = 1
    n = len(rows)
    for k in range(n-1):
        if not rows[k][k]:
            pivot = next((i for i in range(k+1,n) if rows[i][k]),None)
            if pivot is None:
                return 0
            rows[k],rows[pivot] = rows[pivot],rows[k]
            sign = -sign
        for i in range(k+1,n):
            for j in range(k+1,n):
                num = rows[k][k]*rows[i][j]-rows[i][k]*rows[k][j]
                rows[i][j],rem = divmod(num,previous)
                if rem:
                    raise ArithmeticError("non-exact Bareiss division")
        previous = rows[k][k]
    return sign*rows[-1][-1]
