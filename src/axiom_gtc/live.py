"""Independent exact matrix-chain live-entry planner, not byte/RSS accounting."""
from dataclasses import dataclass
from .bounds import MAX_ENTRIES, bounded_items, budget
from .core import _integer, _shape, matmul, MAX_CHAIN

MAX_LIVE_ENTRIES = (MAX_CHAIN + 1) * MAX_ENTRIES
MAX_JOINT_CANDIDATES = 2_000_000
MAX_JOINT_STATES = 100_000


class PlannerSearchLimit(ValueError):
    """The planner could not complete its bounded search; not infeasibility."""


@dataclass(frozen=True)
class LiveChainPlan:
    dimensions: tuple
    multiplications: int
    peak_live_entries: int
    schedule: object

    @property
    def tree(self):
        def strip(node):
            return node if type(node) is int else (strip(node[0]), strip(node[1]))
        return strip(self.schedule)


def _options(dimensions, objective, max_live_entries):
    d = tuple(bounded_items(dimensions, MAX_CHAIN+1))
    if not 2 <= len(d) <= MAX_CHAIN+1 or any(not 0 < _integer(x) <= MAX_ENTRIES for x in d):
        raise ValueError('invalid dimensions')
    if type(objective) is not str or objective not in ('work','peak','joint'):
        raise ValueError('objective must be work, peak or joint')
    cap = budget(max_live_entries, MAX_LIVE_ENTRIES)
    resident = sum(a*b for a,b in zip(d,d[1:]))
    if resident > MAX_ENTRIES or resident > cap:
        raise ValueError('resident input entry budget exceeded')
    return d, ('work','peak','joint').index(objective), cap, resident


def _joint_plan(d, cap, resident):
    """Pareto DP, bounded search; exact in the resident-input schedule model."""
    n = len(d)-1
    table = {(i,i): [(0,0,i)] for i in range(n)}
    remaining = cap-resident
    trials, retained = 0, n
    def temporary(i,j):
        return 0 if i == j else d[i]*d[j+1]
    for length in range(2,n+1):
        for i in range(n-length+1):
            j = i+length-1
            os = temporary(i,j)
            if os > min(MAX_ENTRIES,remaining):
                continue
            by_peak = {}
            for k in range(i,j):
                ls,rs = temporary(i,k),temporary(k+1,j)
                combine = ls+rs+os
                if combine > remaining:
                    continue
                for lw,lp,lt in table.get((i,k),()):
                    for rw,rp,rt in table.get((k+1,j),()):
                        trials += 1
                        if trials > MAX_JOINT_CANDIDATES:
                            raise PlannerSearchLimit('joint planner search budget exceeded')
                        left = max(lp,ls+rp,combine)
                        right = max(rp,rs+lp,combine)
                        peak = min(left,right)
                        if peak > remaining:
                            continue
                        work = lw+rw+d[i]*d[k+1]*d[j+1]
                        if peak not in by_peak or work < by_peak[peak][0]:
                            by_peak[peak] = (work,peak,(lt,rt,int(right<left)))
                            if len(by_peak) > MAX_JOINT_STATES:
                                raise PlannerSearchLimit('joint planner state budget exceeded')
            frontier = []
            for peak in sorted(by_peak):
                candidate = by_peak[peak]
                if not frontier or candidate[0] < frontier[-1][0]:
                    frontier.append(candidate)
                    retained += 1
                    if retained > MAX_JOINT_STATES:
                        raise PlannerSearchLimit('joint planner state budget exceeded')
            if frontier:
                table[i,j] = frontier
    if (0,n-1) not in table:
        raise ValueError('no jointly feasible chain')
    work,peak,tree = min(table[0,n-1],key=lambda x:(x[0],x[1]))
    return LiveChainPlan(d,work,resident+peak,tree)


def live_chain_plan(dimensions, *, objective='joint', max_live_entries=MAX_LIVE_ENTRIES):
    """Minimise work or peak entries over binary chain trees.

    Work mode retains legacy split ties; peak mode does not optimise work as
    a secondary objective. A cap rejects the selected plan. In peak mode the
    model's cap is feasible iff the minimum-peak plan fits. Work budget is
    separate. Joint mode minimises work under the supplied live-entry cap,
    then minimises peak among work-optimal schedules. A bounded Pareto search
    rejects rather than approximates if its state/candidate budget is exhausted. Original inputs remain resident; outputs of non-leaf nodes are
    allocated before both child temporaries are released. No scratch, ABI
    transfer, allocator, or coefficient-byte accounting is implied.
    """
    d, mode, cap, resident = _options(dimensions, objective, max_live_entries)
    if mode == 2:
        return _joint_plan(d,cap,resident)
    n = len(d)-1
    table = {(i,i): (0,0,i) for i in range(n)}
    def temporary(i,j):
        return 0 if i == j else d[i]*d[j+1]
    for length in range(2,n+1):
        for i in range(n-length+1):
            j = i+length-1
            if temporary(i,j)>MAX_ENTRIES:
                continue
            candidates = []
            for k in range(i,j):
                if (i,k) not in table or (k+1,j) not in table:
                    continue
                lw,lp,lt = table[i,k]; rw,rp,rt = table[k+1,j]
                ls,rs = temporary(i,k),temporary(k+1,j)
                combine = ls+rs+temporary(i,j)
                left = max(lp,ls+rp,combine)
                right = max(rp,rs+lp,combine)
                candidates.append((lw+rw+d[i]*d[k+1]*d[j+1], min(left,right), (lt,rt,int(right<left))))
            if candidates:
                table[i,j] = min(candidates,key=lambda x:x[mode])
    if (0,n-1) not in table:
        raise ValueError('no entry-feasible chain')
    work,peak,schedule=table[0,n-1]
    if resident+peak>cap:
        raise ValueError('live entry cap exceeded by selected plan')
    return LiveChainPlan(d,work,resident+peak,schedule)


def _matrix_dimensions(matrices):
    if not isinstance(matrices,(list,tuple)) or not 1<=len(matrices)<=MAX_CHAIN:
        raise ValueError('invalid matrix count')
    shapes = [_shape(a) for a in matrices]
    if any(a[1]!=b[0] for a,b in zip(shapes,shapes[1:])):
        raise ValueError('incompatible chain')
    return (shapes[0][0],)+tuple(n for _,n in shapes)


def execute_live_chain(matrices, *, objective='joint', max_live_entries=MAX_LIVE_ENTRIES,
                       max_multiplications=1_000_000):
    work = budget(max_multiplications)
    plan=live_chain_plan(_matrix_dimensions(matrices),objective=objective,max_live_entries=max_live_entries)
    if plan.multiplications>work:
        raise ValueError('multiplication budget exceeded')
    def run(node):
        if type(node) is int:
            return matrices[node]
        l,r,rf=node
        if rf:
            b=run(r); a=run(l)
        else:
            a=run(l); b=run(r)
        return matmul(a,b,max_multiplications=work)
    return [list(row) for row in run(plan.schedule)],plan
