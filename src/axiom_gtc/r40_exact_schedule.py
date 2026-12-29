"""Bounded exact unit-gate scheduling over a commutation precedence graph."""
from collections import Counter
import math
from .r40_commute_phase import _dag,_wires,verify_order,optimize_commutation
from .intrinsic_phase_rank import stream_phase_signature
from .r38_phase_portfolio import _cost
from .r39_phase_chart import _continuous_cost

def lower_bound(gates):
    gates=tuple(gates);_,_,critical,wires=_dag(gates)
    loads=Counter(i for q in wires for i in q)
    chain=max(critical,default=0);wire=max(loads.values(),default=0)
    return dict(precedence_chain=chain,wire_load=wire,lower=max(chain,wire))

def exact_schedule(n,gates,*,limit=1.,continuous=False):
    from ortools.sat.python import cp_model
    gates=tuple(gates)
    if not 0<len(gates)<=160 or not isinstance(limit,(int,float)) or not 0<limit<=10:raise ValueError('bounded exact schedule')
    sig=stream_phase_signature(n,gates);costfn=_continuous_cost if continuous else _cost
    # Fixed multiset experiment: no simplification allowed in the upper bound.
    from .r40_commute_phase import _schedule
    dag=_dag(gates);options=[gates]
    for rev in (False,True):
        gg=gates[::-1] if rev else gates;d=_dag(gg)
        for mode in ('critical','age','pressure','rotation'):
            c,_=_schedule(gg,mode,d);options.append(c[::-1] if rev else c)
    best=min(options,key=lambda c:costfn(n,c)[2]);ub=costfn(n,best)[2]
    lower=lower_bound(gates);lb=lower['lower'];model=cp_model.CpModel()
    if lb>ub:raise ArithmeticError('bound exceeds upper')
    if lb==ub:return dict(circuit=best,cost=costfn(n,best),analytical=lower,solver_status='NOT_NEEDED',solver_bound=lb,independent_optimum=True)
    s=[model.NewIntVar(0,ub-1,f's{i}') for i in range(len(gates))]
    end=model.NewIntVar(lb,ub,'end')
    for q in set(i for g in gates for i in _wires(g)):
        ids=[s[i] for i,g in enumerate(gates) if q in _wires(g)]
        if len(ids)>1:model.AddAllDifferent(ids)
    outgoing=dag[0]
    for i,edges in enumerate(outgoing):
        for j in edges:model.Add(s[j]>=s[i]+1)
    model.AddMaxEquality(end,[x+1 for x in s]);model.Minimize(end)
    solver=cp_model.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=4007;solver.parameters.max_time_in_seconds=limit
    status=solver.Solve(model);name=solver.StatusName(status)
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        times=[solver.Value(x) for x in s];order=tuple(sorted(range(len(s)),key=lambda i:(times[i],i)))
        if not verify_order(gates,order):raise ArithmeticError('solver noncommuting order')
        occupied=set()
        for i,t in enumerate(times):
            for q in _wires(gates[i]):
                if (q,t) in occupied:raise ArithmeticError('solver wire collision')
                occupied.add((q,t))
        candidate=tuple(gates[i] for i in order)
        if stream_phase_signature(n,candidate)!=sig:raise ArithmeticError('solver exact signature')
        if costfn(n,candidate)[2]<=ub:best=candidate
    bound=math.ceil(solver.BestObjectiveBound()-1e-8) if status in (cp_model.OPTIMAL,cp_model.FEASIBLE,cp_model.UNKNOWN) else None
    if stream_phase_signature(n,best)!=sig:raise ArithmeticError('heuristic exact signature')
    cost=costfn(n,best)
    return dict(circuit=best,cost=cost,analytical=lower,solver_status=name,solver_bound=bound,independent_optimum=cost[2]==lb)
