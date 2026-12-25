"""Balanced branch packet compilation with persistent compressed slots.

An active branch may have a different intermediate chart, but its final
chart must exactly equal the inactive entry chart. Carries between all
packets are explicit and use the same physical capacity throughout.
No implicit extra constraint or full-width reconstruction is permitted.
"""
from .omega_chart_compiler import compile_chart,cost,Unsupported,gate
from .omega_block_pivot import advance_block

def compile_packets(n,initial,source,*,slots=None,partial=False,random_base=None,cap=128,max_degree=3,advance_fn=None):
    source=[gate(g,n) for g in source];slots=list(slots if slots is not None else [q for q in range(n) if q not in initial])
    chart={'slots':slots,'relations':[[q,sorted(p)] for q,p in sorted(initial.items())]};start=chart
    pos=0;packets=[];out=[];stop=None
    def run(a,b,c,partial0=False):
        rel={q:p for q,p in c['relations']}
        return compile_chart(n,rel,source[a:b],slots=c['slots'],partial=partial0,cap=cap,max_degree=max_degree,pivot_limit=4,max_pivots=2,random_base=None if random_base is None else random_base+a,advance_fn=advance_fn or advance_block)
    while pos<len(source):
        if source[pos][0]=='POP_CONDITION':stop='unmatched pop';break
        if source[pos][0]=='PUSH_CONDITION':
            d=1;j=pos+1
            while j<len(source) and d:
                d+=(source[j][0]=='PUSH_CONDITION')-(source[j][0]=='POP_CONDITION');j+=1
            if d:stop='unbalanced branch';break
            try:r=run(pos+1,j-1,chart)
            except Unsupported as e:stop=str(e);break
            if not r['complete'] or r['final']!=chart:
                stop='active branch does not restore entry chart';break
            packet=[source[pos]]+r['operations']+[source[j-1]]
            packets.append({'start':pos,'end':j,'kind':'guard','proof':r})
            chart=r['final'];out.extend(packet);pos=j
        else:
            j=pos+1
            while j<len(source) and source[j][0] not in ('PUSH_CONDITION','POP_CONDITION'):j+=1
            try:r=run(pos,j,chart,partial)
            except Unsupported as e:stop=str(e);break
            if r['source_steps']:
                packets.append({'start':pos,'end':pos+r['source_steps'],'kind':'plain','proof':r})
                chart=r['final'];out.extend(r['operations']);pos+=r['source_steps']
            if not r['complete']:stop=r['stop'];break
    if pos!=len(source) and not partial:raise Unsupported(stop or 'incomplete')
    return {'width':len(slots),'initial':start,'final':chart,'source_steps':pos,'complete':pos==len(source),'stop':stop,'packets':packets,'operations':out,'costed':cost(out),'source_costed':cost(source[:pos]),'random_base':random_base}
