"""Bounded sparse affine charts for independent measurement components.

A component may combine many sparse frame-coordinate factors in a local
Cartesian product, but never forms the global Cartesian state. Strict
preflight term and coefficient caps precede all expansion. Inadmissible
components use the previous exact component/projection implementation.
"""
from math import prod
from .exact_batch_readout import BatchFrameSimulator
from .exact_component_readout import ComponentFrameSimulator
from .exact_frame_simulator import CONE, CZERO, _ONE, _mul


class FactoredBatchFrameSimulator(ComponentFrameSimulator):
    def __init__(self,n,*,max_chart_terms=65536,**limits):
        super().__init__(n,**limits)
        if type(max_chart_terms) is not int or not 1<=max_chart_terms<=1000000:
            raise ValueError('chart term budget')
        self.max_chart_terms=max_chart_terms
        self._batch_charts=None;self._batch_step=-1;self._batch_metrics=None

    def _prepare_charts(self):
        if self._batch_step==self.steps:return self._batch_charts
        parts=self._local_components()
        sizes=[prod(len(self._factors[m][0]) for m in masks) for _,masks in parts]
        # An integer coefficient product has at most four addends per entry;
        # use a conservative upper bound before local expansion.
        def coeff_bound(masks):
            return sum(max(abs(c).bit_length() for a in self._factors[m][0].values() for c in a)+2 for m in masks)
        admitted=(sum(sizes)<=self.max_chart_terms and max(sizes,default=0)<=self.max_support
                  and all(coeff_bound(ms)<=self.max_coefficient_bits and
                    sum(self._factors[m][1] for m in ms)<=self.max_coefficient_bits for _,ms in parts))
        metrics={'component_count':len(parts),'max_component_width':max((len(r) for r,_ in parts),default=0),
                 'predicted_local_product_terms':sum(sizes),'largest_local_product':max(sizes,default=0),
                 'global_cartesian_terms':prod(sizes),'admission':admitted,
                 'stored_chart_terms':0}
        if not admitted:
            self._batch_charts=None;self._batch_metrics=metrics;self._batch_step=self.steps
            return None
        charts=[]
        for rows,masks in parts:
            if sum(m.bit_count() for m in masks)!=len(rows):raise AssertionError('component dimension')
            state={0:_ONE};e=0
            for m in masks:
                coefficients,d=self._factors[m]
                state={a^b:_mul(x,y) for a,x in state.items() for b,y in coefficients.items()}
                e+=d
            # The local frame-coordinate words retain their global bit positions;
            # only measurement row combination masks are localized by enumeration.
            # The private chart kernel is independent of frame word numbering.
            kernel=BatchFrameSimulator(len(rows),max_support=self.max_support,
                    max_coefficient_bits=self.max_coefficient_bits)
            kernel._state=state;kernel._exp=e
            kernel._z=[self._z[q] for q in rows]
            kernel._readout_chart()
            metrics['stored_chart_terms']+=kernel.readout_metrics()['stored_terms']
            # Keep only the immutable query chart, not duplicate frame state.
            kernel._state={};kernel._x=[];kernel._z=[]
            charts.append((rows,kernel))
        self._batch_charts=tuple(charts);self._batch_metrics=metrics;self._batch_step=self.steps
        return self._batch_charts

    def batch_readout_metrics(self):
        self._prepare_charts()
        return dict(self._batch_metrics)

    def basis_probabilities(self,indices):
        if not isinstance(indices,(tuple,list)) or len(indices)>4096:
            raise ValueError('basis query budget')
        if any(type(y) is not int or not 0<=y<1<<self.n for y in indices):
            raise ValueError('basis index')
        if not indices:return []
        charts=self._prepare_charts()
        if charts is None:
            return [super(FactoredBatchFrameSimulator,self).basis_probability(y) for y in indices]
        values=[CONE]*len(indices)
        for rows,kernel in charts:
            local=[sum(((y>>q)&1)<<i for i,q in enumerate(rows)) for y in indices]
            for i,v in enumerate(kernel.basis_probabilities(local)):
                if values[i]!=CZERO:values[i]=values[i]*v
        return values

    def basis_probability(self,index):
        return self.basis_probabilities([index])[0]
