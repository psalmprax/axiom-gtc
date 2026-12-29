import numpy as np
from axiom_gtc.r40_proof_gradient import *
from axiom_gtc.r38_dependency_geometry import expr,var,const,factor_marginals,verify_values

def test_exact_proof_gradient_shared_latent():
    rng=np.random.default_rng(40011);z=rng.normal(size=(6,8,8,3));q,k=probability_kernel(z)
    x,y,v=map(var,range(3));u=expr('p',x,y);e=expr('s',expr('x',u,v),u)
    xs=rng.integers(0,8,(5,3));t=verify_values(e,xs)
    loss,g,p=dag_nll_gradient(e,xs,t,k);assert np.max(abs(p-factor_marginals(e,xs,k)))<1e-12
    d=rng.normal(size=z.shape);d/=np.linalg.norm(d)
    f=lambda zz:-np.log(factor_marginals(e,xs,probability_kernel(zz)[1])[np.arange(len(xs)),t]).sum()
    slope=(f(z+1e-5*d)-f(z-1e-5*d))/2e-5
    assert abs(slope-np.sum(kernel_vjp(q,k,g)*d))<2e-8

def test_diagonal_reused_operand_gradient():
    rng=np.random.default_rng(40012);z=rng.normal(size=(6,8,8,3));q,k=probability_kernel(z)
    u=expr('p',var(0),var(1));e=expr('x',u,u);xs=rng.integers(0,8,(4,2));t=verify_values(e,xs)
    loss,g,p=dag_nll_gradient(e,xs,t,k);d=rng.normal(size=z.shape);d/=np.linalg.norm(d)
    f=lambda zz:-np.log(factor_marginals(e,xs,probability_kernel(zz)[1])[np.arange(len(xs)),t]).sum()
    assert abs((f(z+1e-5*d)-f(z-1e-5*d))/2e-5-np.sum(kernel_vjp(q,k,g)*d))<2e-8
