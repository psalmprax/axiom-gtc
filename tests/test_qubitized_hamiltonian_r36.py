import dataclasses
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from axiom_gtc.qubitized_hamiltonian_r36 import QubitizedHamiltonian, verify_certificate


def original_matrix(n,terms):
    """Independent Kronecker expansion under little-endian qubit ordering."""
    I=np.eye(2);X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]);P={(0,0):I,(1,0):X,(1,1):Y,(0,1):Z}
    out=np.zeros((1<<n,1<<n),complex)
    for w,x,z in terms:
        mat=np.array([[1]],complex)
        for k in reversed(range(n)):
            mat=np.kron(mat,P[(x>>k&1,z>>k&1)])
        out+=w*mat
    return out


def original_words(engine):
    words=[engine.cert.initial]
    for b in engine.cert.basis:
        words += [w^b for w in words]
    return words


def spectral_qpe(h,v,alpha,m):
    eig,vec=np.linalg.eigh(h)
    p=abs(vec.conj().T@v)**2
    phases=np.arccos(np.clip(eig/alpha,-1,1))/(2*np.pi)
    k=np.arange(m)
    out=np.zeros(m)
    for w,phase in zip(p,phases,strict=True):
        for sign in (-1,1):
            d=sign*phase-k/m
            # Direct independent geometric sum (stable also at exact bins).
            f=np.exp(2j*np.pi*d[:,None]*np.arange(m)).mean(axis=1)
            out+=w*.5*abs(f)**2
    return out


def test_original_signed_y_action_and_certificate_tamper():
    terms=[(.7,3,1),(-.4,6,6),(.6,0,7),(.1,0,0),(.2,3,1)]
    e=QubitizedHamiltonian(3,terms,7)
    words=original_words(e)
    h=original_matrix(3,terms)[np.ix_(words,words)]
    np.testing.assert_allclose(e.sparse().toarray(),h,atol=1e-14)
    assert verify_certificate(e.cert,3,terms,7)
    c=dataclasses.replace(e.cert,reduced=tuple((w,x,z,-s if k==0 else s) for k,(w,x,z,s) in enumerate(e.cert.reduced)))
    assert not verify_certificate(c,3,terms,7)
    assert not verify_certificate(e.cert,3,terms,6)


def test_qubitization_projected_chebyshev_and_full_controlled_state():
    e=QubitizedHamiltonian(2,[(.7,1,1),(-.5,2,0),(.2,0,3)])
    d=e.dim;v=np.array([.2,.3j,-.4,.5j]);v=v/np.linalg.norm(v)
    h=e.sparse().toarray()/e.alpha
    psi=e.lift(v); direct=psi.copy(); prev=v;cur=h@v
    np.testing.assert_allclose(e.project(e.walk(psi)),cur,atol=1e-13)
    for k in range(1,9):
        direct=e.walk(direct)
        np.testing.assert_allclose(e.project(direct),cur,atol=1e-13)
        prev,cur=cur,2*h@cur-prev
    # Explicit dense walk matrix formed from independently known primitives.
    selection=np.zeros((e.labels*d,e.labels*d),complex)
    for j in range(e.labels):
        p=np.eye(d,dtype=complex)
        if j<len(e.cert.original):
            w,x,z=e.cert.original[j];p=np.sign(w)*original_matrix(2,[(1,x,z)])[np.ix_(original_words(e),original_words(e))]
        selection[j*d:(j+1)*d,j*d:(j+1)*d]=p
    reflection=np.kron(2*np.outer(e.signal,e.signal)-np.eye(e.labels),np.eye(d))
    walk=reflection@selection
    np.testing.assert_allclose(walk.conj().T@walk,np.eye(e.labels*d),atol=1e-13)
    m=8
    powers=np.stack([np.linalg.matrix_power(walk,k)@psi.ravel() for k in range(m)])
    invqft=np.exp(-2j*np.pi*np.outer(np.arange(m),np.arange(m))/m)/m
    result=e.qpe(v,3)
    np.testing.assert_allclose(result.reshape(m,-1),invqft@powers,atol=1e-13)
    probs=np.sum(abs(result)**2,axis=(1,2))
    np.testing.assert_allclose(probs,spectral_qpe(h*e.alpha,v,e.alpha,m),atol=1e-13)


def test_qpe_endpoint_and_alias_mapping():
    e=QubitizedHamiltonian(1,[(2,0,1)],0)
    probs=np.sum(abs(e.qpe(np.array([1.]),3))**2,axis=(1,2))
    np.testing.assert_allclose(probs,np.eye(8)[0],atol=1e-14)
    e=QubitizedHamiltonian(1,[(2,0,1)],1)
    probs=np.sum(abs(e.qpe(np.array([1.]),3))**2,axis=(1,2))
    np.testing.assert_allclose(probs,np.eye(8)[4],atol=1e-14)
    assert np.isclose(e.energy_grid(3)[4],-2)
    assert np.isclose(np.exp(-1j*0.2),np.exp(-1j*(0.2+2*np.pi)))


def test_hamiltonian_chebyshev_tail_and_rejection():
    e=QubitizedHamiltonian(5,[(1,3,0),(-.3,6,6),(.4,0,3)],5)
    rng=np.random.default_rng(42);v=rng.normal(size=e.dim)+1j*rng.normal(size=e.dim);v/=np.linalg.norm(v)
    for t in (0,-.2,1.3,4):
        for tol in (1e-8,1e-12):
            result,r=e.chebyshev(v,t,tol)
            ref=expm(-1j*t*e.sparse().toarray())@v
            assert np.linalg.norm(result-ref)<=r['analytical_tail_bound']+5e-11
            np.testing.assert_allclose(expm_multiply(-1j*t*e.sparse(),v),ref,atol=1e-12)
    with pytest.raises(ValueError,match='degree budget'):
        e.chebyshev(v,1000,1e-12,10)
    with pytest.raises(ValueError,match='allocation cap'):
        QubitizedHamiltonian(5,[(1,3,0),(-.3,6,6),(.4,0,3)],5,element_cap=1024).qpe(v,16)
    with pytest.raises(ValueError,match='zero Hamiltonian'):
        QubitizedHamiltonian(2,[(1,1,0),(-1,1,0)])
    with pytest.raises(ValueError,match='invalid Pauli mask'):
        QubitizedHamiltonian(2,[(1,4,0)])
    with pytest.raises(ValueError,match='sector rank'):
        QubitizedHamiltonian(14,[(1,1<<i,0) for i in range(14)],rank_cap=12)


def test_exact_sector_lcu_coalescence_is_not_ambient_equivalence():
    e=QubitizedHamiltonian(2,[(100,0,1),(-100,0,2),(.2,3,0)])
    new,mapping=e.contracted_lcu()
    assert e.alpha==200.2 and new.alpha==.2
    np.testing.assert_array_equal(e.sparse().toarray()[np.ix_(mapping,mapping)],new.sparse().toarray())
    assert e.label_qubits==2 and new.label_qubits==0
    odd=QubitizedHamiltonian(2,[(100,0,1),(-100,0,2),(.2,3,0)],1)
    assert np.linalg.norm(odd.sparse().toarray()-e.sparse().toarray())>100
