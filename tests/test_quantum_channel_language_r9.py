import importlib.util
import unittest
import numpy as np
if importlib.util.find_spec("torch") is not None:
    import torch
    from axiom_gtc.quantum_channel_language import (ArithmeticFourier,QuantumChannelLM,
        QuantumInstrumentLM,ClassicalChannelLM,ClassicalInstrumentLM,ClassicalGRULM,ConditionalInstrumentLM,FactorizedConditionalInstrumentLM,AdversarialGroupGame)
else:torch=None

@unittest.skipIf(torch is None,'optional torch CPU')
class QuantumChannelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61901)
    def test_crt_unitary_and_gradient(self):
        a=torch.randn(4,30,dtype=torch.complex128,requires_grad=True)
        b=a.detach().clone().requires_grad_()
        f=ArithmeticFourier(30,'crt')
        base=torch.fft.fft(a,norm='ortho');q=f(b)
        self.assertLess(float((base-q).abs().max()),2e-15)
        self.assertLess(float((f(q,True)-b).abs().max()),2e-15)
        target=torch.randn_like(base)
        (base*target.conj()).real.sum().backward();(q*target.conj()).real.sum().backward()
        self.assertLess(float((a.grad-b.grad).abs().max()),2e-15)
    def test_independent_density_replay(self):
        m=QuantumChannelLM(vocab=5,d=7).double()
        tokens=torch.tensor([[0,1,4,0,2],[4,2,1,3,0]])
        p,rho=m(tokens,True);w={k:v.detach().numpy() for k,v in m.state_dict().items()}
        d=7;F=np.exp(-2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)/np.sqrt(d)
        V=F.conj().T@np.diag(np.exp(1j*w['readout_x']))@F@np.diag(np.exp(1j*w['readout_z']))
        def prepare(a,b):
            q=np.exp(a-a.max());q/=q.sum();return np.sqrt(q)*np.exp(1j*b)
        init=prepare(w['initial_amp'],w['initial_phase']);targets=[];final=[]
        for seq in tokens.tolist():
            state=np.outer(init,init.conj());outputs=[]
            for t in seq:
                U=np.diag(np.exp(1j*w['token_z'][t]))@F.conj().T@np.diag(np.exp(1j*w['token_x'][t]))@F
                rs=prepare(w['reset_amp'][t],w['reset_phase'][t]);rate=1/(1+np.exp(-w['reset_logit'][t]))
                state=(1-rate)*U@state@U.conj().T+rate*np.outer(rs,rs.conj())
                v=np.diag(V@state@V.conj().T).real
                outputs.append((1-1e-6)*(v[:5]+v[5:].sum()/5)+1e-6/5)
            targets.append(outputs);final.append(state)
        self.assertLess(np.max(abs(p.detach().numpy()-targets)),3e-15)
        self.assertLess(np.max(abs(rho.detach().numpy()-final)),3e-15)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(rho).min()),-1e-14)
        self.assertLess(float((rho.diagonal(dim1=-2,dim2=-1).sum(-1)-1).abs().max()),3e-15)
    def test_instrument_completeness_and_independent_replay(self):
        m=QuantumInstrumentLM(vocab=5,d=7).double()
        w={k:v.detach().numpy() for k,v in m.state_dict().items()}
        d=7;F=np.exp(-2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)/np.sqrt(d)
        V=F.conj().T@np.diag(np.exp(1j*w['readout_x']))@F@np.diag(np.exp(1j*w['readout_z']))
        e=m.effect_table().detach().numpy();K=[];U=[]
        for j in range(5):
            u=np.diag(np.exp(1j*w['token_z'][j]))@F.conj().T@np.diag(np.exp(1j*w['token_x'][j]))@F@np.diag(np.exp(1j*w['token_input'][j]))
            U.append(u);K.append(u@np.diag(np.sqrt(e[j]))@V)
        self.assertLess(np.max(abs(sum(k.conj().T@k for k in K)-np.eye(d))),4e-15)
        self.assertGreater(np.linalg.norm(U[0]@U[1]-U[1]@U[0]),.1)
        seq=torch.tensor([[0,1,4,0,2],[4,2,1,3,0]])
        probs,psi=m(seq,True);a=np.exp(w['initial_amp']-max(w['initial_amp']));a/=a.sum()
        init=np.sqrt(a)*np.exp(1j*w['initial_phase']);outputs=[];states=[]
        for s in seq.tolist():
            h=init.copy();v=[]
            for t in s:
                h=K[t]@h;h/=np.linalg.norm(h)
                v.append([np.linalg.norm(k@h)**2 for k in K])
            outputs.append(v);states.append(h)
        self.assertLess(np.max(abs(probs.detach().numpy()-outputs)),4e-15)
        self.assertLess(np.max(abs(psi.detach().numpy()-states)),4e-15)
    def test_causality_and_probability(self):
        for m in (QuantumChannelLM(5,7),QuantumChannelLM(5,7,dephased=True),QuantumInstrumentLM(5,7),
                  QuantumInstrumentLM(5,7,dephased=True),ClassicalChannelLM(5,7),ClassicalInstrumentLM(5,7),ClassicalGRULM(5,4,4)):
            x=torch.randint(5,(4,18));a=m(x)
            self.assertGreaterEqual(float(a.min().detach()),-1e-7)
            self.assertLess(float((a.sum(-1)-1).abs().max().detach()),4e-6)
            y=x.clone();y[:,9:]=(y[:,9:]+1)%5;b=m(y)
            self.assertLess(float((a[:,:9]-b[:,:9]).abs().max().detach()),2e-6)
    def test_game_and_gradient(self):
        g=AdversarialGroupGame()
        g.update([2.,3.,1.]);w=g.weights()
        self.assertGreater(float(w[1]),float(w[0]));self.assertGreater(float(w[0]),float(w[2]))
        self.assertAlmostEqual(float(w.sum()),1.)
        m=QuantumInstrumentLM(5,7).double();x=torch.tensor([[0,1,4]])
        loss=-m(x)[0,-1,2].log();loss.backward()
        p=m.token_x;j=(0,0);d=float(p.grad[j]);h=1e-5
        with torch.no_grad():
            a=float(p[j]);p[j]=a+h;v1=float(-m(x)[0,-1,2].log())
            p[j]=a-h;v2=float(-m(x)[0,-1,2].log());p[j]=a
        self.assertLess(abs(d-(v1-v2)/(2*h)),2e-8)
@unittest.skipIf(torch is None,'optional torch CPU')
class ControlledInstrumentTests(unittest.TestCase):
    def test_controlled_kraus_replay(self):
        torch.manual_seed(8391);m=ConditionalInstrumentLM(5,3).double()
        d=3;F=np.exp(-2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)/np.sqrt(d)
        w={k:v.detach().numpy() for k,v in m.state_dict().items()};effects=m.effect_table().detach().numpy()
        def U(a,b):return np.diag(np.exp(1j*a))@F.conj().T@np.diag(np.exp(1j*b))@F
        W=[U(a,b) for a,b in zip(w['pre_a'],w['pre_b'])]
        V=[U(a,b) for a,b in zip(w['post_a'],w['post_b'])]
        for y in range(5):
            ks=[V[z]@np.diag(np.sqrt(effects[y,z]))@W[y] for z in range(5)]
            self.assertLess(np.max(abs(sum(k.conj().T@k for k in ks)-np.eye(d))),4e-15)
        seq=torch.tensor([[0,1,2,4,0],[4,2,3,1,0]])
        p,h=m(seq,True);initial=np.exp(w['init_amp']);initial/=initial.sum();initial=np.sqrt(initial)*np.exp(1j*w['init_phase'])
        ref=[]
        for s in seq.tolist():
            state=initial.copy();pre=None;out=[]
            for i,y in enumerate(s):
                if i:
                    z=np.sqrt(effects[s[i-1],y])*pre;z/=np.linalg.norm(z);state=V[y]@z
                pre=W[y]@state;out.append(effects[y]@abs(pre)**2)
            ref.append(out)
        self.assertLess(np.max(abs(p.detach().numpy()-ref)),4e-15)
    def test_factorized_effect_and_prior(self):
        for mode in ('quantum','classical','dephased'):
            m=FactorizedConditionalInstrumentLM(5,17,mode=mode)
            m.set_bigram_prior(np.ones((5,5)))
            x=torch.randint(5,(4,16));p=m(x)
            self.assertLess(float((m.effect_table().sum(1)-1).abs().max().detach()),1e-6)
            self.assertLess(float((p.sum(-1)-1).abs().max().detach()),3e-6)
            (-p.clamp_min(1e-12).log().mean()).backward()
            self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters()))

class ArithmeticProbeTests(unittest.TestCase):
    def test_oracle_and_mixed_dual(self):
        from axiom_gtc.arithmetic_quantum_probe import build_game,solve_probe_game,play_mixed
        for n in (7,8,11,12):
            game=build_game(n);game['mixed']=solve_probe_game(game)
            self.assertLess(game['independent_max_error'],2e-13)
            self.assertLess(game['mixed']['upper']-game['mixed']['lower'],1e-8)
            self.assertGreaterEqual(game['mixed']['lower'],game['mixed']['pure_value']-1e-10)
            r=np.random.default_rng(1287)
            x=play_mixed(game,0,'hybrid-game',r.random(25),r.random(25))
            self.assertEqual(len(x['history']),25)
if __name__=="__main__":unittest.main()
