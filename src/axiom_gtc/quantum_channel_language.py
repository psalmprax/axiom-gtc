"""Experimental quantum-native recurrent Born predictor.

The hidden state is a density operator, represented exactly by a finite
mixture of pure reset histories (no 2**n state or approximation). Token
updates are noncommuting Fourier/phase unitaries and a CPTP reset channel.
The output is a valid POVM, not a classical softmax over a hidden FFN.

This is classical simulation of a small quantum register, not physical
quantum hardware or an efficient simulation of arbitrary 64-qubit states.
"""
from itertools import product
import math
import torch
from torch import nn
from torch.nn import functional as F


class ArithmeticFourier(nn.Module):
    """Unitary DFT, with exact CRT coordinate route for dimension 30."""
    def __init__(self,d,route="native"):
        super().__init__()
        if type(d) is not int or d<2 or d>128 or route not in ("native","crt"):
            raise ValueError("transform domain")
        if route=="crt" and d!=30:raise ValueError("CRT route has declared dimension 30")
        self.d=d;self.route=route
        if d==30:
            mods=(2,3,5);invs=[pow(d//m,-1,m) for m in mods]
            indices=[sum(x*(d//m)*s for x,m,s in zip(rs,mods,invs))%d for rs in product(*(range(m) for m in mods))]
            output_indices=[((k*invs[0])%2)*15+((k*invs[1])%3)*5+(k*invs[2])%5 for k in range(d)]
            self.register_buffer("in_perm",torch.tensor(indices,dtype=torch.long),persistent=False)
            self.register_buffer("out_perm",torch.tensor(output_indices,dtype=torch.long),persistent=False)
            self.register_buffer("in_inverse",torch.argsort(self.in_perm),persistent=False)
            self.register_buffer("out_inverse",torch.argsort(self.out_perm),persistent=False)

    def forward(self,x,inverse=False):
        if x.shape[-1]!=self.d or not x.is_complex():raise ValueError("complex final-axis register required")
        if self.route=="native":
            return (torch.fft.ifft if inverse else torch.fft.fft)(x.contiguous(),dim=-1,norm="ortho")
        if inverse:
            g=x.index_select(-1,self.out_inverse).reshape(*x.shape[:-1],2,3,5)
            g=torch.fft.ifftn(g,dim=(-3,-2,-1),norm="ortho").reshape(*x.shape)
            return g.index_select(-1,self.in_inverse)
        g=x.index_select(-1,self.in_perm).reshape(*x.shape[:-1],2,3,5)
        g=torch.fft.fftn(g,dim=(-3,-2,-1),norm="ortho").reshape(*x.shape)
        return g.index_select(-1,self.out_perm)


def _phase(a):return torch.polar(torch.ones_like(a),a)
def _prepare(amplitude,phase):return torch.polar(torch.sqrt(torch.softmax(amplitude,dim=-1)),phase)


class QuantumChannelLM(nn.Module):
    """Token-conditioned U=D(a) F† D(b) F and exact reset-history mixture.

    rho_t = (1-r_t) U_t rho_(t-1) U_t† + r_t |reset_t><reset_t|.
    Each reset is a legitimate trace-preserving preparation channel.
    A trainable unitary readout V and a POVM give categorical probabilities.
    Extra register dimensions are uniformly distributed among output labels,
    avoiding padding-dependent class priors in prime/composite comparisons.
    """
    def __init__(self,vocab=27,d=31,*,fourier="native",forget=True,dephased=False):
        super().__init__()
        if type(vocab) is not int or not 2<=vocab<=d<=128:
            raise ValueError("vocabulary/register dimensions")
        self.vocab=vocab;self.d=d;self.forget=bool(forget);self.dephased=bool(dephased)
        self.transform=ArithmeticFourier(d,fourier)
        def angles(*shape):return nn.Parameter(torch.empty(*shape).uniform_(-math.pi,math.pi))
        self.token_z=angles(vocab,d)
        self.token_x=angles(vocab,d)
        self.reset_phase=angles(vocab,d)
        self.reset_amp=nn.Parameter(torch.zeros(vocab,d))
        self.reset_logit=nn.Parameter(torch.full((vocab,),-1.6))
        self.initial_phase=angles(d)
        self.initial_amp=nn.Parameter(torch.zeros(d))
        self.readout_z=angles(d)
        self.readout_x=nn.Parameter(torch.randn(d)*.15)

    def _domain(self,tokens):
        if tokens.ndim!=2 or tokens.dtype!=torch.long or not 1<=tokens.shape[0]<=256 or not 1<=tokens.shape[1]<=128:
            raise ValueError("bounded integer token batch")
        if torch.any(tokens<0) or torch.any(tokens>=self.vocab):raise ValueError("token range")
    def unitary(self,psi,a,b):
        return _phase(a)*self.transform(_phase(b)*self.transform(psi),inverse=True)

    def readout(self,psi):
        # V = F† D(readout_x) F D(readout_z)
        return self.transform(_phase(self.readout_x)*self.transform(_phase(self.readout_z)*psi),inverse=True)

    def _povm(self,p):
        if self.d!=self.vocab:p=p[...,:self.vocab]+p[...,self.vocab:].sum(-1,keepdim=True)/self.vocab
        # A fixed 1e-6 uniform POVM mixture prevents log(0), preserves mass.
        return (1-1e-6)*p+1e-6/self.vocab

    def _circulant_prob(self,phase):
        # |F† D(phase) F|^2, evaluated as a cyclic convolution kernel.
        # Orthonormal inverse FFT divided by sqrt(d) gives normalized
        # impulse response. It is the exact dephasing-after-unitary channel.
        return self.transform(_phase(phase),inverse=True).abs().square()/self.d

    def _convolve(self,p,k):
        # F with orthonormal normalization: convolution scales by sqrt(d).
        return (self.transform(self.transform(p.to(self.initial_phase.dtype).to(torch.complex64 if p.dtype==torch.float32 else torch.complex128))*
               self.transform(k.to(torch.complex64 if k.dtype==torch.float32 else torch.complex128)),inverse=True).real*math.sqrt(self.d))

    def forward(self,tokens,return_memory=False):
        self._domain(tokens);batch,length=tokens.shape
        outputs=[]
        if self.dephased:
            # Remove all cross-step coherence; same reset probabilities and
            # same magnitude-squared unitary, not a different trained grammar.
            state=torch.softmax(self.initial_amp,dim=-1).expand(batch,-1)
            kernels=self._circulant_prob(self.token_x)
            readout_kernel=self._circulant_prob(self.readout_x)
            reset=torch.softmax(self.reset_amp,dim=-1)
            r=torch.sigmoid(self.reset_logit) if self.forget else torch.zeros_like(self.reset_logit)
            for t in range(length):
                u=tokens[:,t];q=r[u,None]
                state=(1-q)*self._convolve(state,kernels[u])+q*reset[u]
                outputs.append(self._povm(self._convolve(state,readout_kernel.expand_as(state))))
            out=torch.stack(outputs,dim=1)
            return (out,torch.diag_embed(state)) if return_memory else out
        states=_prepare(self.initial_amp,self.initial_phase)[None,None,:].expand(batch,1,-1)
        weights=torch.ones((batch,1),device=tokens.device,dtype=self.initial_amp.dtype)
        z=_phase(self.token_z)[tokens];x=_phase(self.token_x)[tokens]
        read_z=_phase(self.readout_z);read_x=_phase(self.readout_x)
        reset=_prepare(self.reset_amp,self.reset_phase)[tokens] if self.forget else None
        r=torch.sigmoid(self.reset_logit)[tokens] if self.forget else None
        for t in range(length):
            states=z[:,t,None,:]*self.transform(x[:,t,None,:]*self.transform(states),inverse=True)
            if self.forget:
                q=r[:,t,None];weights=torch.cat(((1-q)*weights,q),1)
                states=torch.cat((states,reset[:,t,None,:]),1)
            measured=self.transform(read_x*self.transform(read_z*states),inverse=True).abs().square()
            outputs.append(self._povm(torch.sum(weights[:,:,None]*measured,dim=1)))
        out=torch.stack(outputs,dim=1)
        if return_memory:
            # Only materialize the density for audit, not model execution.
            rho=torch.einsum("bk,bki,bkj->bij",weights.to(states.dtype),states,states.conj())
            return out,rho
        return out


class ClassicalGRULM(nn.Module):
    """Strong ordinary recurrent control, standard conditional probabilities."""
    def __init__(self,vocab=27,embedding=16,hidden=21):
        super().__init__();self.vocab=vocab
        self.embedding=nn.Embedding(vocab,embedding);self.gru=nn.GRU(embedding,hidden,batch_first=True)
        self.head=nn.Linear(hidden,vocab)
    def forward(self,tokens):
        h,_=self.gru(self.embedding(tokens))
        return torch.softmax(self.head(h),-1)


class ClassicalChannelLM(nn.Module):
    """Stochastic probability memory with similar reset/transition budget.

    All updates are classical stochastic maps; no amplitudes or phase.
    Input-dependent convolution, coordinate retention/permutation, and
    token-dependent reset preserve normalization.
    """
    def __init__(self,vocab=27,d=31):
        super().__init__();self.vocab=vocab;self.d=d
        self.kernel=nn.Parameter(torch.randn(vocab,d)*.2)
        self.retain=nn.Parameter(torch.randn(vocab,d)*.2)
        self.reset_a=nn.Parameter(torch.randn(vocab,d)*.2)
        self.reset_b=nn.Parameter(torch.randn(vocab,d)*.2)
        self.reset_logit=nn.Parameter(torch.full((vocab,),-1.6))
        self.initial=nn.Parameter(torch.zeros(d));self.readout_kernel=nn.Parameter(torch.zeros(d))
        self.readout_retain=nn.Parameter(torch.zeros(d));self.initial_bias=nn.Parameter(torch.zeros(d))
    def _convolve(self,a,b):
        return torch.fft.irfft(torch.fft.rfft(a)*torch.fft.rfft(b),n=self.d)
    def forward(self,tokens):
        p=torch.softmax(self.initial+self.initial_bias,0)[None,:].expand(len(tokens),-1)
        reset=torch.softmax(self.reset_a+self.reset_b,-1);k=torch.softmax(self.kernel,-1)
        retain=torch.sigmoid(self.retain);readout_k=torch.softmax(self.readout_kernel,0)
        readout_retain=torch.sigmoid(self.readout_retain);outs=[]
        for t in range(tokens.shape[1]):
            u=tokens[:,t];r=torch.sigmoid(self.reset_logit[u,None]);z=retain[u]
            p=p*z+torch.roll(p*(1-z),1,-1)
            p=(1-r)*self._convolve(p,k[u])+r*reset[u]
            y=self._convolve(p*readout_retain+torch.roll(p*(1-readout_retain),1,-1),readout_k[None,:])
            if self.d>self.vocab:y=y[:,:self.vocab]+y[:,self.vocab:].sum(-1,keepdim=True)/self.vocab
            outs.append((1-1e-6)*y+1e-6/self.vocab)
        return torch.stack(outs,1)


class AdversarialGroupGame:
    """Exponentiated-gradient opponent over predeclared history-length groups.

    The learner minimizes weighted proper log loss; the opponent shifts
    mass to groups with larger loss. This is a bounded empirical minimax
    training policy, not an equilibrium theorem or quantum operation.
    """
    def __init__(self,groups=3,eta=.2,uniform_floor=.15):
        if type(groups) is not int or groups<2 or not 0<eta<=1 or not 0<uniform_floor<1:
            raise ValueError("group game domain")
        self.log_weights=torch.zeros(groups,dtype=torch.float64)
        self.eta=eta;self.floor=uniform_floor
    def weights(self):
        return (1-self.floor)*torch.softmax(self.log_weights,0)+self.floor/len(self.log_weights)
    def update(self,losses):
        v=torch.as_tensor(losses,dtype=torch.float64).detach()
        if v.shape!=self.log_weights.shape or not torch.isfinite(v).all():raise ValueError("group loss domain")
        self.log_weights+=self.eta*(v-v.mean())
        self.log_weights-=self.log_weights.max()


class QuantumInstrumentLM(nn.Module):
    """Generative quantum instrument: measurement IS the memory update.

    K_y = U_y diag(sqrt(E_y)) V, sum_y K_y† K_y=I. Given observed y,
    psi <- K_y psi / ||K_y psi||. Its next-token probabilities come from
    the SAME Kraus family, not a separately trained classical predictor.
    This exact conditional pure-state recurrence needs O(d) state.
    """
    def __init__(self,vocab=27,d=31,*,fourier="native",dephased=False):
        super().__init__()
        if not 2<=vocab<=d<=128:raise ValueError("register dimensions")
        self.vocab=vocab;self.d=d;self.dephased=bool(dephased);self.transform=ArithmeticFourier(d,fourier)
        def angles(*shape):return nn.Parameter(torch.empty(*shape).uniform_(-math.pi,math.pi))
        self.effects=nn.Parameter(torch.randn(vocab,d)*.2)
        self.token_z=angles(vocab,d);self.token_x=angles(vocab,d);self.token_input=angles(vocab,d)
        self.initial_amp=nn.Parameter(torch.zeros(d));self.initial_phase=angles(d)
        self.readout_z=angles(d);self.readout_x=nn.Parameter(torch.randn(d)*.15)

    def effect_table(self):
        return (1-1e-6)*torch.softmax(self.effects,dim=0)+1e-6/self.vocab

    def _convolve(self,state,kernel):
        return torch.fft.irfft(torch.fft.rfft(state.contiguous())*torch.fft.rfft(kernel.contiguous()),n=self.d)

    def forward(self,tokens,return_memory=False):
        if tokens.ndim!=2 or tokens.dtype!=torch.long or not 1<=tokens.shape[0]<=256 or not 1<=tokens.shape[1]<=128 or torch.any(tokens<0) or torch.any(tokens>=self.vocab):
            raise ValueError("bounded integer input required")
        effects=self.effect_table();batch,length=tokens.shape;outs=[]
        if self.dephased:
            # Drop coherence before every measurement/after post-unitary.
            # Magnitude-squared circulant unitaries act as stochastic maps.
            p=torch.softmax(self.initial_amp,0)[None,:].expand(batch,-1)
            kernels=self.transform(_phase(self.token_x),inverse=True).abs().square()/self.d
            read=self.transform(_phase(self.readout_x),inverse=True).abs().square()/self.d
            def prepare(p):return self._convolve(p,read[None,:])
            for i in range(length):
                u=tokens[:,i];pre=prepare(p);p=pre*effects[u]
                p=p/p.sum(-1,keepdim=True);p=self._convolve(p,kernels[u])
                outs.append(prepare(p)@effects.T)
            out=torch.stack(outs,1)
            return (out,torch.diag_embed(p)) if return_memory else out
        psi=_prepare(self.initial_amp,self.initial_phase)[None,:].expand(batch,-1)
        az=_phase(self.token_z)[tokens];bx=_phase(self.token_x)[tokens];cz=_phase(self.token_input)[tokens]
        vz=_phase(self.readout_z);vx=_phase(self.readout_x)
        def prepare(s):return self.transform(vx*self.transform(vz*s),inverse=True)
        pre=prepare(psi) # cache next measurement basis for subsequent update
        for i in range(length):
            u=tokens[:,i];s=pre*torch.sqrt(effects[u])
            prob=s.abs().square().sum(-1,keepdim=True)
            s=s/torch.sqrt(prob.clamp_min(1e-15))
            psi=az[:,i]*self.transform(bx[:,i]*self.transform(cz[:,i]*s),inverse=True)
            pre=prepare(psi)
            outs.append(pre.abs().square()@effects.T)
        out=torch.stack(outs,1)
        return (out,psi) if return_memory else out


class ClassicalInstrumentLM(nn.Module):
    """Matched classical Bayesian instrument with stochastic post-update."""
    def __init__(self,vocab=27,d=31):
        super().__init__();self.vocab=vocab;self.d=d
        self.effects=nn.Parameter(torch.randn(vocab,d)*.2)
        self.kernel=nn.Parameter(torch.randn(vocab,d)*.2)
        self.retain=nn.Parameter(torch.randn(vocab,d)*.2)
        self.kernel2=nn.Parameter(torch.randn(vocab,d)*.2)
        self.initial=nn.Parameter(torch.zeros(d));self.initial_bias=nn.Parameter(torch.zeros(d))
        self.pre_kernel=nn.Parameter(torch.zeros(d));self.pre_retain=nn.Parameter(torch.zeros(d))
    def conv(self,a,b):return torch.fft.irfft(torch.fft.rfft(a.contiguous())*torch.fft.rfft(b.contiguous()),n=self.d)
    def forward(self,tokens):
        e=(1-1e-6)*torch.softmax(self.effects,0)+1e-6/self.vocab
        k=torch.softmax(self.kernel,-1);k2=torch.softmax(self.kernel2,-1);q=torch.sigmoid(self.retain)
        preq=torch.sigmoid(self.pre_retain);prek=torch.softmax(self.pre_kernel,0)
        p=torch.softmax(self.initial+self.initial_bias,0)[None,:].expand(len(tokens),-1)
        def prepare(p):return self.conv(p*preq+torch.roll(p*(1-preq),1,-1),prek[None,:])
        outs=[];pre=prepare(p)
        for t in range(tokens.shape[1]):
            u=tokens[:,t];s=pre*e[u];s=s/s.sum(-1,keepdim=True)
            s=self.conv(s,k[u]);s=s*q[u]+torch.roll(s*(1-q[u]),1,-1)
            p=self.conv(s,k2[u]);pre=prepare(p);outs.append(pre@e.T)
        return torch.stack(outs,1)


class ConditionalInstrumentLM(nn.Module):
    """Quantum-native predictive memory conditioned on the measured label.

    The classical label register is the observed token; its conditional
    hidden memory is an m-dimensional coherent state. For current y,
    measurement outcomes z use K_(z|y)=U_z sqrt(E_(y,z)) W_y.
    Sum_z K†K=I for every y. This is a legitimate controlled instrument,
    not a Transformer or a claim that the label is itself a qubit vector.
    """
    def __init__(self,vocab=27,memory=4,*,mode='quantum'):
        super().__init__()
        if not 2<=vocab<=128 or not 2<=memory<=32 or mode not in ('quantum','classical','dephased'):
            raise ValueError("controlled instrument domain")
        self.vocab=vocab;self.memory=memory;self.mode=mode
        self.effects=nn.Parameter(torch.randn(vocab,vocab,memory)*.05)
        if mode=='classical':
            self.pre_a=nn.Parameter(torch.randn(vocab,memory)*.2);self.pre_b=nn.Parameter(torch.randn(vocab,memory)*.2)
            self.post_a=nn.Parameter(torch.randn(vocab,memory)*.2);self.post_b=nn.Parameter(torch.randn(vocab,memory)*.2)
        else:
            def angle():return nn.Parameter(torch.empty(vocab,memory).uniform_(-math.pi,math.pi))
            self.pre_a=angle();self.pre_b=angle();self.post_a=angle();self.post_b=angle()
        self.init_amp=nn.Parameter(torch.zeros(memory));self.init_phase=nn.Parameter(torch.randn(memory)*.2)
        self.transform=ArithmeticFourier(memory)

    def set_bigram_prior(self,prior):
        p=torch.as_tensor(prior,dtype=self.effects.dtype,device=self.effects.device)
        if p.shape!=(self.vocab,self.vocab) or not torch.isfinite(p).all() or p.min()<=0:
            raise ValueError("positive prior expected")
        p=p/p.sum(1,keepdim=True)
        with torch.no_grad():self.effects.copy_(p.log()[:,:,None]+.05*self.effects)

    def effect_table(self):return (1-1e-6)*torch.softmax(self.effects,dim=1)+1e-6/self.vocab

    def _conv(self,a,b):return torch.fft.irfft(torch.fft.rfft(a.contiguous())*torch.fft.rfft(b.contiguous()),n=self.memory)

    def forward(self,tokens,return_memory=False):
        if tokens.ndim!=2 or tokens.dtype!=torch.long or not 1<=tokens.shape[0]<=256 or not 1<=tokens.shape[1]<=128 or torch.any(tokens<0) or torch.any(tokens>=self.vocab):
            raise ValueError("bounded integer input required")
        effects=self.effect_table();batch,length=tokens.shape;outs=[]
        if self.mode=='quantum':
            a,b,c,d=(_phase(x[tokens]) for x in (self.pre_a,self.pre_b,self.post_a,self.post_b))
            state=_prepare(self.init_amp,self.init_phase)[None,:].expand(batch,-1)
            pre=None
            for t in range(length):
                y=tokens[:,t]
                if t:
                    e=effects[tokens[:,t-1],y,:]
                    s=pre*torch.sqrt(e);s=s/torch.sqrt(s.abs().square().sum(-1,keepdim=True).clamp_min(1e-15))
                    state=c[:,t]*self.transform(d[:,t]*self.transform(s),inverse=True)
                pre=a[:,t]*self.transform(b[:,t]*self.transform(state),inverse=True)
                outs.append(torch.bmm(effects[y],pre.abs().square().unsqueeze(-1)).squeeze(-1))
        else:
            state=torch.softmax(self.init_amp,0)[None,:].expand(batch,-1)
            if self.mode=='classical':
                pa,qa=torch.sigmoid(self.pre_a),torch.sigmoid(self.post_a)
                pb,qb=torch.softmax(self.pre_b,-1),torch.softmax(self.post_b,-1)
                def premap(s,y):
                    g=pa[y];return self._conv(s*g+torch.roll(s*(1-g),1,-1),pb[y])
                def postmap(s,y):
                    g=qa[y];return self._conv(s*g+torch.roll(s*(1-g),1,-1),qb[y])
            else:
                pb=self.transform(_phase(self.pre_b),inverse=True).abs().square()/self.memory
                qb=self.transform(_phase(self.post_b),inverse=True).abs().square()/self.memory
                def premap(s,y):return self._conv(s,pb[y])
                def postmap(s,y):return self._conv(s,qb[y])
            pre=None
            for t in range(length):
                y=tokens[:,t]
                if t:
                    s=pre*effects[tokens[:,t-1],y,:];s=s/s.sum(-1,keepdim=True).clamp_min(1e-15)
                    state=postmap(s,y)
                pre=premap(state,y)
                outs.append(torch.bmm(effects[y],pre.unsqueeze(-1)).squeeze(-1))
        out=torch.stack(outs,1)
        return (out,state) if return_memory else out


class BigramResidualGRU(ClassicalGRULM):
    """Strong classical control given the exact same training-only prior."""
    def __init__(self,vocab=27,embedding=16,hidden=21):
        super().__init__(vocab,embedding,hidden)
        self.register_buffer('log_prior',torch.full((vocab,vocab),-math.log(vocab)))
    def set_bigram_prior(self,prior):
        p=torch.as_tensor(prior,dtype=self.log_prior.dtype,device=self.log_prior.device)
        if p.shape!=(self.vocab,self.vocab) or p.min()<=0 or not torch.isfinite(p).all():raise ValueError("prior domain")
        with torch.no_grad():self.log_prior.copy_((p/p.sum(1,keepdim=True)).log())
    def forward(self,tokens):
        h,_=self.gru(self.embedding(tokens));return torch.softmax(self.head(h)+self.log_prior[tokens],-1)


class FactorizedConditionalInstrumentLM(ConditionalInstrumentLM):
    """Low-rank measurement-effect tensor, larger coherent memory at same size."""
    def __init__(self,vocab=27,memory=16,*,rank=2,mode='quantum'):
        super().__init__(vocab,memory,mode=mode)
        if not 1<=rank<=8:raise ValueError("effect tensor rank cap")
        del self.effects
        self.register_buffer("prior",torch.full((vocab,vocab),-math.log(vocab)))
        self.base_delta=nn.Parameter(torch.zeros(vocab,vocab))
        self.factor_left=nn.Parameter(torch.randn(vocab,memory,rank)*.1)
        self.factor_right=nn.Parameter(torch.randn(vocab,rank)*.1)

    def set_bigram_prior(self,prior):
        p=torch.as_tensor(prior,dtype=self.prior.dtype,device=self.prior.device)
        if p.shape!=(self.vocab,self.vocab) or not torch.isfinite(p).all() or p.min()<=0:raise ValueError("prior domain")
        with torch.no_grad():self.prior.copy_((p/p.sum(1,keepdim=True)).log())

    def effect_table(self):
        logits=self.prior[:,:,None]+self.base_delta[:,:,None]+torch.einsum("ymr,zr->yzm",self.factor_left,self.factor_right)
        return (1-1e-6)*torch.softmax(logits,dim=1)+1e-6/self.vocab
