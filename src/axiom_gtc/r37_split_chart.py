"""Independent affine latent chart and offsets for an existing residual.

Reuses the analytic transformer's existing extra-parameter VJP interface.
A flat parameter vector contains 8x8 matrix, 8 biases, and 16 offsets.
Initial identity map and copied offsets reproduce the admitted residual.
No task labels or symbolic operators enter the feature map.
"""
import numpy as np

def initial_chart(theta):
    theta=np.asarray(theta,float)
    if theta.shape!=(16,) or not np.isfinite(theta).all():raise ValueError("offset")
    return np.concatenate((np.eye(8).ravel(),np.zeros(8),theta.copy()))

class SplitChartFeatures:
    def __init__(self,base,residual):
        self.base=base;self.residual=residual
    @staticmethod
    def unpack(raw):
        raw=np.asarray(raw,float)
        if raw.shape!=(88,) or not np.isfinite(raw).all():raise ValueError("chart parameter domain")
        return raw[:64].reshape(8,8),raw[64:72],raw[72:]
    def features_with_parameters(self,x,theta,raw):
        A,b,t=self.unpack(raw)
        return np.concatenate((self.base.features(x,theta),self.residual.features(x@A.T+b,t)),axis=1)
    def gradient_with_parameters(self,x,theta,raw,upstream):
        A,b,t=self.unpack(raw);x=np.asarray(x,float);upstream=np.asarray(upstream,float)
        dx,dt=self.base.joint_gradient(x,theta,upstream[:,:23])
        dr,dt_r=self.residual.joint_gradient(x@A.T+b,t,upstream[:,23:])
        return dx+dr@A,dt,np.concatenate(((dr.T@x).ravel(),dr.sum(0),dt_r))
