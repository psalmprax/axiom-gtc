"""Portable mixed INT8/16 rows for adaptive training on CPU."""
import torch


def quantize_rows(w):
    if (w.dtype != torch.float32 or w.ndim != 2 or not w.numel()
            or w.device.type != 'cpu' or not torch.isfinite(w).all()):
        raise ValueError('CPU FP32 matrix required')
    peak = w.abs().amax(1,keepdim=True).clamp_min(1e-20)
    step = peak/127
    q8 = (w/step).round().clamp_(-127,127)
    low = ((q8*step-w).square().sum(1) <= .008**2*w.square().sum(1))
    step[~low] = peak[~low]/32767
    q16 = (w[~low]/step[~low]).round().clamp_(-32767,32767)
    return low, step, q8[low].to(torch.int8), q16.to(torch.int16)


def unpack_rows(low, step, q8, q16):
    if (low.dtype != torch.bool or low.ndim != 1 or step.dtype != torch.float32
            or step.shape != (len(low),1) or q8.dtype != torch.int8 or q16.dtype != torch.int16
            or q8.ndim != 2 or q16.ndim != 2 or len(q8)+len(q16) != len(low)
            or q8.shape[1] != q16.shape[1] or int(low.sum()) != len(q8)
            or not torch.isfinite(step).all() or not (step > 0).all()):
        raise ValueError('invalid adaptive payload')
    out = torch.empty((len(low),q8.shape[1]),dtype=torch.float32)
    out[low] = q8.float()
    out[~low] = q16.float()
    return out.mul_(step)


@torch.no_grad()
def save_adaptive(model, path):
    from safetensors.torch import save_file
    suffix = 'parametrizations.weight.original'
    payload = {}
    for key, w in model.state_dict().items():
        if key.endswith(suffix):
            parts = quantize_rows(w)
            prefix = key[:-len(suffix)]+'weight.'
            payload.update({prefix+k:v for k,v in zip(('low','scale','q8','q16'),parts)})
        else:
            payload[key] = w.contiguous()
    save_file(payload,str(path),metadata={'format':'axiom-adaptive-v1'})


def restore_adaptive(model, path):
    """Validate all expected keys against a fresh unparametrized model."""
    from safetensors import safe_open
    with safe_open(str(path),framework='pt',device='cpu') as f:
        if f.metadata() != {'format':'axiom-adaptive-v1'}:
            raise ValueError('adaptive checkpoint version')
        left = set(f.keys())
        state = {}
        def take(key):
            if key not in left:
                raise ValueError('missing adaptive tensor')
            left.remove(key)
            return f.get_tensor(key)
        for key, dst in model.state_dict().items():
            if key in left:
                w = take(key)
            else:
                parts = [take(key+'.'+part) for part in ('low','scale','q8','q16')]
                if (dst.ndim!=2 or parts[0].shape!=(len(dst),) or
                        any(t.ndim!=2 or t.shape[1]!=dst.shape[1] or t.shape[0]>len(dst)
                            for t in parts[2:])):
                    raise ValueError('adaptive weight dimensions')
                w = unpack_rows(*parts)
            if w.shape != dst.shape or w.dtype != dst.dtype or not torch.isfinite(w).all():
                raise ValueError('checkpoint tensor contract')
            state[key] = w
        if left:
            raise ValueError('extra checkpoint tensors')
    model.load_state_dict(state,strict=True)
    return model
