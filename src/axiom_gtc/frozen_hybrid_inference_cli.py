"""Run supported frozen character hybrid transformer with automatic exact readout route."""
import argparse,json,sys
from .frozen_hybrid_inference import FrozenCausalModel,select_frozen_model

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint');p.add_argument('tokens');p.add_argument('--route',choices=['auto','native','compiled','compiled-native','statevector','classical'],default='auto');args=p.parse_args()
    try:
        with open(args.tokens) as f:d=json.load(f)
        if args.route=='auto':m,cal=select_frozen_model(args.checkpoint,context=len(d['tokens'][0]))
        else:m=FrozenCausalModel(args.checkpoint,args.route);cal=None
        logits=m(d['tokens']);print(json.dumps({'route':m.route,'calibration':cal,'argmax':logits.argmax(-1).tolist(),'logits':logits.tolist()},allow_nan=False));return 0
    except (ValueError,TypeError,KeyError,OverflowError,OSError) as e:print(json.dumps({'status':'refused','reason':str(e)}));return 2
if __name__=='__main__':sys.exit(main())
