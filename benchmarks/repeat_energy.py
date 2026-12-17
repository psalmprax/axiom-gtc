"""Repeated command energy-domain measurements with sampled wrap handling."""
import argparse,json,math,statistics,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--energy-path',required=True);p.add_argument('--power-upper-watts',type=float,required=True);p.add_argument('--rounds',type=int,default=5);p.add_argument('--poll-seconds',type=float,default=.05);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
    if not cmd or not 1<=a.rounds<=31 or not math.isfinite(a.power_upper_watts) or a.power_upper_watts<=0 or not math.isfinite(a.poll_seconds) or not .001<=a.poll_seconds<=1:raise ValueError('measurement policy')
    path=Path(a.energy_path);maximum=int((path.parent/'max_energy_range_uj').read_text())
    if maximum<=0:raise ValueError('invalid energy range')
    def read():
        value=int(path.read_text())
        if not 0<=value<maximum:raise ValueError('invalid energy counter')
        return value
    samples=[]
    for _ in range(a.rounds):
        start=time.monotonic();last=start;before=read();total=0
        child=subprocess.Popen(cmd)
        try:
            while True:
                rc=child.poll()
                if rc is None:time.sleep(a.poll_seconds)
                now=time.monotonic();value=read()
                if (now-last)*a.power_upper_watts*1e6>=maximum:raise RuntimeError('counter interval may span multiple wraps')
                delta=(value-before)%maximum
                if delta>(now-last)*a.power_upper_watts*1e6+10000:raise RuntimeError('counter reset or supplied power bound violated')
                total+=delta;before=value;last=now
                if rc is not None:
                    if rc:raise subprocess.CalledProcessError(rc,cmd)
                    break
        finally:
            if child.poll() is None:child.kill();child.wait()
        samples.append(dict(joules=total/1e6,seconds=last-start))
    print(json.dumps(dict(command=cmd,energy_domain=str(path),power_upper_watts=a.power_upper_watts,samples=samples,median_joules=statistics.median(s['joules'] for s in samples),dedicated_host_verified=False,includes_setup=True)),flush=True)
if __name__=='__main__':main()
