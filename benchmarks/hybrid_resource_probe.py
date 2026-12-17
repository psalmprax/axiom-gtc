"""Run one benchmark in a fresh child process; optional readable energy domain."""
import argparse,json,platform,resource,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--energy-path');p.add_argument('--output',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
    if not cmd:raise ValueError('benchmark command required')
    energy=Path(a.energy_path) if a.energy_path else None
    def read(path):return int(path.read_text().strip())
    maximum=read(energy.parent/'max_energy_range_uj') if energy else None
    before=read(energy) if energy else None
    start=time.perf_counter_ns()
    with open(a.output,'w',encoding='utf-8') as f:subprocess.run(cmd,stdout=f,check=True)
    elapsed=time.perf_counter_ns()-start
    after=read(energy) if energy else None
    stats=resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({'command':cmd,'wall_seconds':elapsed/1e9,'cpu_seconds':stats.ru_utime+stats.ru_stime,'child_peak_rss_kib':stats.ru_maxrss,'domain_energy_joules':None if energy is None else ((after-before)%maximum)/1e6,'energy_counter':str(energy) if energy else None,'platform':platform.platform(),'includes_setup':True,'dedicated_host_verified':False}),flush=True)
if __name__=='__main__':main()
