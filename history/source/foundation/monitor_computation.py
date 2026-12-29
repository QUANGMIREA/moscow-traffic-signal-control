#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Sidecar resource monitor for NEW, user-commanded runs only (not historical V2).

Records wall clock, process-tree CPU time, RAM, sampling trace, OS/hardware.
Requires psutil for CPU/RAM (optional but highly recommended). GPU is marked
NOT MEASURED; the frozen MaskablePPO training explicitly used device='cpu'.

Example on Windows CMD (safe demo, not model training):
 .\.venv_plots\Scripts\python.exe tests\monitor_computation.py --self-test
 .\.venv_plots\Scripts\python.exe tests\monitor_computation.py --out .\diagnostic_resource_smoke -- .\.venv\Scripts\python.exe tests\v2_formal_freeze.py --audit

This does not recover past training duration or energy. It does not run by default.
"""
from __future__ import annotations
import argparse,csv,json,os,platform,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path


def need(ok,msg):
    if not ok:raise RuntimeError(msg)


def sample_tree(proc):
    """Return process-tree RSS and CPU seconds, or None if psutil missing."""
    try:import psutil
    except ImportError:return None
    try:
        parent=psutil.Process(proc.pid)
        items=[parent]+parent.children(recursive=True)
    except psutil.Error:return None
    rss=cpu=0.;pids=0;read_bytes=write_bytes=0
    for p in items:
        try:
            mi=p.memory_info();ct=p.cpu_times()
            rss+=float(mi.rss);cpu+=float(ct.user+ct.system);pids+=1
            try:
                io=p.io_counters();read_bytes+=int(io.read_bytes);write_bytes+=int(io.write_bytes)
            except (psutil.Error,AttributeError):pass
        except psutil.Error:pass
    return {'tree_rss_mib':rss/(1024**2),'tree_cpu_seconds_current':cpu,
            'io_read_mib_current':read_bytes/(1024**2),
            'io_written_mib_current':write_bytes/(1024**2), 'processes':pids}


def hardware_metadata():
    d={'platform':platform.platform(),'python':sys.version.split()[0],
       'processor':platform.processor(),'logical_cpus':os.cpu_count(),
       'resource_measurement':'process tree via psutil at sample intervals; peak is sampled peak',
       'gpu':'not measured by default; formal PPO uses CPU',
       'power_energy':'NOT MEASURED: no energy counter was installed'}
    try:
        import psutil
        d.update({'total_ram_gib':psutil.virtual_memory().total/(1024**3),
                  'physical_cpu_cores':psutil.cpu_count(logical=False),
                  'psutil_version':psutil.__version__})
    except ImportError:d['psutil_status']='not installed, CPU/RAM samples unavailable'
    return d


def selftest():
    d=hardware_metadata()
    need('platform' in d and d['logical_cpus'] is not None,'Hardware snapshot failed')
    need(d['power_energy'].startswith('NOT MEASURED'),'Never fake energy usage')
    print('PASS: metadata capture and missing-energy semantics')
    print('PASS: self-test launches NO process and writes NO file')


def execute(out,argv,interval):
    out=Path(out).resolve()
    need(argv,'Missing command after --')
    need(not out.exists(),'Output exists; refusing overwrite: '+str(out))
    out.mkdir(parents=True,exist_ok=False)
    start=datetime.now(timezone.utc).isoformat()
    ts=time.perf_counter()
    proc=subprocess.Popen(argv,cwd=Path.cwd(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding='utf-8',errors='replace',bufsize=1)
    # A reader thread prevents a verbose child from blocking on stdout buffer.
    import threading
    def drain():
        with (out/'command.console.log').open('x',encoding='utf-8') as log:
            for line in proc.stdout:
                log.write(line)
    th=threading.Thread(target=drain,daemon=True)
    th.start()
    records=[];peak=0.;final_cpu=None
    try:
        while proc.poll() is None:
            smp=sample_tree(proc)
            dt=time.perf_counter()-ts
            if smp is not None:
                peak=max(peak,smp['tree_rss_mib']);final_cpu=smp['tree_cpu_seconds_current']
            records.append({'elapsed_s':round(dt,3),
                'tree_rss_mib':round(smp['tree_rss_mib'],3) if smp else '',
                'tree_cpu_seconds_current':round(smp['tree_cpu_seconds_current'],3) if smp else '',
                'processes':smp['processes'] if smp else '',
                'io_read_mib_current':round(smp['io_read_mib_current'],3) if smp else '',
                'io_written_mib_current':round(smp['io_written_mib_current'],3) if smp else ''})
            time.sleep(interval)
        rc=proc.wait()
    except KeyboardInterrupt:
        proc.terminate();rc=proc.wait()
        raise
    finally:
        th.join(timeout=5)
    elapsed=time.perf_counter()-ts
    with (out/'resource_samples.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['elapsed_s','tree_rss_mib','tree_cpu_seconds_current','processes',
                  'io_read_mib_current','io_written_mib_current'])
        writer.writeheader();writer.writerows(records)
    info={'start_utc':start,'end_utc':datetime.now(timezone.utc).isoformat(),
          'elapsed_wall_s':elapsed,'wall_seconds':elapsed,'exit_code':rc,
          'command':argv,'sample_interval_s':interval,
          'cpu_seconds_last_sample':final_cpu,
          'peak_tree_rss_mib':peak if final_cpu is not None else None,
          'peak_note':'Sampling may miss short peaks; CPU process-tree time can undercount exited children',
          'hardware':hardware_metadata()}
    with (out/'resources.json').open('x',encoding='utf-8') as f:
        json.dump(info,f,ensure_ascii=False,indent=2)
    print('COMMAND EXIT CODE:',rc)
    print('WALL CLOCK:',round(elapsed,2),'s')
    print('SAMPLED PEAK RAM:',round(peak,1),'MiB' if final_cpu is not None else 'NOT MEASURED')
    print('SAVED:',out)
    return rc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--interval',type=float,default=1.0)
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.self_test:selftest();return
    need(a.out is not None,'Pass --out DIRECTORY')
    need(.2<=a.interval<=30,'Sample interval 0.2 to 30 seconds')
    command=a.command[1:] if a.command and a.command[0]=='--' else a.command
    sys.exit(execute(a.out,command,a.interval))

if __name__=='__main__':main()
