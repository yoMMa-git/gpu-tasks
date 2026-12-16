#!/usr/bin/env python3
"""Plot square-matrix measurements from summary.csv; requires matplotlib."""
from __future__ import annotations
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path);p.add_argument('--out',type=Path,default=Path('plots'))
    args=p.parse_args()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with args.summary.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        contexts={(r['gpu'],r['cc'],r['driver_api'],r['runtime_api'],r['cpu_threads_env'],
                   r['alpha'],r['beta'],r['input_kind'],r['seed']) for r in rows}
        if len(contexts)!=1: raise ValueError('Use a summary from one GPU/software/input session')
        data=defaultdict(list)
        for r in rows:
            if not (r['m']==r['n']==r['k']): continue
            label=f"{r['implementation']} T={r['tile']} R={r['reg_m']}x{r['reg_n']}"
            data[label].append((int(r['n']),float(r['median_ms']),float(r['median_gflops'])))
        if not data: raise ValueError('No square-matrix measurements found')
        args.out.mkdir(parents=True,exist_ok=True)
        for index,ylabel,name in [(1,'Median time, ms','time'),(2,'GFLOP/s','throughput')]:
            fig,ax=plt.subplots(figsize=(10,6))
            for label,points in sorted(data.items()):
                points.sort();ax.plot([x[0] for x in points],[x[index] for x in points],marker='o',label=label)
            ax.set_xlabel('Matrix size N (M = N = K)');ax.set_ylabel(ylabel)
            ax.set_xscale('log',base=2);ax.grid(True);ax.legend(fontsize=8)
            fig.tight_layout();fig.savefig(args.out/f'{name}.png',dpi=160);plt.close(fig)
        print(f'Plots saved to: {args.out}');return 0
    except ImportError:
        print('Install matplotlib (e.g. python3-matplotlib).',file=sys.stderr);return 1
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 1
if __name__=='__main__': raise SystemExit(main())
