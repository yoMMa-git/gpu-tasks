#!/usr/bin/env python3
"""Summarise only measured, verified samples. Standard library; no external packages."""
from __future__ import annotations
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KEYS = ('implementation', 'm', 'n', 'k', 'alpha', 'beta', 'tile', 'reg_m', 'reg_n',
        'seed', 'input_kind', 'time_scope', 'gpu', 'cc', 'driver_api', 'runtime_api',
        'cublas_math', 'cpu_threads_env')
CONTEXT = ('m', 'n', 'k', 'alpha', 'beta', 'seed', 'input_kind', 'gpu', 'cc',
           'driver_api', 'runtime_api', 'cublas_math', 'cpu_threads_env')
STATS = ('samples', 'median_ms', 'min_ms', 'max_ms', 'stdev_ms', 'median_gflops',
         'median_host_wait_ms', 'max_abs_error', 'speedup_vs_cpu', 'speedup_vs_best_naive',
         'speedup_vs_best_tiled', 'efficiency_vs_cublas_pct')

def summarize(source: Path) -> list[dict[str, object]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    required=set(KEYS)|{'time_ms','host_wait_ms','max_abs_error','valid'}
    with source.open(newline='', encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('CSV is missing required benchmark columns')
        for number,row in enumerate(reader, start=2):
            if row['valid']!='1':
                raise ValueError(f'Unverified result on CSV line {number}')
            for name in ('time_ms','host_wait_ms','max_abs_error'):
                value=float(row[name])
                if not math.isfinite(value) or value<0 or (name=='time_ms' and value==0):
                    raise ValueError(f'Invalid {name} on CSV line {number}')
            expected='cpu_call' if row['implementation']=='cpu' else 'gpu_operation_events'
            if row['time_scope']!=expected:
                raise ValueError(f'Unexpected timer scope on CSV line {number}')
            groups[tuple(row[k] for k in KEYS)].append(row)
    if not groups: raise ValueError('CSV has no samples')
    result=[]
    for key,rows in sorted(groups.items()):
        item: dict[str, object]=dict(zip(KEYS,key))
        times=[float(row['time_ms']) for row in rows]
        med=statistics.median(times)
        m,n,k=(int(item[s]) for s in ('m','n','k'))
        if min(m,n,k)<=0: raise ValueError('Matrix dimensions must be positive')
        item.update(samples=len(times), median_ms=med, min_ms=min(times), max_ms=max(times),
            stdev_ms=statistics.stdev(times) if len(times)>1 else 0.0,
            median_gflops=2*m*n*k/(med*1e6),
            median_host_wait_ms=statistics.median(float(row['host_wait_ms']) for row in rows),
            max_abs_error=max(float(row['max_abs_error']) for row in rows))
        result.append(item)
    baseline: dict[tuple[object,...],dict[str,float]]=defaultdict(dict)
    for item in result:
        name=str(item['implementation'])
        if name not in ('cpu','naive','tiled','cublas'): continue
        context=tuple(item[k] for k in CONTEXT)
        t=float(item['median_ms']);baseline[context][name]=min(t,baseline[context].get(name,t))
    for item in result:
        b=baseline[tuple(item[k] for k in CONTEXT)];t=float(item['median_ms'])
        item['speedup_vs_cpu']=b['cpu']/t if 'cpu' in b else ''
        item['speedup_vs_best_naive']=b['naive']/t if 'naive' in b else ''
        item['speedup_vs_best_tiled']=b['tiled']/t if 'tiled' in b else ''
        item['efficiency_vs_cublas_pct']=100*b['cublas']/t if 'cublas' in b else ''
    return result

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output',type=Path,default=Path('summary.csv'))
    args=parser.parse_args()
    try:
        rows=summarize(args.csv)
        if args.output.resolve()==args.csv.resolve(): raise ValueError('Output must differ from input')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=KEYS+STATS);writer.writeheader();writer.writerows(rows)
        print(f'{len(rows)} configurations -> {args.output}')
        return 0
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 1

if __name__=='__main__': raise SystemExit(main())
