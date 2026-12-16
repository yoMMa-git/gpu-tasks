"""Summarize verified measurements and optionally update REPORT.md."""
import argparse
import csv
from io import StringIO
from zipfile import ZipFile
from pathlib import Path

root = Path(__file__).resolve().parent
out = root / 'results'

def key(r):
    return r['implementation'], int(r['tile']), int(r['reg_m']), int(r['reg_n'])

def details():
    """Use one run only. Never combine a new summary with unrelated archived logs."""
    names = ('asymmetric.csv', 'device.txt', 'command.txt')
    if all((out / name).is_file() for name in names):
        return {name: (out / name).read_text() for name in names}
    for path in sorted((root / 'archives').glob('lab3-*-results.zip')):
        with ZipFile(path) as archive:
            if all(archive.read('results/' + name) == (out / name).read_bytes()
                   for name in ('raw.csv', 'summary.csv', 'tests.log')):
                return {name: archive.read('results/' + name).decode() for name in names}
    return {}


def analyze():
    with (out / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 56 or any(r['samples'] != '10' for r in rows):
        raise ValueError('Ожидалось 56 конфигураций по 10 замеров')
    tests = (out/'tests.log').read_text()
    if '100% tests passed' not in tests or '0 tests failed out of 5' not in tests:
        raise ValueError('Проверьте tests.log')
    data = details()
    if data:
        extra = list(csv.DictReader(StringIO(data['asymmetric.csv'])))
        if len(extra) != 18 or any(r['valid'] != '1' for r in extra):
            raise ValueError('Не все асимметричные конфигурации проверены')
    cpu = next((s.split(':',1)[1].strip() for s in (out/'system.txt').read_text().splitlines()
                if s.startswith('Model name:')), 'см. system.txt')
    lines = [f"CPU — {cpu}. GPU — {rows[0]['gpu']}. Все пять групп CTest пройдены."]
    if data:
        lines += ['18 дополнительных проверок пройдены.', '', '```text',
                  data['device.txt'].strip(), data['command.txt'].strip(), '```']
    else:
        lines += ['Протоколы дополнительных проверок отсутствуют в этой копии проекта.']
    lines += ['', '![Время](results/plots/time.png)', '![Производительность](results/plots/throughput.png)']
    for n in (256,512,1024,2048):
        group = {key(r):r for r in rows if int(r['n'])==n}
        if len(group)!=14:
            raise ValueError(f'Неполная серия N={n}')
        def time(k):
            return float(group[k]['median_ms'])
        def best(name):
            return min((k for k in group if k[0]==name),key=time)
        lines += ['',f'### N = {n}', '',
                  '| Метод | T | R | мс | σ, мс | GFLOP/s | × CPU | % cuBLAS | max Δ |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,r in sorted(group.items()):
            fields = ('median_ms','stdev_ms','median_gflops','speedup_vs_cpu',
                      'efficiency_vs_cublas_pct','max_abs_error')
            values = ' | '.join(f'{float(r[f]):.5g}' for f in fields)
            lines.append(f'| {k[0]} | {k[1] or "—"} | {str(k[2])+"×"+str(k[3]) if k[2] else "—"} | {values} |')
        a,b,c = map(best,('naive','tiled','registers'))
        fastest = min((a,b,c), key=time)
        lines += ['',f'Среди собственных вариантов минимум медианы у {fastest[0]} '
                  f'(T={fastest[1]}, {fastest[2] or 1}×{fastest[3] or 1}). '
                  f'Переход между лучшими naive и tiled даёт {time(a)/time(b):.3f}×, '
                  f'между tiled и registers — {time(b)/time(c):.3f}×. Значение ниже 1 означает замедление.',
                  '', 'При одинаковом T отношение времени naive к tiled составляет '+
                  ', '.join(f'{time(("naive",t,0,0))/time(("tiled",t,0,0)):.3f}× (T={t})' for t in (8,16,32))+'.',
                  '', 'При T=16 медианы registers для 1×1, 2×2 и 4×4 равны '+
                  ', '.join(f'{time(("registers",16,r,r)):.5g}' for r in (1,2,4))+' мс соответственно.']
        if n==1024:
            t=time(c)
            base=time(('cpu',0,0,0))
            lines+=['',f'Проверка расчёта для лучшего registers при N=1024. '
                    f'2 × 1024³ / ({t:.8g} × 10⁶) = {2*n**3/(t*1e6):.2f} GFLOP/s. '
                    f'Ускорение относительно CPU равно {base:.8g} / {t:.8g} = {base/t:.3f}×.']
    return '\n'.join(lines)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-report', action='store_true',
                        help='Заменить раздел измерений REPORT.md при запуске в Colab')
    args = parser.parse_args()
    text = analyze()
    (out / 'analysis.md').write_text(text.replace('](results/plots/', '](plots/') + '\n')
    if args.update_report:
        path = root / 'REPORT.md'
        before, rest = path.read_text().split('<!-- BEGIN DATA -->')
        _, after = rest.split('<!-- END DATA -->')
        path.write_text(before + '<!-- BEGIN DATA -->\n' + text + '\n<!-- END DATA -->' + after)
