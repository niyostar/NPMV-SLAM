# Modified for npmvslam. See NOTICE for attribution and changes.
"""Compare two completed Windows runs. Pass the two result directories."""
import argparse
import json
from pathlib import Path
import statistics


def load(folder):
    read = lambda filename: (folder / filename).read_text(encoding='utf-8')
    summary = json.loads(read('summary.json'))
    rows = [json.loads(s) for s in read('mapping.jsonl').splitlines() if s]
    cfg = json.loads(read('run_config.json'))['configuration']
    if len(rows) != summary['map_calls']:
        raise RuntimeError(f'Incomplete run in {folder}')
    return summary, rows, cfg


def stats(s, rows):
    regular = [r for r in rows if r['phase']=='map']
    values = dict(online_s=s['online_s'], map_s=s['map_s'],
                  initial_s=sum(r['optimize_map_s'] for r in rows if r['phase']=='initial'),
                  regular_s=sum(r['optimize_map_s'] for r in regular),
                  refine_s=sum(r['optimize_map_s'] for r in rows if r['phase']=='refine'),
                  training_s=s['training_s'], table_build_s=s['build_s'])
    if regular:
        values['regular_median_s'] = statistics.median(r['optimize_map_s'] for r in regular)
        values['regular_step_ms'] = 1000*sum(r['optimization_s'] for r in regular)/max(1,sum(r['steps'] for r in regular))
    return values


def compare(before, after):
    a,x,c=load(before)
    b,y,d=load(after)
    for cfg in [c,d]:
        cfg['data'].pop('output',None)
        cfg['mapping'].pop('neighbor_cache_mb',None)
    if a['frames']!=b['frames'] or c!=d:
        print('Warning: configuration or sequence length differs.')
    if [(r['frame'], r['steps']) for r in x] != [(r['frame'], r['steps']) for r in y]:
        print('Warning: adaptive step counts or frame IDs differ.')
    print('frames:',a['frames'],b['frames'],' steps:',a['training_steps'],b['training_steps'])
    print('cached calls:',sum(r['cached'] for r in x),sum(r['cached'] for r in y))
    print(f"{'Metric':<24} {'before':>12} {'after':>12} {'speedup':>11} {'time saved':>12}")
    t,u=stats(a,x),stats(b,y)
    for k,v in t.items():
        if k not in u:continue
        w=u[k]
        ratio=f'{v/w:.3f}x' if v and w else '-'
        saved=f'{(1-w/v):+.2%}' if v else '-'
        print(f'{k:<24} {v:>12.4f} {w:>12.4f} {ratio:>11} {saved:>12}')
    for k in ('ate_rmse_m','psnr_db','ms_ssim','lpips','rendered_depth_l1_m'):
        if k in a and k in b: print(f'{k:<24} {a[k]:>12.6f} {b[k]:>12.6f}')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    args=p.parse_args()
    compare(args.before,args.after)

