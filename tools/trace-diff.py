import json, math, sys
from bisect import bisect_left

def load(p):
    rows=[]
    with open(p) as f:
        for line in f:
            try: rows.append(json.loads(line))
            except: pass
    return rows

def action_stats(a,b,label):
    n=min(len(a),len(b)); diff=[0]*5; anyd=0; first=None; runs=0; inrun=False; maxrun=0; cur=0
    for i in range(n):
        aa=a[i]['action']; bb=b[i]['action']
        d=[aa[k]!=bb[k] for k in range(5)]
        if any(d):
            anyd+=1; cur+=1; inrun=True
            if first is None: first=i
        else:
            if inrun: runs+=1; maxrun=max(maxrun,cur); cur=0; inrun=False
        for k in range(5): diff[k]+=int(d[k])
    if inrun: runs+=1; maxrun=max(maxrun,cur)
    print(f'--- {label} ---')
    print('decisions compared',n,'action-diff decisions',anyd,f'({anyd/n:.2%})','runs',runs,'maxrun',maxrun,'first diff idx',first,'t',a[first]['t'] if first is not None else None)
    print('per-head diffs',dict(zip(['dir','thr','drift','nitro','instant'],diff)))
    print('mean abs speed diff',sum(abs(a[i]['speed']-b[i]['speed']) for i in range(n))/n)

def route_grid(rows, step=10):
    # first occurrence of each s grid cell
    grid={}
    for r in rows:
        k=int(r['s']//step)
        if k not in grid: grid[k]=r
    return grid

def route_stats(a,b,label,step=10,maxs=None):
    ga=route_grid(a,step); gb=route_grid(b,step)
    common=sorted(set(ga)&set(gb))
    if maxs: common=[k for k in common if k*step<=maxs]
    lat=[abs(ga[k]['lateral']-gb[k]['lateral']) for k in common]
    spd=[abs(ga[k]['speed']-gb[k]['speed']) for k in common]
    pos=[math.hypot(ga[k]['x']-gb[k]['x'],ga[k]['z']-gb[k]['z']) for k in common]
    print(f'--- {label} route grid {step}m, {len(common)} cells ---')
    for name,vals in [('lateral',lat),('speed',spd),('worldpos',pos)]:
        vals=sorted(vals)
        print(f'{name}: mean {sum(vals)/len(vals):.3f} p50 {vals[len(vals)//2]:.3f} p90 {vals[int(len(vals)*.9)]:.3f} p99 {vals[int(len(vals)*.99)]:.3f} max {vals[-1]:.3f}')
    print('frac lateral diff >0.5/1/2m', *[f'{sum(v>t for v in lat)/len(lat):.1%}' for t in (0.5,1,2)])
    # sector time deltas at 100m
    ta={}; tb={}
    for r in a:
        k=int(r['s']//100)
        if k not in ta: ta[k]=r['t']
    for r in b:
        k=int(r['s']//100)
        if k not in tb: tb[k]=r['t']
    ks=sorted(set(ta)&set(tb))
    deltas=[(k, ta[k]-tb[k]) for k in ks]
    print('sector dt (a-b) ms, top abs:', sorted(deltas,key=lambda x:-abs(x[1]))[:8])

if __name__=='__main__':
    a=load(sys.argv[1]); b=load(sys.argv[2]); label=sys.argv[3] if len(sys.argv)>3 else 'a vs b'
    action_stats(a,b,label)
    route_stats(a,b,label)
