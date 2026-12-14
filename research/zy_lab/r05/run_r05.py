"""R05 descriptive case replay. No future data in event labels; all output PRIVATE."""
import argparse, sys
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r02'))
from run_r02 import load,prepare,WINDOWS
EPS=.5

def sign(v): return 'up' if v>EPS else 'down' if v< -EPS else 'flat'
def bp(x,y):return round((float(x)-float(y))*100,10)
def replay(a,days):
    dmap={d:g.set_index('code') for d,g in a.groupby('day')}
    days=[d for d in sorted(days) if '2026-10-08'<=d<='2026-12-04' and pd.Timestamp(d).weekday()<5]
    idx={d:i for i,d in enumerate(days)}
    def pair(s,t): return ((dmap[t].y-dmap[s].y).dropna()*100).round(10)
    def market_excluding(p,c):
        p=p.drop(c,errors='ignore');n=len(p)
        return 'up' if n>=20 and 3*(p>EPS).sum()>=2*n else 'down' if n>=20 and 3*(p< -EPS).sum()>=2*n else 'other'
    first=[];gvn=[];retrace=[]
    for w,ref,s,r,last in WINDOWS:
        p=pair(s,r);future=[t for t in days if r<t<=last]
        for c,v in p.items():
            ys=dmap[s].loc[c,'y'];yr=dmap[r].loc[c,'y'];obs=[(t,bp(dmap[t].loc[c,'y'],yr),bp(dmap[t].loc[c,'y'],ys)) for t in future if c in dmap[t].index]
            k=sign(v);md=market_excluding(p,c);f=obs[0] if obs else None
            first.append(dict(window=w,code=c,anchor=s,event=r,market_other=md,initial=k,initial_bp=v,next_day=f[0] if f else '',next_vs_event=f[1] if f else np.nan,next_vs_anchor=f[2] if f else np.nan,outcome=sign(f[1]) if f else 'unknown',path=';'.join(f'{t}:{z:+.2f}' for t,_,z in obs)))
        for c,row in dmap[s].iterrows():
            path=[(t,bp(dmap[t].loc[c,'y'],row.y)) for t in days if r<=t<=last and c in dmap[t].index]
            start=next((i for i,(_,v) in enumerate(path) if v< -EPS),None)
            if start is None:continue
            best=path[start][1];best_day=path[start][0]
            for j,(t,v) in enumerate(path[start+1:],start+1):
                gap=round(v-best,10)
                if gap>EPS:
                    later=path[j+1:];f=later[0] if later else None
                    retrace.append(dict(window=w,code=c,first=path[start][0],first_bp=path[start][1],best_day=best_day,best_bp=best,event=t,event_bp=v,retrace_bp=gap,above_anchor=v>EPS,next_day=f[0] if f else '',next_bp=f[1] if f else np.nan,outcome=sign(round(f[1]-v,10)) if f else 'unknown',path=';'.join(f'{d}:{z:+.2f}' for d,z in path)))
                    break
                if v<best:best=v;best_day=t
    # Directional GVN replay: strictly past/current observations, last two consecutive observed GVN dates,
    # no more than 3 archived working-day intervals each; follow-up first *all-direction* observed price in next 3 data days.
    for c,g in a[a.day.isin(days)].groupby('code'):
        g=g.sort_values('day');obs=list(g[g.size_GVN.gt(0)].itertuples(index=False));allobs={row.day:row for row in g.itertuples(index=False)}
        for j in range(2,len(obs)):
            z0,z1,z2=obs[j-2:j+1];d0,d1,d2=z0.day,z1.day,z2.day
            if max(idx[d1]-idx[d0],idx[d2]-idx[d1])>3:continue
            prior=bp(z1.median_GVN,z0.median_GVN);current=bp(z2.median_GVN,z1.median_GVN)
            if prior<=EPS:continue
            label='stabilizes' if current<=EPS else 'continues_up'
            allprior=bp(z1.y,z0.y);allcurr=bp(z2.y,z1.y)
            future=days[idx[d2]+1:idx[d2]+4];later=next((t for t in future if t in allobs),None);f=bp(allobs[later].y,z2.y) if later else np.nan
            gvn.append(dict(code=c,start=d0,mid=d1,event=d2,prior_gvn_bp=prior,current_gvn_bp=current,prior_all_bp=allprior,current_all_bp=allcurr,classification=label,gvn_counts=f'{int(z0.size_GVN)}/{int(z1.size_GVN)}/{int(z2.size_GVN)}',next_day=later or '',next_all_bp=f,available_days=len(future),outcome=sign(f) if later else 'unknown',direction_agrees=allcurr<=EPS if label=='stabilizes' else allcurr>EPS))
    return {k:pd.DataFrame(v) for k,v in [('first',first),('gvn',gvn),('retrace',retrace)]}

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');args=p.parse_args();out=Path(args.out).resolve();checkout=Path(__file__).resolve().parents[3]
    if out==checkout or checkout in out.parents:p.error('private output outside checkout required')
    out.mkdir(parents=True,exist_ok=True);raw,m=load(args.archive);x,a=prepare(raw);assert (len(raw),len(x),len(a),a.code.nunique())==(56134,42017,30964,12385)
    r=replay(a,m.day)
    for k,v in r.items():v.to_csv(out/(k+'_PRIVATE.csv'),index=False)
    f=r['first'];g=r['gvn'];t=r['retrace'];assert len(f)==218 and len(t)==16
    print('FIRST',pd.crosstab([f.window,f.initial],f.outcome).to_string());print('MARKET EXCLUDED',pd.crosstab(f.window,f.market_other).to_string());print('GVN',pd.crosstab(g.classification,g.outcome).to_string());print('GVN current agreement',g.groupby('classification').direction_agrees.agg(['size','sum']).to_string());print('GVN unique',g.code.nunique(),'full followup',g.available_days.eq(3).sum());print('GVN stabilized with prior all up',len(g.query("classification=='stabilizes' and prior_all_bp>0.5 and current_all_bp<=0.5")));print('RETRACE',pd.crosstab(t.window,t.outcome).to_string());print('RETRACE anchors',t.above_anchor.sum())
if __name__=='__main__':main()
