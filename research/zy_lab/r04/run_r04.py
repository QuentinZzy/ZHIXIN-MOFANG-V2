"""R04: fixed-member transitions and observed reversals. All outputs private."""
import argparse, sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r02'))
from run_r02 import load,prepare,WINDOWS

def research(a,days,eps=.5):
    dmap={d:g.set_index('code') for d,g in a.groupby('day')}
    days=[d for d in sorted(days) if '2026-10-08'<=d<='2026-12-04' and pd.Timestamp(d).weekday()<5]
    def pair(s,t):
        return ((dmap[t].y-dmap[s].y).dropna()*100).round(10)
    def counts(v): return [int((v>eps).sum()),int((v.abs()<=eps).sum()),int((v< -eps).sum())]
    def direct(v):
        u,f,d=counts(v);n=len(v)
        return 1 if n>=20 and 3*u>=2*n else -1 if n>=20 and 3*d>=2*n else 0
    def classify(v):return np.where(v>eps,'up',np.where(v< -eps,'down','flat'))
    pairs=[pair(s,t) for s,t in zip(days[:-1],days[1:])]; ds=[direct(v) for v in pairs]
    transitions=[];groups=[];paths=[];case=[];follow=[]
    # Freeze the prior interval common direction before examining the next interval.
    for i in range(1,len(pairs)):
        if ds[i-1]==0:continue
        p,q=pairs[i-1],pairs[i]; z=pd.concat([p.rename('prior'),q.rename('next')],axis=1,join='inner'); same=p[p*ds[i-1]>eps]; hit=z.loc[z.index.intersection(same.index)]; u,f,d=counts(hit.next*ds[i-1]); su,sf,sd=counts(z.prior*ds[i-1]); nu,nf,nd=counts(z.next*ds[i-1]);
        transitions.append(dict(start=days[i-1],mid=days[i],end=days[i+1],prior_direction=ds[i-1],next_direction=ds[i],prior_n=len(p),next_n=len(q),prior_aligned=len(same),triple=len(z),triple_prior_aligned=su,triple_next_aligned=nu,aligned_seen=len(hit),aligned_missing=len(same)-len(hit),continue_n=u,flat_n=f,reverse_n=d,prior_median=p.median(),next_median=q.median(),triple_prior_median=z.prior.median(),triple_next_median=z.next.median(),aligned_next_median=hit.next.median()))
        for c,row in hit.iterrows():case.append(dict(kind='transition',code=c,start=days[i-1],mid=days[i],end=days[i+1],prior=row.prior,next=row.next))
    # Pressure-end anchor -> first repair day: retain every anchor bond, classify only observed ones.
    for w,ref,s,r,last in WINDOWS:
        p=pair(s,r); future=[t for t in days if r<t<=last]
        for label,cohort in [('down',p[p< -eps]),('flat',p[p.abs()<=eps]),('up',p[p>eps])]:
            n=len(cohort); records=[]
            for c,dy in cohort.items():
                y0=dmap[s].loc[c,'y']; yr=dmap[r].loc[c,'y']; obs=[(t,round((dmap[t].loc[c,'y']-yr)*100,10),round((dmap[t].loc[c,'y']-y0)*100,10)) for t in future if c in dmap[t].index]
                e=next((v for v in obs if v[0]==last),None); first=obs[0] if obs else None
                rec=dict(window=w,initial=label,code=c,first_bp=dy,any_seen=bool(obs),first_later=first[1] if first else np.nan,any_worse=any(v[1]>eps for v in obs),any_improve=any(v[1]< -eps for v in obs),any_back_to_anchor=any(v[2]>=-eps for v in obs),any_above_anchor=any(v[2]>eps for v in obs),end_seen=e is not None,end_vs_first=e[1] if e else np.nan,end_vs_anchor=e[2] if e else np.nan,path=';'.join(f'{t}:{b:+.2f}/{h:+.2f}' for t,b,h in obs))
                records.append(rec);follow.append(rec)
            df=pd.DataFrame(records);seen=df[df.any_seen];end=df[df.end_seen];u,f,d=counts(seen.first_later);eu,ef,ed=counts(end.end_vs_first)
            groups.append(dict(window=w,initial=label,pool=n,seen=len(seen),unknown=n-len(seen),first_up=u,first_flat=f,first_down=d,any_worse=int(seen.any_worse.sum()),any_improve=int(seen.any_improve.sum()),back_to_anchor=int(seen.any_back_to_anchor.sum()),above_anchor=int(seen.any_above_anchor.sum()),end_seen=len(end),end_unknown=n-len(end),end_up=eu,end_flat=ef,end_down=ed))
        # All observed paths, freeze first improvement vs pressure anchor.
        for c in dmap[s].index:
            y0=dmap[s].loc[c,'y']; obs=[(t,round((dmap[t].loc[c,'y']-y0)*100,10)) for t in days if r<=t<=last and c in dmap[t].index]; j=next((j for j,(_,v) in enumerate(obs) if v< -eps),None)
            if j is None:continue
            t0,v0=obs[j]; later=obs[j+1:]; best=v0; retrace=[]; max_retrace=0.0
            for t,v in later:
                gap=round(v-best,10);max_retrace=max(max_retrace,gap)
                if gap>eps:retrace.append((t,gap))
                best=min(best,v)
            paths.append(dict(window=w,code=c,first_improved=t0,first_bp=v0,later_seen=bool(later),later_n=len(later),any_retrace=bool(retrace),max_retrace=max_retrace if later else np.nan,back_to_anchor=any(v>=-eps for _,v in later),above_anchor=any(v>eps for _,v in later),end_seen=bool(later and later[-1][0]==last),right_censored=t0==last,path=';'.join(f'{t}:{v:+.2f}' for t,v in obs)))
    return {k:pd.DataFrame(v) for k,v in [('transitions',transitions),('first_day_follow',groups),('paths_PRIVATE',paths),('follow_PRIVATE',follow),('transition_cases_PRIVATE',case)]}

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');args=p.parse_args();out=Path(args.out).resolve();checkout=Path(__file__).resolve().parents[3]
    if out==checkout or checkout in out.parents:p.error('private output outside repository required')
    out.mkdir(parents=True,exist_ok=True);raw,m=load(args.archive);x,a=prepare(raw);assert (len(x),len(a),a.code.nunique())==(42017,30964,12385)
    for eps in [.5,1.0]:
        r=research(a,m.day,eps);suffix='' if eps==.5 else '_eps1'
        for k,v in r.items():v.to_csv(out/(k+suffix+'.csv'),index=False)
        print('EPS',eps);print(r['transitions'].to_string(index=False));print(r['first_day_follow'].to_string(index=False));print(r['paths_PRIVATE'].groupby('window').agg(improved=('code','size'),later_seen=('later_seen','sum'),any_retrace=('any_retrace','sum'),back_to_anchor=('back_to_anchor','sum'),above_anchor=('above_anchor','sum'),end_seen=('end_seen','sum'),right_censored=('right_censored','sum')).to_string())
if __name__=='__main__':main()
