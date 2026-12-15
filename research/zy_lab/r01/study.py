"""Usage: python -B study.py ZIP PRIVATE_CACHE PRIVATE_OUTPUT. Run after curves.collect."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r00b'))
from offline_inputs import trades

def run(archive,cache,out):
    if Path(__file__).resolve().parents[3] in (out.resolve(), *out.resolve().parents):
        raise ValueError('Private output must be outside the checkout')
    raw=trades(archive,cache)
    dates=sorted(raw.day.unique())
    v=raw[raw.plain & raw.y.gt(0)&raw.dur.gt(0)&raw.maturity.gt(pd.to_datetime(raw.day))].copy()
    x=v.groupby(['code','day'],as_index=False).agg(y=('y','median'),dur=('dur','median'),mat=('maturity','first'),rating=('rating','first'),market=('market','first'),kind=('kind','first'),region=('region','first'),city=('是否城投','first'))
    x['ix']=x.day.map(dict(zip(dates,range(len(dates)))))
    master=pd.read_csv(cache.parent/'R00B_03_04/issuer_grades.csv',keep_default_na=False).set_index('code')
    x['issuer']=x.code.map(master.issuer)
    cr=pd.read_csv(out/'curves.csv')
    curves={(c,d):g.sort_values('term') for (c,d),g in cr.groupby(['curve','day'])}
    def rate(c,d,term):
        g=curves.get((c,d))
        return np.full(len(term),np.nan) if g is None else np.interp(term,g.term,g.y,left=np.nan,right=np.nan)
    daily={d:g.set_index('code') for d,g in x.groupby('day')}
    wave=[('W1','2026-11-02','2026-11-06'),('W2','2026-11-16','2026-11-20'),('W3','2026-11-27','2026-12-04')]
    frames=[]
    def step(c,s,t,w,mode):
        g=daily[s].copy()
        g['yt']=daily[t].y.reindex(g.index)
        g['full_pool']=len(g)
        g['h']=dates.index(t)-dates.index(s)
        age=(g.mat-pd.Timestamp(s)).dt.days/365.25
        end=(g.mat-pd.Timestamp(t)).dt.days/365.25
        g['bucket']=pd.cut(age,[0,1,2,3,5,np.inf],labels=['0-1','1-2','2-3','3-5','5+'])
        g['benchmark']=100*(rate(c,t,end)-rate(c,s,age))
        g['fixed_rate']=100*(rate(c,t,age)-rate(c,s,age))
        g['dy']=100*(g.yt-g.y)
        g['spread']=g.dy-g.benchmark
        g['price']=-g.dur*g.dy
        g['rate_price']=-g.dur*g.benchmark
        g['spread_price']=-g.dur*g.spread
        hist=x[x.ix.between(dates.index(s)-19,dates.index(s))]
        g['activity']=pd.cut(g.index.map(hist.code.value_counts()),[0,1,3,20],labels=['1','2-3','4+'])
        count=hist[hist.issuer.ne('')].groupby('issuer').code.nunique()
        g['issuer_size']=pd.cut(g.issuer.map(count),[0,1,3,np.inf],labels=['1','2-3','4+']).astype('string').fillna('unknown')
        g=g.assign(s=s,t=t,wave=w,mode=mode,curve=c)
        frames.append(g.reset_index())
    for c in cr.curve.unique():
        for i,t in enumerate(dates):
            if t>='2026-10-08' and i:step(c,dates[i-1],t,'core','rolling')
        for w,s,e in wave:
            for t in dates[dates.index(s)+1:dates.index(s)+12]:
                step(c,s,t,w,'fixed')
    allrows=pd.concat(frames,ignore_index=True)
    allrows.to_pickle(out/'paths.pkl')
    a=allrows[allrows.spread.notna()].copy()
    assert (a.price-a.rate_price-a.spread_price).abs().max()<1e-8
    a['up_wider']=(a.dy< -1e-8)&(a.spread>1e-8)
    keys=['curve','mode','wave','s','t','h']
    dailyfull=allrows.groupby(keys).agg(pool=('code','size'),seen=('yt','count'),curve_seen=('benchmark','count'))
    summ=a.groupby(keys).agg(pairs=('code','size'),bonds=('code','nunique'),dy=('dy','mean'),benchmark=('benchmark','mean'),spread=('spread','mean'),fixed_rate=('fixed_rate','mean'),price=('price','mean'),rate_price=('rate_price','mean'),spread_price=('spread_price','mean'),up_wider=('up_wider','sum'))
    summary=dailyfull.join(summ).reset_index()
    summary.to_csv(out/'decomposition.csv',index=False)
    ends={w:e for w,s,e in wave}
    within=allrows[(allrows['mode']=='fixed')&(allrows.t<=allrows.wave.map(ends))&(allrows.curve=='gov')].copy()
    within['first']=within.h.where(within.dy.lt(-.5))
    within['lag']=within.benchmark.lt(-.5)&within.dy.ge(-.5)
    groups=[]
    for field in ['rating','market','bucket','city','region','activity','issuer_size']:
        for (w,category),g in within.groupby(['wave',field],observed=True):
            seen=g.dropna(subset=['spread'])
            times=g.groupby('code')['first'].min()
            path=g.sort_values('h').dropna(subset=['dy']).copy()
            path['prior']=path.groupby('code').dy.shift()
            groups.append([field,category,w,len(times),len(g),g.yt.count(),len(seen),seen.lag.sum(),times.count(),times.median(),seen.dy.mean(),seen.spread.mean(),((path.prior<-.5)&(path.dy<-.5)).sum(),((path.prior<-.5)&(path.dy>path.prior+.5)).sum()])
    pd.DataFrame(groups,columns='field category wave pool opportunities seen matched lag first_seen median_first_h dy spread consecutive_below renewed_worsening'.split()).to_csv(out/'groups.csv',index=False)
    counts=[]
    for tol in [0.000001,.5,1]:
        for (w,h),g in within.groupby(['wave','h']):
            b,y,z=g.benchmark,g.dy,g.spread
            cat=np.select([b.lt(-tol)&y.lt(-tol)&z.lt(-tol),b.lt(-tol)&y.lt(-tol)&z.gt(tol),b.lt(-tol)&y.abs().le(tol),b.lt(-tol)&y.gt(tol),b.gt(tol)&z.lt(-tol)&y.notna(),b.lt(-tol)&y.isna(),b.isna()],['sync_narrow','up_wider','flat','opposite','resilient','unseen','no_curve'],default='other')
            for label,n in pd.Series(cat).value_counts().items():counts.append([w,h,tol,label,n])
    pd.DataFrame(counts,columns=['wave','h','tol','category','n']).to_csv(out/'classes.csv',index=False)
    return allrows
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
