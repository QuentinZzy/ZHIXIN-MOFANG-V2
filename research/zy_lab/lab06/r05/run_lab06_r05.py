"""LAB06 R05: observed damage and conditional compensation; aggregate only.
Usage: python run_lab06_r05.py LAB05_R06_CHECK ARCHIVE NEW_CSV1 ... NEW_CSV5
"""
import sys,runpy
from decimal import Decimal as D
from statistics import median
from itertools import combinations
import pandas as pd
prior,archive,*files=sys.argv[1:];sys.argv=['prior',archive,*files];z=runpy.run_path(prior)
x,A,B,days,ix,fields=(z[k] for k in ['x','A','B','days','ix','fields']);cut='2026-12-04';g=x.groupby(['day','code']);a=g[['y','dur']].median().join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));matlast=x.sort_values('更新时间',kind='stable').groupby(['day','code']).mat.last();wide=a.y.unstack().reindex(days);by={d:b.droplevel(0) for d,b in a.groupby(level=0)}
def dec(v):return D(str(round(float(v),10)))
def comp(v,g):return v*365/g
R=[];N=0
W=[('2026-10-20','2026-10-27','2026-10-30','2026-11-02'),('2026-11-03','2026-11-06','2026-11-16','2026-11-16'),('2026-11-17','2026-11-20','2026-11-26','2026-11-27')]
for rs,re,ss,se in W:
    p=a.reset_index();p=p[p.day.between(rs,re)];ref=p.groupby('code')[['y','dur']].median();last=p.sort_values('day').drop_duplicates('code',keep='last');ref=ref.join(last.assign(m=[matlast.loc[d,c] for d,c in zip(last.day,last.code)]).set_index('code').m);ref=ref[ref.m.gt(ss)];L=((wide.loc[ss:se,ref.index]-ref.y)*100*ref.dur).round(10)
    for c,d in ref.iterrows():
        hit=L[c][L[c].ge(9.999999)&(L.index<d.m)]
        if hit.empty:continue
        N+=1;t=hit.index[0];ds=[t]+[s for s in days[ix[t]+1:ix[t]+6] if s<=cut and s<d.m];p=wide.loc[ds,c].dropna();step=(p.diff()*100*d.dur).round(10);stop=step[step.le(.5)]
        if stop.empty:continue
        R.append((c,stop.index[0],dec(d.dur),d.m))
assert N==405 and len(R)==148
H=A[A.co.eq('old')&A.hc.ge(5)];assert len(H)==292
H=[(r.c,r.t,dec(a.loc[r.t,r.c].dur),a.loc[r.t,r.c].mat,dec(r.hc)) for r in H.itertuples()]
def paths(co,version,cutoff,mode):
    rows=[]
    for c,t,u,mat,*h in co:
        ds=[d for d in days[ix[t]+1:ix[t]+6] if d<=cutoff and (mat=='UNKNOWN' or d<mat)];base=dec(wide.loc[t,c]);obs=[(d,(dec(wide.loc[d,c])-base)*100) for d in ds if pd.notna(wide.loc[d,c])];q=((wide.loc[ds,c].dropna()-float(base))*100).round(10);assert list(q.index)==[d for d,v in obs] and all(abs(float(v)-q[d])<1e-8 for d,v in obs);loss=[v*u for d,v in obs];hit=next(((d,v*u) for d,v in obs if (v*u if mode=='repair' else v)>D('.5')),None);maxloss=max([D(0)]+loss) if obs else None;assert maxloss is None if q.empty else abs(float(maxloss)-max(0,float(u)*q.max()))<1e-8
        T=h[0]*u if h else None;Tnew=T+hit[1] if hit and T is not None else None
        rows.append(dict(c=c,t=t,n=len(obs),hit=hit is not None,maxloss=maxloss,firstloss=hit[1] if hit else None,T=T,Tnew=Tnew,firstday=hit[0] if hit else ''))
    v=[r for r in rows if r['hit']];print(mode,version,'n/seen/adverse',len(rows),sum(r['n']>0 for r in rows),len(v),'first damage median/max',median(r['firstloss'] for r in v),max(r['firstloss'] for r in v),'max damage median/max',median(r['maxloss'] for r in v),max(r['maxloss'] for r in v))
    for carry in [D(50),D(100),D(150)]:
        print('carry',carry,'median days',median(comp(r['maxloss'],carry) for r in v),'covered 30/90',*[sum(r['maxloss']<=carry*h/365 for r in v) for h in [30,90]])
    if mode=='history':
        print('history T<max damage',sum(r['maxloss']>r['T'] for r in v),'first damage>T',sum(r['firstloss']>r['T'] for r in v),'T median old/new first hit',median(r['T'] for r in v),median(r['Tnew'] for r in v))
        f=B[B.version.eq(version)].set_index(['t','c']);assert all(abs(float(r['maxloss'])-f.loc[r['t'],r['c']].max_loss)<1e-8 for r in rows if r['n']);assert all(r['hit']==bool(f.loc[r['t'],r['c']].any_worse) for r in rows if r['n'])
    return rows
for co,mode in [(R,'repair'),(H,'history')]:
    old=paths(co,'old',cut,mode);ext=paths(co,'extension','2026-12-11',mode);assert sum(r['hit'] for r in old)==sum(r['hit'] for r in ext)==(17 if mode=='repair' else 48)
    if mode=='repair':assert sum(r['n']>0 for r in old)==57 and abs(float(median(r['maxloss'] for r in old if r['hit']))-29.7462)<1e-5
    else:assert sum(r['n']>0 for r in old)==140
pairs=[]
for s,t in [('2026-10-27','2026-11-02'),('2026-11-06','2026-11-16'),('2026-11-20','2026-11-27')]:
    b=by[s].loc[sorted(set(by[s].index)&set(by[t].index))];fs=fields[:5];b=b[b.rating.isin(['AAA','AA+'])&b[fs].ne('UNKNOWN').all(axis=1)]
    for _,v in b.groupby(fs):
        for c,k in combinations(v.index,2):
            c,k=sorted([c,k],key=lambda j:v.loc[j,'dur']);u1,u2=map(dec,[v.loc[c,'dur'],v.loc[k,'dur']]);
            if u2-u1<1:continue
            y1,y2=map(dec,[v.loc[c,'y'],v.loc[k,'y']]);g=(y2-y1)*100;d=(dec(wide.loc[t,k])-y2)*100*u2-(dec(wide.loc[t,c])-y1)*100*u1;assert g>0 and d>0;d2=((wide.loc[t,k]-float(y2))*float(u2)-(wide.loc[t,c]-float(y1))*float(u1))*100;assert abs(float(d)-d2)<1e-8;pairs.append((g,d))
assert len(pairs)==25 and abs(float(median(d for g,d in pairs))-22.5886)<1e-6
print('duration pairs',len(pairs),'median extra yield',median(g for g,d in pairs),'median extra loss',median(d for g,d in pairs),'median days',median(comp(d,g) for g,d in pairs))
for h in [30,90,180,365]:print('duration horizon',h,'covered',sum(g*h/365>=d for g,d in pairs),'required annual incremental net carry median',median(d*365/h for g,d in pairs))
print('PASS conditional compensation, fixed anchor paths and duration pairs; no real quotes or net carry inferred')
