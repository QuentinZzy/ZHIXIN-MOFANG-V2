"""R05: scenario economics on fixed R04 historical anomaly cohort. Aggregates only.
Usage: python run_lab06_r05.py R04_SCRIPT ARCHIVE NEW_CSV1 ... NEW_CSV5
"""
import sys,runpy,datetime as dt
from decimal import Decimal as D
from statistics import median
from collections import Counter
import pandas as pd
prior,*inputs=sys.argv[1:];sys.argv=['r04',*inputs];z=runpy.run_path(prior)
by,du,meta,days,ix,HH,P,wide=(z[k] for k in ['by','du','meta','days','ix','HH','P','wide']);eps=D('.5');cut='2026-12-04';triple={(c,t) for c,t,*_ in P};hf=[0,1,2,3,5]
def reference(c,t):
    h=[d for d in days[max(0,ix[t]-10):ix[t]] if c in by[d]];m=tuple(meta[t,c][k] for k in hf);ok=len(h)>=2 and 'UNKNOWN' not in m and all(tuple(meta[d,c][k] for k in hf)==m for d in h)
    return (max(by[d][c] for d in h),h[-1]) if ok else (None,None)
def caldays(t,d):return (dt.date.fromisoformat(d)-dt.date.fromisoformat(t)).days
def cap(T,u,rem,carry,stress):
    C=(carry-25)*D(rem)/365-5;S=-stress*u;terms=[T+C-10,S+C+50,S+50];e=min(terms);assert T+C-e>=10-D('1e-24') and S+C-e>=-50-D('1e-24') and S-e>=-50
    assert abs(float(e)-min(float(T)+(float(carry)-25)*rem/365-15,-float(stress*u)+(float(carry)-25)*rem/365+45,-float(stress*u)+50))<1e-8
    return e,tuple(i for i,v in enumerate(terms) if v==e)
rows=[]
for c,t,_,mat in HH:
    y=by[t][c];u=du[t,c];ref,lastref=reference(c,t);assert ref is not None and (y-ref)*100>=5;T=(y-ref)*100*u;assert abs(float(T)-(wide.loc[t,c]-float(ref))*100*float(u))<1e-8
    mature=mat!='UNKNOWN' and caldays(t,mat)>30;caps={}
    if mature:
        for name,carry,stress in [('base',D(100),D(10)),('stress25',D(100),D(25)),('carry50',D(50),D(10)),('carry150',D(150),D(10))]:caps[name]=cap(T,u,30,carry,stress)
    ds=[d for d in days[ix[t]+1:ix[t]+6] if d<=cut and (mat=='UNKNOWN' or d<mat)];obs=[d for d in ds if c in by[d]];loss=[(by[d][c]-y)*100*u for d in obs];pdv=((wide.loc[ds,c].dropna()-float(y))*100*float(u)).round(10);assert list(pdv.index)==obs and all(abs(float(v)-pdv[d])<1e-8 for d,v in zip(obs,loss))
    adverse=any((by[d][c]-y)*100>eps for d in obs);maxloss=max([D(0)]+loss) if obs else None;last=obs[-1] if obs else None;fresh=False;rem=None;hold=None;stress10=None;stress25=None;roll=None
    if last:
        rem=30-caldays(t,last);fresh=mature and rem>0 and ix[last]-ix[lastref]<=10 and tuple(meta[last,c][k] for k in hf)==tuple(meta[t,c][k] for k in hf)
        if fresh:
            space=(by[last][c]-ref)*100*u;C=D(75)*rem/365 # same assumed exit fee for holding and cash; incremental cost zero
            hold=space+C;stress10=-10*u+C;stress25=-25*u+C
            assert abs(float(hold)-(float(T)+float(pdv.iloc[-1])+75*rem/365))<1e-8
            rr,_=reference(c,last)
            if rr is not None:roll=(by[last][c]-rr)*100*u
    rows.append(dict(t=t,tri=(c,t) in triple,T=T,u=u,mature=mature,caps=caps,n=len(obs),adverse=adverse,maxloss=maxloss,last=last,rem=rem,fresh=fresh,hold=hold,stress10=stress10,stress25=stress25,roll=roll,space=(by[last][c]-ref)*100*u if fresh else None))
assert len(rows)==292 and sum(r['n']>0 for r in rows)==140 and sum(r['adverse'] for r in rows)==48
for name in ['base','stress25','carry50','carry150']:
    rr=[r for r in rows if name in r['caps']];v=[r['caps'][name][0] for r in rr];print('entry',name,'eligible',len(rr),'unknown',len(rows)-len(rr),'cap_ge0',sum(e>=0 for e in v),'cap_median',median(v),'binding',dict(Counter(r['caps'][name][1] for r in rr)),flush=True)
ad=[r for r in rows if r['adverse']];assert abs(float(median(r['maxloss'] for r in ad))-12.5616)<1e-8
print('adverse',len(ad),'maxloss_gt_T',sum(r['maxloss']>r['T'] for r in ad),'maxloss_gt_30d_net_carry',sum(r['maxloss']>D(100)*30/365 for r in ad),'median_days_at_100',median(r['maxloss']*365/100 for r in ad),'max_days_at_100',max(r['maxloss']*365/100 for r in ad),flush=True)
q=[r for r in rows if r['fresh']];print('update',len(q),'seen_but_stale_or_maturity',140-len(q),'missing',152,'space_le0',sum(r['space']<=0 for r in q),'hold_le_cash',sum(r['hold']<=0 for r in q),'stress10_below_minus50',sum(r['stress10']< -50 for r in q),'stress25_below_minus50',sum(r['stress25']< -50 for r in q),'instant10_over50',sum(10*r['u']>50 for r in q),'instant25_over50',sum(25*r['u']>50 for r in q),'rolling_known',sum(r['roll'] is not None for r in q),'old_positive_rolling_nonpositive',sum(r['roll'] is not None and r['space']>0 and r['roll']<=0 for r in q),flush=True)
for r in sorted([r for r in rows if r['tri']],key=lambda r:r['t']):print('triple anonymous',r['t'],'T',r['T'],'D',r['u'],'caps',{k:round(v[0],4) for k,v in r['caps'].items()},'last',r['last'],'fresh',r['fresh'],'remaining',r['rem'],'space',r['space'],'hold_vs_cash',r['hold'],'rolling',r['roll'],flush=True)
print('PASS R05 scenario arithmetic, 292 frozen history anomalies, 140 observed follow-ups; no executable quotes or actual returns',flush=True)
