"""R04: five-day follow-up from frozen R03 anchors; private output only.
Usage: python run_lab04_r04.py R03_REPLAY ARCHIVE PRIVATE_OUTPUT NEW_CSV1 ... NEW_CSV5
R03_REPLAY is the authorized supplementary independent replay script.
"""
import sys,runpy,csv
from pathlib import Path
from decimal import Decimal as D
from statistics import median
from collections import Counter
import pandas as pd
prior,archive,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);out.mkdir(parents=True,exist_ok=True)
sys.argv=['r03',archive,str(out/'rebuild_r03'),*files];z=runpy.run_path(prior)
E,by,days,wide,anchors,meta,daymap,a=(z[k] for k in ['E','by','days','wide','rows','meta','daymap','a'])
ix={d:i for i,d in enumerate(days)};eps=D('.5');zero=D('.000001');events={(w,c):(e,y,u,m,l) for w,c,e,y,u,m,l in E}
def sign(v):return 'unknown' if v is None else 'up' if v>eps else 'down' if v< -eps else 'flat'
def near(v,w):return (v is None and w is None) or (v is not None and w is not None and abs(float(v)-float(w))<1e-8)
rows=[]
for r in anchors:
    co,w,c,t=[r[k] for k in ['cohort','wave','code','end']];e,y,u,mat,l=events[w,c];cut='2026-12-04' if co=='old5' else '2026-12-11';ds=[d for d in days if t<d<=cut][:5];eligible=[d for d in ds if d<mat];obs=[(d,(by[c][d][0]-y)*100*u) for d in eligible if d in by[c]];base=(by[c][t][0]-y)*100*u;first=obs[0] if obs else None;last=obs[-1] if obs else None
    delta=[v-base for d,v in obs];full=[(t,base)]+obs;first_full=next((d for d,v in full if v<=zero),'');lost_full=any(d>first_full and v>zero for d,v in full) if first_full else None
    key=meta[t,c];peer=[]
    if last and 'UNKNOWN' not in key:peer=[(daymap[last[0]][i]-daymap[t][i])*100 for i in daymap[t].keys()&daymap[last[0]].keys() if i!=c and meta[t,i]==key]
    pm=median(peer) if len(peer)>=3 else None;dy=(by[c][last[0]][0]-by[c][t][0])*100 if last else None
    q=dict(cohort=co,wave=w,code=c,event=e,anchor=r['anchor'],start=r['start'],end=t,anchor_loss=base,anchor_peer_rel=r['peer_rel'],anchor_gap=sign(r['gap_change']),anchor_dy=sign(r['paired_dy']),available=len(ds),eligible=len(eligible),n=len(obs),first_date=first[0] if first else '',last_date=last[0] if last else '',first_change=delta[0] if delta else None,last_change=delta[-1] if delta else None,first_state=sign(delta[0]) if delta else 'unknown',last_state=sign(delta[-1]) if delta else 'unknown',any_worse=any(v>eps for v in delta) if obs else None,above_event=any(v>l+eps for d,v in obs) if obs else None,first_full=first_full,lost_full=lost_full,last_full=last[1]<=zero if last else None,endpoint=bool(last and len(ds)==5 and last[0]==ds[-1]),peer_n=len(peer),peer_med=pm,peer_rel=sign(dy-pm if pm is not None else None));rows.append(q)
    # Independent pandas price path and peer aggregation; compare observed dates, loss, and derived states.
    s=wide.loc[eligible,c].dropna();p=((s-float(y))*100*float(u)).round(10);b=round((wide.loc[t,c]-float(y))*100*float(u),10);dd=(p-b).round(10);ff=pd.concat([pd.Series([b],index=[t]),p]);hit=ff[ff.le(float(zero)+1e-10)];fd=hit.index[0] if len(hit) else '';assert list(p.index)==[d for d,v in obs] and all(near(v,p[d]) for d,v in obs) and near(base,b)
    assert (q['first_state'],q['last_state'],q['any_worse'],q['above_event'],q['first_full'],q['lost_full'],q['last_full'])==(sign(D(str(dd.iloc[0]))) if len(dd) else 'unknown',sign(D(str(dd.iloc[-1]))) if len(dd) else 'unknown',bool(dd.gt(.5).any()) if len(dd) else None,bool(p.gt(float(l)+.5+1e-10).any()) if len(p) else None,fd,bool(ff.loc[ff.index>fd].gt(float(zero)+1e-10).any()) if fd else None,bool(p.iloc[-1]<=float(zero)+1e-10) if len(p) else None)
    if last:
        m=a.loc[t];ids=m.index[(m[['rating','market','urban','db']]==list(key)).all(axis=1)] if 'UNKNOWN' not in key else [];v=((wide.loc[last[0]]-wide.loc[t])*100).round(10).dropna().drop(c);v=v[v.index.isin(ids)];med=v.median() if len(v)>=3 else None;assert len(v)==q['peer_n'] and near(med,pm);assert q['peer_rel']==sign(D(str(round(float(dy)-med,10))) if med is not None else None)
assert len(rows)==457 and len({(r['cohort'],r['wave'],r['code'],r['anchor']) for r in rows})==457
with (out/'follow_PRIVATE.csv').open('w',encoding='utf8',newline='') as fp:
    wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print('PASS 457 follow-up paths and peer comparisons')
for co,an in sorted({(r['cohort'],r['anchor']) for r in rows}):
    q=[r for r in rows if (r['cohort'],r['anchor'])==(co,an)];print(co,an,'N',len(q),'complete',sum(r['available']==5 for r in q),'mature',sum(r['eligible']<r['available'] for r in q),'first',Counter(r['first_state'] for r in q),'last',Counter(r['last_state'] for r in q),'anyworse',sum(r['any_worse'] is True for r in q),'aboveevent',sum(r['above_event'] is True for r in q),'full',sum(bool(r['first_full']) for r in q),'lostfull',sum(r['lost_full'] is True for r in q),'lastfull',sum(r['last_full'] is True for r in q),'endpoint',sum(r['endpoint'] for r in q));print('prior peer vs last',[(k,len(v),Counter(r['last_state'] for r in v),Counter(r['peer_rel'] for r in v)) for k in ['down','flat','up','unknown'] if (v:=[r for r in q if r['anchor_peer_rel']==k])]);print('full-window last',Counter(r['last_state'] for r in q if r['available']==5 and r['eligible']==5))
