"""R05: pre-reversal evidence versus contemporaneous and later observations.
Usage: python run_lab04_r05.py R04_SCRIPT R03_REPLAY ARCHIVE PRIVATE_OUTPUT NEW_CSV1 ... NEW_CSV5
"""
import sys,runpy,csv
from pathlib import Path
from decimal import Decimal as D
from statistics import median
from collections import Counter
import pandas as pd
r04,r03,archive,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);out.mkdir(parents=True,exist_ok=True)
sys.argv=['r04',r03,archive,str(out/'rebuild_r04'),*files];z=runpy.run_path(r04);r=z['z'];by,days,wide,meta,daymap,a,dr,vals=(r[k] for k in ['by','days','wide','meta','daymap','a','dr','vals']);events=z['events'];anchors=z['rows'];ix={d:i for i,d in enumerate(days)};eps=D('.5');sign=z['sign'];near=z['near'];rows=[]
def context(c,s,t):
    if s==t:return dict(market_n=0,market_med=None,market='unknown',market_rel='unknown',peer_n=0,peer_med=None,peer_rel='unknown',gvn=None,tkn=None,gap_change=None)
    dy=(by[c][t][0]-by[c][s][0])*100;v={i:(daymap[t][i]-daymap[s][i])*100 for i in daymap[s].keys()&daymap[t].keys() if i!=c};n=len(v);m=median(v.values()) if n>=20 else None;market='unknown' if m is None else 'up' if sum(x>eps for x in v.values())*3>=2*n else 'down' if sum(x< -eps for x in v.values())*3>=2*n else 'other';key=meta[s,c];p=[x for i,x in v.items() if 'UNKNOWN' not in key and meta[s,i]==key];pm=median(p) if len(p)>=3 else None
    d={k:(dr[t,c,k]-dr[s,c,k])*100 if (t,c,k) in dr and (s,c,k) in dr else None for k in ['GVN','TKN']};gap=((vals[t,c][0]-vals[s,c][0])-(vals[t,c][1]-vals[s,c][1]))*100 if (t,c) in vals and (s,c) in vals else None
    v2=((wide.loc[t]-wide.loc[s])*100).round(10).dropna().drop(c);b=a.loc[s];ids=b.index[(b[['rating','market','urban','db']]==list(key)).all(axis=1)] if 'UNKNOWN' not in key else [];p2=v2[v2.index.isin(ids)];m2=v2.median() if len(v2)>=20 else None;pm2=p2.median() if len(p2)>=3 else None;market2='unknown' if m2 is None else 'up' if v2.gt(.5).sum()*3>=2*len(v2) else 'down' if v2.lt(-.5).sum()*3>=2*len(v2) else 'other';dy2=round((wide.loc[t,c]-wide.loc[s,c])*100,10)
    assert (n,len(p),market)==(len(v2),len(p2),market2) and near(m,m2) and near(pm,pm2) and near(dy,dy2)
    for k in d:
        g=r['direc'];v3=round((g.loc[t,c,k]-g.loc[s,c,k])*100,10) if (t,c,k) in g.index and (s,c,k) in g.index else None;assert near(d[k],v3)
    g=r['v'];v3=round(((g.loc[t,c].vy-g.loc[s,c].vy)-(g.loc[t,c].val-g.loc[s,c].val))*100,10) if (t,c) in g.index and (s,c) in g.index else None;assert near(gap,v3)
    rel=sign(dy-m if m is not None else None);pr=sign(dy-pm if pm is not None else None);assert rel==sign(D(str(round(dy2-m2,10))) if m2 is not None else None) and pr==sign(D(str(round(dy2-pm2,10))) if pm2 is not None else None)
    return dict(market_n=n,market_med=m,market=market,market_rel=rel,peer_n=len(p),peer_med=pm,peer_rel=pr,gvn=d['GVN'],tkn=d['TKN'],gap_change=gap)
for q in anchors:
    co,w,c,t=[q[k] for k in ['cohort','wave','code','end']];e,y,u,mat,l=events[w,c];cut='2026-12-04' if co=='old5' else '2026-12-11';ds=[d for d in days if t<d<=cut][:5];eligible=[d for d in ds if d<mat];base=q['anchor_loss'];obs=[(d,(by[c][d][0]-y)*100*u) for d in eligible if d in by[c]];hit=next(((d,v) for d,v in obs if v>base+eps),None);above=next(((d,v) for d,v in obs if v>l+eps),None);prior=[(d,v) for d,v in obs if hit and d<hit[0]];prev=prior[-1] if prior else (t,base);pre=context(c,t,prev[0]) if hit else context(c,t,t);now=context(c,prev[0],hit[0]) if hit else context(c,t,t)
    fd=[d for d in days if hit and hit[0]<d<=cut][:3];post=[(d,(by[c][d][0]-y)*100*u) for d in fd if d<mat and d in by[c]];status='unknown' if not obs else 'reversal' if hit else 'no_observed_reversal';p=wide.loc[eligible,c].dropna();loss=((p-float(y))*100*float(u)).round(10);h=loss[loss.gt(float(base)+.5+1e-10)];ab=loss[loss.gt(float(l)+.5+1e-10)];assert bool(hit)==bool(q['any_worse']) and bool(above)==bool(q['above_event']);assert (hit[0] if hit else '')==(h.index[0] if len(h) else '') and (above[0] if above else '')==(ab.index[0] if len(ab) else '')
    if hit:
        pre2=loss[loss.index<hit[0]];assert len(prior)==len(pre2) and near(hit[1],h.iloc[0]) and prev[0]==(pre2.index[-1] if len(pre2) else t) and near(prev[1],pre2.iloc[-1] if len(pre2) else base);v2=((wide.loc[[d for d in fd if d<mat],c].dropna()-float(y))*100*float(u)).round(10);assert list(v2.index)==[d for d,v in post] and all(near(v,v2[d]) for d,v in post)
    q2={k:q[k] for k in ['cohort','wave','code','anchor','event','end','anchor_loss','anchor_peer_rel','anchor_gap','anchor_dy','available','n','last_state']};q2.update(event_loss=l,status=status,hit=hit[0] if hit else '',hit_loss=hit[1] if hit else None,hit_extra=hit[1]-base if hit else None,max_extra=max(v-base for d,v in obs) if obs else None,hit_gap=ix[hit[0]]-ix[t] if hit else None,prior_n=len(prior) if hit else None,pre_date=prev[0] if hit else '',pre_extra=prev[1]-base if hit else None,above_event_date=above[0] if above else '',anchor_already_above=base>l+eps,follow_available=len(fd) if hit else None,follow_n=len(post) if hit else None,follow_first=sign(post[0][1]-hit[1]) if post else 'unknown',follow_reanchor=any(v<=base+eps for d,v in post) if post else None);q2.update({'pre_'+k:v for k,v in pre.items()});q2.update({'at_'+k:v for k,v in now.items()});rows.append(q2)
assert len(rows)==457 and len({tuple(q[k] for k in ['cohort','wave','code','anchor']) for q in rows})==457
with (out/'reversals_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print('PASS 457 reversal windows, dates and independent context/follow-up checks')
for co,an in sorted({(q['cohort'],q['anchor']) for q in rows}):
    v=[q for q in rows if (q['cohort'],q['anchor'])==(co,an)];h=[q for q in v if q['hit']];ab=[q for q in v if q['above_event_date']];print(co,an,len(v),Counter(q['status'] for q in v),'above',len(ab),'above_already',sum(q['anchor_already_above'] for q in ab),'above_without_hit',sum(not q['hit'] for q in ab),'delayed',sum(q['prior_n']>0 for q in h),'anchor peer',Counter(q['anchor_peer_rel'] for q in h),'at_market',Counter(q['at_market'] for q in h),'at_market_rel',Counter(q['at_market_rel'] for q in h),'at_peer_rel',Counter(q['at_peer_rel'] for q in h),'follow',Counter(q['follow_first'] for q in h),'follow_reanchor',sum(q['follow_reanchor'] is True for q in h),'hit_extra_median',median(q['hit_extra'] for q in h) if h else None)
