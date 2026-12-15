"""LAB04 closeout: replay R05 chain, key historical summaries and limited sensitivity.
Usage: python check_lab04_r06.py R05 R04 R03 ARCHIVE OUTPUT FROZEN_R05_DIR NEW_CSV1 ... NEW_CSV5
"""
import sys,runpy
from pathlib import Path
from decimal import Decimal as D
from collections import Counter
from statistics import median
import pandas as pd
r05,r04,r03,archive,out,frozen,*files=sys.argv[1:];out=Path(out).resolve();frozen=Path(frozen).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);assert out!=frozen and frozen not in out.parents and out not in frozen.parents
sys.argv=['r05',r04,r03,archive,str(out),*files];z=runpy.run_path(r05);r=z['r'];by,days,daymap,meta,raw=(r[k] for k in ['by','days','daymap','meta','p']);events=z['events'];anchors=z['anchors'];reversals=z['rows'];keys=['cohort','wave','code','anchor']
for name in ['rebuild_r04/rebuild_r03/anchors_PRIVATE.csv','rebuild_r04/follow_PRIVATE.csv','reversals_PRIVATE.csv']:
    a=pd.read_csv(frozen/name).sort_values(keys).reset_index(drop=True);b=pd.read_csv(out/name).sort_values(keys).reset_index(drop=True);pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-10,atol=1e-10);print('PASS frozen',name,len(a),len(a.columns),'byte_equal', (frozen/name).read_bytes()==(out/name).read_bytes())
def path(c,t,cut,h,mat,y,u):return [(d,(by[c][d][0]-y)*100*u) for d in [d for d in days if t<d<=cut][:h] if d<mat and d in by[c]]
def refs(c,s,t,omit=None):
    common=daymap[s].keys()&daymap[t].keys();v={i:(daymap[t][i]-daymap[s][i])*100 for i in common if i!=c and not (omit and i==omit[1] and omit[0] in (s,t))};p=[x for i,x in v.items() if 'UNKNOWN' not in meta[s,c] and meta[s,i]==meta[s,c]];m=median(v.values()) if len(v)>=20 else None;pm=median(p) if len(p)>=3 else None;market='unknown' if m is None else 'up' if sum(x>D('.5') for x in v.values())*3>=2*len(v) else 'down' if sum(x<D('-.5') for x in v.values())*3>=2*len(v) else 'other';return len(v),m,len(p),pm,market
intervals=set();baseline={};eps=D('.5')
for co,cut,h,waves in [('old5','2026-12-04',5,('W1','W2','W3')),('extended10','2026-12-11',10,('W3',))]:
    er=[(w,c,*v) for (w,c),v in events.items() if w in waves];counts=Counter();frozen_anchors={}
    for w,c,e,y,u,mat,l in er:
        obs=path(c,e,cut,h,mat,y,u);counts['events']+=1;counts['seen']+=bool(obs);counts['steps']+=len(obs)
        if obs:
            counts['improve']+=obs[-1][1]<l-D('.000001');counts['full']+=obs[-1][1]<=D('.000001');counts['half']+=obs[-1][1]<=l/2+D('.000001')
        seq=[(e,l)]+obs
        for (s,_),(t,_) in zip(seq,seq[1:]):intervals.add((c,s,t))
        for k,hit in [('stop',next((t for (s,v),(t,b) in zip(seq,seq[1:]) if b-v<=eps),None)),('below',next((t for t,b in obs if b<l-eps),None))]:
            if hit:frozen_anchors[w,c,k]=hit
    actual={(q['wave'],q['code'],q['anchor']):q['end'] for q in anchors if q['cohort']==co};assert frozen_anchors==actual
    assert (counts['events'],counts['seen'],counts['steps'],counts['improve'],counts['full'],counts['half'])==((405,179,264,132,17,70) if co=='old5' else (160,102,199,85,32,65));print('PASS R01/R02',co,dict(counts))
    for tol in [D('.25'),D('.5'),D('1')]:
        fixed=Counter();fresh=Counter();
        for w,c,e,y,u,mat,l in er:
            obs=path(c,e,cut,h,mat,y,u);seq=[(e,l)]+obs
            for k,hit in [('stop',next((t for (s,v),(t,b) in zip(seq,seq[1:]) if b-v<=tol),None)),('below',next((t for t,b in obs if b<l-tol),None))]:
                if hit:
                    fresh[k,'anchors']+=1;b=(by[c][hit][0]-y)*100*u;post=path(c,hit,cut,5,mat,y,u);fresh[k,'seen']+=bool(post);fresh[k,'reversal']+=any(v>b+tol for d,v in post)
                if (w,c,k) in actual:
                    t=actual[w,c,k];b=(by[c][t][0]-y)*100*u;post=path(c,t,cut,5,mat,y,u);fixed[k,'reversal']+=any(v>b+tol for d,v in post)
        print('SENS',co,str(tol),'reselected',dict(fresh),'fixed',dict(fixed))
        if tol==eps:assert fresh['stop','reversal']==(17 if co=='old5' else 3) and fresh['below','reversal']==(17 if co=='old5' else 3)
for q in r['rows']:intervals.add((q['code'],q['start'],q['end']))
for q in anchors:
    if q['last_date']:intervals.add((q['code'],q['end'],q['last_date']))
for q in reversals:
    if q['hit']:
        if q['pre_date']!=q['end']:intervals.add((q['code'],q['end'],q['pre_date']))
        intervals.add((q['code'],q['pre_date'],q['hit']))
ex=[(d,c) for (d,c),v in raw.items() for rec in v if d>'2026-12-04' and rec[0]>10];assert len(ex)==1 and len(raw[ex[0]])==1 and ex[0][1] not in {c for w,c in events};changed=[(c,s,t) for c,s,t in intervals if refs(c,s,t)!=refs(c,s,t,ex[0])];print('EXTREME exclusion',len(intervals),'unique target-endpoint comparisons; changed',len(changed));assert not changed
print('PASS limited closeout checks; no original Topic04 private cohort identity or full historical engineering acceptance')
