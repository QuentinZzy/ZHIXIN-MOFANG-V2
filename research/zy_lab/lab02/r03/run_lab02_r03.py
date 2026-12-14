"""LAB02-R03: same-direction deterioration, observed interruptions, fixed cohorts."""
import csv, datetime as dt, sys
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'data_extension'/'v20261211'))
from check_increment import read_new, load
EPS=D('.5'); CUT='2026-12-04'

def cmp(v,tol=EPS):return 'larger' if v>tol else 'smaller' if v< -tol else 'similar'
def study(panel,days,cohort):
    ix={d:i for i,d in enumerate(days)}; seq=defaultdict(list); result=[]
    for (d,c),rows in sorted(panel.items()):
        if d not in ix:continue
        for k in ('GVN','TKN'):
            z=[(y,b) for a,y,b,_ in rows if a==k]
            if z:seq[c,k].append((d,median(y for y,_ in z),len(z),{b for _,b in z if b}))
    for (c,k),obs in seq.items():
        streak=0
        for j in range(1,len(obs)):
            a,b=obs[j-1:j+1]; g1=ix[b[0]]-ix[a[0]]; p=(b[1]-a[1])*100
            streak=streak+1 if g1<=3 and p>EPS else 0
            if not streak or (cohort=='new' and b[0]<=CUT):continue
            future=days[ix[b[0]]+1:ix[b[0]]+4]; q=obs[j+1] if j+1<len(obs) and obs[j+1][0] in future else None
            before=[t for t in future if not q or t<q[0]]; other=sum((t,c) in panel for t in before)
            r=dict(cohort=cohort,code=c,direction=k,start=a[0],anchor=b[0],prior_bp=p,gap1=g1,streak=streak,available=len(future),end=q[0] if q else '',other_days=other,missing_days=len(before)-other,anchor_n=b[2],next_n=q[2] if q else '',common=bool(a[3]&b[3]&q[3]) if q else '',state='unknown',next_bp='',gap2='',absolute='',pace='')
            if q:
                g2=ix[q[0]]-ix[b[0]]; v=(q[1]-b[1])*100;r.update(next_bp=v,gap2=g2,state='continues' if v>EPS else 'stops')
                if v>EPS:r.update(absolute=cmp(v-p),pace=cmp(v*g1-p*g2,EPS*g1*g2))
            result.append(r)
    return result

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit]
    assert nd==sorted(nd) and set(nd).isdisjoint(days) and len(nd)==5 and sum(map(len,new.values()))==4259
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    def core(ds):return [d for d in sorted(ds) if d>='2026-10-08' and dt.date.fromisoformat(d).weekday()<5]
    r=study(old,core(days),'old')+study({**old,**new},core(days+nd),'new');assert len(r)==1221
    out.mkdir(parents=True,exist_ok=True)
    with (out/'events_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
    print('PASS events',len(r))
if __name__=='__main__':main()
