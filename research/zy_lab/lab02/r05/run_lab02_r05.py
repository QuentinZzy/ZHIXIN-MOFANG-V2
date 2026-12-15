"""R05: frozen R04 response labels and subsequent observed prices; private output only."""
import csv, datetime as dt, sys
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r04'))
from run_lab02_r04 import load, read_new, study, metadata, evaluate
EPS=D('.5'); CUT='2026-12-04'
def sign(v):return 'unknown' if v is None else 'up' if v>EPS else 'down' if v< -EPS else 'flat'
def core(ds):return [d for d in sorted(ds) if d>='2026-10-08' and dt.date.fromisoformat(d).weekday()<5]
def follow(panel,days,events):
    all_y=defaultdict(dict); dir_y=defaultdict(dict); ix={d:i for i,d in enumerate(days)}
    for (d,c),rows in panel.items():
        if d not in ix:continue
        all_y[d][c]=median(y for _,y,_,_ in rows)
        for k in ('GVN','TKN'):
            ys=[y for a,y,_,_ in rows if a==k]
            if ys:dir_y[d,k][c]=median(ys)
    out=[]
    for e in events:
        c,k,m,t=[e[q] for q in ('code','direction','anchor','end')]; base=all_y[t][c]; orig=all_y[m][c]; dk=dir_y[t,k][c]
        future=days[ix[t]+1:ix[t]+4]; obs=[(d,all_y[d][c]) for d in future if c in all_y[d]]; dirs=[(d,dir_y[d,k][c]) for d in future if c in dir_y[d,k]]
        first=obs[0] if obs else None; fd=dirs[0] if dirs else None; v=(first[1]-base)*100 if first else None; dv=(fd[1]-dk)*100 if fd else None
        peers=[(all_y[first[0]][i]-all_y[t][i])*100 for i in all_y[first[0]].keys()&all_y[t].keys() if i!=c] if first else []
        med=median(peers) if len(peers)>=20 else None
        out.append(dict(cohort=e['cohort'],code=c,direction=k,start=e['start'],anchor=m,event=t,state=e['state'],market_state=e['market_state'],market_rel=sign(e['all_extra']),dir_rel=sign(e['dir_extra']),peer_rel=sign(e['peer_extra']),available=len(future),all_seen=len(obs),dir_seen=len(dirs),first_date=first[0] if first else '',first_bp=v,first_state=sign(v),any_up=any((y-base)*100>EPS for _,y in obs) if obs else None,max_rise=max((y-base)*100 for _,y in obs) if obs else None,above_anchor=any((y-orig)*100>EPS for _,y in obs) if obs else None,dir_date=fd[0] if fd else '',dir_bp=dv,dir_state=sign(dv),next_market_n=len(peers),next_market_med=med,next_relative=sign(v-med if med is not None else None)))
    return out

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit];assert len(nd)==5 and not set(nd)&set(days)
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    combined={**old,**new};meta=metadata(archive,files,combined);od=core(days);ndays=core(days+nd)
    entries=study(old,od,'old')+study(combined,ndays,'new');assert len(entries)==1221
    ev=evaluate(combined,entries,meta);assert len(ev)==235
    oe=[e for e in ev if e['cohort']=='old'];ne=[e for e in ev if e['cohort']=='new'];rows=follow(old,od,oe)+follow(combined,ndays,ne)
    # Complete originally truncated follow-up windows separately; never overwrite frozen rows.
    crossing=follow(combined,ndays,[e for e in oe if od.index(e['end'])>=len(od)-3])
    out.mkdir(parents=True,exist_ok=True)
    for name,rr in [('events_PRIVATE',ev),('follow_PRIVATE',rows),('crossing_PRIVATE',crossing)]:
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    print('PASS',len(entries),len(ev),len(rows),'crossing',len(crossing))
if __name__=='__main__':main()
