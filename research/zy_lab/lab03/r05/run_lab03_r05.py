"""R05: ex-ante risk-substitution pairs, frozen endpoint prices; no trade recommendation."""
import csv,sys,datetime as dt
from collections import Counter,defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r03'))
from run_lab03_r03 import load,read_new,attrs,durations,WINDOWS
JZ={'江苏','浙江','江苏省','浙江省'}
HASHES=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']

def evaluate(panel,days,attr,du):
    by=defaultdict(dict);days=sorted(d for d in days if dt.date.fromisoformat(d).weekday()<5);out=[]
    for (d,c),r in panel.items():by[d][c]=median(x[1] for x in r)
    for w,s,stress,last in WINDOWS:
        t=stress or last;hist=Counter(c for d in days[max(0,days.index(s)-20):days.index(s)] for c in by[d]);groups=defaultdict(list)
        for c,y in by[s].items():
            m={k:next(iter(v)) if len(v)==1 else 'UNKNOWN' for k,v in attr[s,c].items()};h=hist[c];m.update(c=c,y=y,dur=median(x[0] for x in du[s,c]),active='0' if h==0 else '1' if h==1 else '2-3' if h<=3 else '>=4')
            if m.get('rating') not in ('AAA','AA+') or any(m.get(k,'UNKNOWN')=='UNKNOWN' for k in ('province','market','kind','urban')):continue
            groups[tuple(m[k] for k in ('market','kind','urban'))].append(m)
        for rows in groups.values():
            rows.sort(key=lambda r:r['c'])
            for i,x in enumerate(rows):
                for z in rows[i+1:]:
                    dd=abs(x['dur']-z['dur']);p=x['province']==z['province'];r=x['rating']==z['rating'];k=None
                    if p and r and dd>=1:k='duration';a,b=sorted([x,z],key=lambda v:v['dur'])
                    elif p and not r and dd<=D('.25'):k='credit';a,b=sorted([x,z],key=lambda v:v['rating']=='AA+')
                    elif not p and r and dd<=D('.25') and ((x['province'] in JZ)!=(z['province'] in JZ)):k='region';a,b=sorted([x,z],key=lambda v:v['province'] in JZ)
                    elif p and r and dd<=D('.25') and {x['active'],z['active']} & {'>=4'} and ((x['active'] in ('0','1'))!=(z['active'] in ('0','1'))):k='visibility';a,b=sorted([x,z],key=lambda v:v['active'] in ('0','1'))
                    if not k:continue
                    seen_a=a['c'] in by[t];seen_b=b['c'] in by[t];la=(by[t][a['c']]-a['y'])*100*a['dur'] if seen_a else None;lb=(by[t][b['c']]-b['y'])*100*b['dur'] if seen_b else None
                    out.append(dict(window=w,start=s,end=t,kind=k,a=a['c'],b=b['c'],a_y=a['y'],b_y=b['y'],a_dur=a['dur'],b_dur=b['dur'],same_active=a['active']==b['active'],yield_gap=(b['y']-a['y'])*100,a_loss=la,b_loss=lb,loss_gap=lb-la if seen_a and seen_b else None))
    return out

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit];assert [a[2] for a in audit]==HASHES and len(nd)==5 and not set(nd)&set(days)
    panel={**old,**new};a=attrs(archive,files);du=durations(archive,files);assert len(panel)==34101 and sum(map(len,panel.values()))==46276 and set(panel)==set(a)==set(du)
    rows=evaluate(panel,days+nd,a,du);out.mkdir(parents=True,exist_ok=True)
    with (out/'pairs_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS candidate pairs',len(rows))
if __name__=='__main__':main()
