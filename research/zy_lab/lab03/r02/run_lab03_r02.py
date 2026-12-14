"""LAB03-R02: frozen rating cohorts and exact-endpoint conditional comparisons."""
import csv, datetime as dt, sys
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r01'))
from run_lab03_r01 import load, read_new, attrs, WINDOWS
LEVELS=[('rating',()),('tenor',('tenor',)),('market',('tenor','market')),('active',('tenor','market','active'))]
GRADES=('AAA','AA+')
EPS=D('.5')
def study(panel,days,rawattr):
    days=[d for d in sorted(days) if dt.date.fromisoformat(d).weekday()<5]; by=defaultdict(dict)
    for (d,c),r in panel.items():by[d][c]=median(z[1] for z in r)
    meta={}
    for i,d in enumerate(days):
        hist=Counter(c for t in days[max(0,i-20):i] for c in by[t])
        for c in by[d]:
            a=rawattr[d,c]; v={k:next(iter(a[k])) if len(a[k])==1 else 'UNKNOWN' for k in ('rating','tenor','market')}; h=hist[c];v['active']='0' if h==0 else '1' if h==1 else '2-3' if h<=3 else '>=4';meta[d,c]=v
    out=[]
    for w,ref,stress,last in WINDOWS:
        for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
            ds=[d for d in days if s<d<=t]; seen=set().union(*(set(by[d]) for d in ds))
            for level,fields in LEVELS:
                groups=defaultdict(lambda:defaultdict(set))
                for c in by[s]:
                    m=meta[s,c]; key=tuple(m[k] for k in fields)
                    if m['rating'] in GRADES and 'UNKNOWN' not in key:groups[key][m['rating']].add(c)
                for key,g in sorted(groups.items()):
                    for end in sorted({ds[0],t}):
                        row=dict(window=w,stage=stage,start=s,end=end,level=level,group='|'.join(key) or 'ALL')
                        for label,rating in zip(('aaa','aap'),GRADES):
                            ids=g[rating]; matched=ids&by[end].keys(); v=[(by[end][c]-by[s][c])*100 for c in matched]
                            values=dict(pool=len(ids),seen=len(ids&seen),matched=len(matched),up=sum(x>EPS for x in v),flat=sum(abs(x)<=EPS for x in v),down=sum(x< -EPS for x in v),median=median(v) if v else '',anchor_y=median(by[s][c] for c in matched) if v else '')
                            row.update({label+'_'+k:x for k,x in values.items()})
                        out.append(row)
    return out

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit]
    assert len(nd)==5 and not set(nd)&set(days)
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    panel={**old,**new};a=attrs(archive,files);assert len(panel)==34101 and sum(map(len,panel.values()))==46276 and set(a)==set(panel)
    rows=study(panel,days+nd,a);out.mkdir(parents=True,exist_ok=True)
    with (out/'strata.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS strata rows',len(rows))
if __name__=='__main__':main()
