"""LAB03-R01: observable composition, frozen pools and price pairs; no volume inference."""
import csv, datetime as dt, hashlib, io, re, sys, zipfile
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'data_extension'/'v20261211'))
from check_increment import load, read_new
DIMS=('rating','tenor','province','kind','market','urban','active')
COLS=('主体评级','省份','债券类型','所属交易市场','是否城投')
MISSING={'','--','None','nan','N/A','NA','NULL','null'}
WINDOWS=[('W1','2026-10-27','2026-11-02','2026-11-06'),('W2','2026-11-06','2026-11-16','2026-11-20'),('W3','2026-11-20','2026-11-27','2026-12-04'),('NEW','2026-12-04',None,'2026-12-11')]
def attrs(archive,files):
    a=defaultdict(lambda:defaultdict(set)); n=0
    def ingest(day,rows):
        nonlocal n
        for r in rows:
            c=r['债券代码'];term=r['剩余期限']
            try:
                y=D(r['成交价']);dur=D(r['估值修正久期（中债）'])
                if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or not c or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
                t=D(term[:-1])/(D('365.25') if term.endswith('D') else 1)
            except (ValueError,TypeError,ArithmeticError):continue
            n+=1;v=a[day,c]
            for k,col in zip(('rating','province','kind','market','urban'),COLS):
                x=r[col].strip()
                if x not in MISSING:v[k].add(x)
            v['tenor'].add('<=1' if t<=1 else '1-3' if t<=3 else '3-5' if t<=5 else '>5')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',name)
            if m:ingest(m[1],csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
    for f in files:
        b=Path(f).read_bytes()
        try:s=b.decode('utf-8-sig')
        except UnicodeDecodeError:s=b.decode('gb18030')
        ingest(re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0],csv.DictReader(io.StringIO(s)))
    assert n==46276
    return a

def study(panel,days,rawattr):
    days=[d for d in sorted(days) if dt.date.fromisoformat(d).weekday()<5]; by=defaultdict(dict)
    for (d,c),r in panel.items():by[d][c]=r
    meta={}; quality=Counter();active={};y={}
    for i,d in enumerate(days):
        hist=Counter(c for t in days[max(0,i-20):i] for c in by[t])
        for c,r in by[d].items():
            h=hist[c];active[d,c]='0' if h==0 else '1' if h==1 else '2-3' if h<=3 else '>=4';y[d,c]=median(z[1] for z in r)
            v=rawattr[d,c];meta[d,c]={k:next(iter(v[k])) if len(v[k])==1 else 'UNKNOWN' for k in DIMS[:-1]};meta[d,c]['active']=active[d,c]
            if d>='2026-10-08':
                co='old' if d<='2026-12-04' else 'new'
                for k in DIMS[:-1]:quality[co,k,'known' if len(v[k])==1 else 'missing' if not v[k] else 'conflict']+=1
    dynamic=[]; fixed=[]; endpoints=[];periods=[]
    for w,ref,stress,last in WINDOWS:
        spans=[('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]
        for stage,s,t in spans:
            ds=[d for d in days if s<d<=t];first={};cc=Counter();bc=Counter()
            for d in ds:
                for c,r in by[d].items():
                    first.setdefault(c,d);cc[c]+=len(r);bc.update(z[2] for z in r if z[2])
            periods.append(dict(window=w,stage=stage,start=s,end=t,days=len(ds),records=sum(cc.values()),bond_days=sum(len(by[d]) for d in ds),codes=len(first),new20=sum(active[d,c]=='0' for c,d in first.items()),repeat20=sum(active[d,c]!='0' for c,d in first.items()),top5_records=sum(v for _,v in cc.most_common(5)),top_broker_records=max(bc.values(),default=0)))
            for dim in DIMS:
                groups=defaultdict(set)
                for c,d in first.items():groups[meta[d,c][dim]].add(c)
                for g,ids in sorted(groups.items()):
                    b=Counter(z[2] for d in ds for c in ids&by[d].keys() for z in by[d][c] if z[2])
                    dynamic.append(dict(window=w,stage=stage,dim=dim,group=g,codes=len(ids),records=sum(cc[c] for c in ids),bond_days=sum(len(ids&by[d].keys()) for d in ds),top5_records=sum(sorted((cc[c] for c in ids),reverse=True)[:5]),top_broker_records=max(b.values(),default=0)))
            seen=set(first)&by[s].keys()
            for dim in ('all',)+DIMS:
                groups=defaultdict(set)
                for c in by[s]:groups['ALL' if dim=='all' else meta[s,c][dim]].add(c)
                for g,ids in sorted(groups.items()):
                    got=ids&seen; vals=[(y[first[c],c]-y[s,c])*100 for c in got]
                    fixed.append(dict(window=w,stage=stage,dim=dim,group=g,pool=len(ids),seen=len(got),unknown=len(ids-got),up=sum(v>D('.5') for v in vals),flat=sum(abs(v)<=D('.5') for v in vals),down=sum(v< -D('.5') for v in vals),median_bp=median(vals) if vals else ''))
                    for end in sorted({ds[0],t}):
                        got=ids&by[end].keys();vals=[(y[end,c]-y[s,c])*100 for c in got]
                        endpoints.append(dict(window=w,stage=stage,dim=dim,group=g,start=s,end=end,pool=len(ids),matched=len(got),up=sum(v>D('.5') for v in vals),flat=sum(abs(v)<=D('.5') for v in vals),down=sum(v< -D('.5') for v in vals),median_bp=median(vals) if vals else ''))
    return dict(periods=periods,dynamic=dynamic,fixed=fixed,endpoints=endpoints,quality=[dict(cohort=c,dim=d,status=s,n=n) for (c,d,s),n in sorted(quality.items())])

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit];assert len(nd)==5 and not set(nd)&set(days)
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    a=attrs(archive,files);panel={**old,**new};assert sum(map(len,panel.values()))==46276 and len(panel)==34101 and set(a)==set(panel)
    r=study(panel,days+nd,a);out.mkdir(parents=True,exist_ok=True)
    for name,rows in r.items():
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS',[(k,len(v)) for k,v in r.items()])
if __name__=='__main__':main()
