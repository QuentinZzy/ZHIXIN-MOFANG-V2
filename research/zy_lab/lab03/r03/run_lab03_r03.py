"""R03: frozen supplied modified duration and first-order price-risk proxy."""
import csv, datetime as dt, io, re, sys, zipfile
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r01'))
from run_lab03_r01 import load, read_new, attrs, WINDOWS
EPS=D('.5')
def band(x):return '<=1' if x<=1 else '1-3' if x<=3 else '3-5' if x<=5 else '>5'
def durations(archive,files):
    data=defaultdict(list)
    def ingest(day,rows):
        for r in rows:
            c=r['债券代码'];term=r['剩余期限']
            try:
                y=D(r['成交价']);u=D(r['估值修正久期（中债）'])
                if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not u.is_finite() or y<=0 or u<=0 or not c or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
                t=D(term[:-1])/(D('365.25') if term.endswith('D') else 1)
            except (ValueError,TypeError,ArithmeticError):continue
            data[day,c].append((u,t))
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
            if m:ingest(m[1],csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
    for file in files:
        b=Path(file).read_bytes()
        try:s=b.decode('utf-8-sig')
        except UnicodeDecodeError:s=b.decode('gb18030')
        ingest(re.search(r'\d{4}-\d{2}-\d{2}',Path(file).name)[0],csv.DictReader(io.StringIO(s)))
    return data

def study(panel,days,rawattr,du):
    days=[d for d in sorted(days) if dt.date.fromisoformat(d).weekday()<5]; by=defaultdict(dict);meta={};quality=Counter(); pairs=[];groups=[]
    for (d,c),r in panel.items():by[d][c]=median(z[1] for z in r)
    for i,d in enumerate(days):
        hist=Counter(c for t in days[max(0,i-20):i] for c in by[t])
        for c in by[d]:
            v=rawattr[d,c];u=median(x[0] for x in du[d,c]);t=median(x[1] for x in du[d,c]);h=hist[c]
            a={k:next(iter(v[k])) if len(v[k])==1 else 'UNKNOWN' for k in ('rating','market','tenor')}
            a.update(dur=u,term=t,db=band(u),active='0' if h==0 else '1' if h==1 else '2-3' if h<=3 else '>=4');meta[d,c]=a
            if d>='2026-10-08':
                co='old' if d<='2026-12-04' else 'new'
                for k,flag in [('all',True),('band_diff',a['tenor']!=band(u)),('term_unknown',a['tenor']=='UNKNOWN'),('dur_above_term_025',u-t>D('.25')),('dur_range_gt025',max(x[0] for x in du[d,c])-min(x[0] for x in du[d,c])>D('.25'))]:quality[co,k]+=int(flag)
                quality[co,'cross:'+band(t)+':'+band(u)]+=1
    for w,ref,stress,last in WINDOWS:
        for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
            ds=[d for d in days if s<d<=t];seen=set().union(*(set(by[d]) for d in ds))
            for end in sorted({ds[0],t}):
                for c in sorted(by[s].keys()&by[end].keys()):
                    a=meta[s,c];v=(by[end][c]-by[s][c])*100;pairs.append(dict(window=w,stage=stage,start=s,end=end,code=c,**a,anchor_y=by[s][c],dy=v,loss=a['dur']*v))
                for level,fields in [('all',()),('rating',('rating',)),('market',('rating','market')),('active',('rating','market','active'))]:
                    g=defaultdict(set)
                    for c in by[s]:
                        a=meta[s,c];key=tuple(a[k] for k in fields)
                        if 'UNKNOWN' not in key:g[key+(a['db'],)].add(c)
                    for key,ids in sorted(g.items()):
                        match=ids&by[end].keys();vs=[(by[end][c]-by[s][c])*100 for c in match];ls=[meta[s,c]['dur']*(by[end][c]-by[s][c])*100 for c in match]
                        groups.append(dict(window=w,stage=stage,start=s,end=end,level=level,group='|'.join(key[:-1]) or 'ALL',db=key[-1],pool=len(ids),seen=len(ids&seen),matched=len(match),median_dy=median(vs) if vs else '',median_loss=median(ls) if ls else '',median_dur=median(meta[s,c]['dur'] for c in match) if match else ''))
    return dict(quality=[dict(cohort=c,metric=k,n=n) for (c,k),n in sorted(quality.items())],pairs_PRIVATE=pairs,groups=groups)

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit];assert len(nd)==5 and not set(nd)&set(days)
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    panel={**old,**new};a=attrs(archive,files);du=durations(archive,files);assert len(panel)==34101 and sum(map(len,du.values()))==46276 and set(panel)==set(a)==set(du)
    r=study(panel,days+nd,a,du);out.mkdir(parents=True,exist_ok=True)
    for name,rows in r.items():
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS',[(k,len(v)) for k,v in r.items()])
if __name__=='__main__':main()
