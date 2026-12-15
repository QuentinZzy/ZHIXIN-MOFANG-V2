"""LAB05 R01: exact-endpoint leave-one-bond-out market residual; private output only."""
import csv,io,sys,re,zipfile,hashlib,datetime as dt
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as D
from statistics import median
import pandas as pd
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
archive,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);texts=[]
with zipfile.ZipFile(archive) as z:
    m=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'));root=m.split('/05_archive/')[0]+'/';manifest={r['relative_path']:r for r in csv.DictReader(io.StringIO(z.read(m).decode('utf-8-sig')))}
    names=[n for n in z.namelist() if re.search(r'/02_data/raw_snapshot/[^/]+\.csv$',n)];assert len(names)==63
    for n in sorted(names):
        b=z.read(n);r=manifest[n[len(root):]];assert len(b)==int(r['size_bytes']) and hashlib.sha256(b).hexdigest()==r['sha256'];texts.append((re.search(r'\d{4}-\d{2}-\d{2}',n)[0],b.decode('utf-8-sig')))
assert len(files)==5
for f,h in zip(sorted(files),H):
    b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    texts.append((re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0],s))
days=sorted(d for d,_ in texts if dt.date.fromisoformat(d).weekday()<5);panel=defaultdict(list);raw=valid=0
for day,s in texts:
    for r in csv.DictReader(io.StringIO(s)):
        raw+=1
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        valid+=1
        if day in days:panel[day,c].append((y,r['经纪商'].strip()))
assert (raw,valid)==(61561,46276)
by=defaultdict(dict);source={}
for (d,c),r in panel.items():by[d][c]=median(x[0] for x in r);source[d,c]={x[1] for x in r if x[1]}
# Independent raw-data aggregation.
x=pd.concat([pd.read_csv(io.StringIO(s),dtype=str).assign(day=d) for d,s in texts],ignore_index=True).rename(columns={'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','到期日':'mat','剩余期限':'term','经纪商':'broker'})
for k in ['y','dur']:x[k]=pd.to_numeric(x[k],errors='coerce')
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.mat,format='mixed',errors='coerce').gt(pd.to_datetime(x.day))&x.code.notna()].copy();assert (len(x),len(x[['day','code']].drop_duplicates()))==(46276,34101)
x=x[x.day.isin(days)];g=x.groupby(['day','code']);wide=g.y.median().unstack('code').reindex(days);src=g.broker.agg(lambda s:{v.strip() for v in s.dropna() if v.strip()}).to_dict();assert set(src)==set(panel) and all(src[k]==source[k] and abs(wide.loc[k[0],k[1]]-float(by[k[0]][k[1]]))<1e-8 for k in src)
rows=[];daily=[];eps=D('.5');first='2026-10-08'
for i,t in enumerate(days):
    if t<=first:continue
    co='old' if t<='2026-12-04' else 'increment';p=days[i-1];prior=by[p];now=by[t];common=prior.keys()&now.keys();daily.append(dict(cohort=co,day=t,prior=len(prior),current=len(now),matched=len(common),prior_missing=len(prior)-len(common),current_unmatched=len(now)-len(common)))
    assert len(common)==int((wide.loc[p].notna()&wide.loc[t].notna()).sum())
    for gap in range(1,4):
        s=days[i-gap]
        if s<first:continue
        matched=by[s].keys()&now.keys();changes={c:(now[c]-by[s][c])*100 for c in matched};pv=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();assert set(pv.index)==set(changes)
        targets=matched-set().union(*(by[d].keys() for d in days[i-gap+1:i]))
        check=set(pv.index)-set(wide.loc[days[i-gap+1:i]].dropna(axis=1,how='all').columns) if gap>1 else set(pv.index);assert targets==check
        for c in sorted(targets):
            others=[v for k,v in changes.items() if k!=c];n=len(others);m=median(others) if n>=20 else None;market='unknown' if m is None else 'up' if sum(v>eps for v in others)*3>=2*n else 'down' if sum(v< -eps for v in others)*3>=2*n else 'other';res=changes[c]-m if m is not None else None
            q=pv.drop(c);m2=q.median() if len(q)>=20 else None;market2='unknown' if m2 is None else 'up' if q.gt(.5).sum()*3>=2*len(q) else 'down' if q.lt(-.5).sum()*3>=2*len(q) else 'other';assert n==len(q) and market==market2 and abs(float(changes[c])-pv[c])<1e-8 and ((m is None and m2 is None) or abs(float(m)-m2)<1e-8)
            rows.append(dict(cohort=co,start=s,end=t,code=c,gap=gap,dy=changes[c],n=n,median=m,residual=res,market=market,common_source=bool(source[s,c]&source[t,c])))
assert len({(r['end'],r['code']) for r in rows})==len(rows)
out.mkdir(parents=True,exist_ok=True)
for name,r in [('daily',daily),('pairs_PRIVATE',rows)]:
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
print('PASS 68 hashes, 61561 raw, 46276 valid, 34101 bond-days;',len(daily),'daily transitions;',len(rows),'unique target endpoints checked')
for co in ['old','increment']:
    d=[r for r in daily if r['cohort']==co];print(co,'daily',len(d),{k:sum(r[k] for r in d) for k in ['prior','current','matched','prior_missing','current_unmatched']})
    for gap in [1,2,3]:
        a=[r for r in rows if r['cohort']==co and r['gap']==gap];v=[r for r in a if r['residual'] is not None];print(co,gap,'n',len(a),'ref',len(v),'market',Counter(r['market'] for r in v),'common_source',sum(r['common_source'] for r in v),'residual thresholds',[(k,sum(r['residual']<=-k for r in v),sum(r['residual']>=k for r in v)) for k in [3,5,10]])
