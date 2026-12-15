"""LAB06 R01: adjacent observed changes and fixed reference pools; aggregate output only."""
import sys,zipfile,io,re,hashlib,datetime as dt,csv
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as D
from statistics import median
import pandas as pd
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
archive,*files=sys.argv[1:];texts=[]
with zipfile.ZipFile(archive) as z:
    m=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'));root=m.split('/05_archive/')[0]+'/';manifest=pd.read_csv(io.BytesIO(z.read(m))).set_index('relative_path');names=[n for n in z.namelist() if re.search(r'/02_data/raw_snapshot/[^/]+\.csv$',n)];assert len(names)==63
    for n in sorted(names):
        b=z.read(n);r=manifest.loc[n[len(root):]];assert len(b)==r.size_bytes and hashlib.sha256(b).hexdigest()==r.sha256;texts.append((re.search(r'\d{4}-\d{2}-\d{2}',n)[0],b.decode('utf-8-sig')))
assert len(files)==5
for f,h in zip(sorted(files),H):
    b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    texts.append((re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0],s))
days=sorted(d for d,s in texts if dt.date.fromisoformat(d).weekday()<5);ix={d:i for i,d in enumerate(days)};cols={'rating':'主体评级','market':'所属交易市场','kind':'债券类型','urban':'是否城投','province':'省份'};fields=list(cols);na={'','--','None','nan','N/A','NA','NULL','null'}
raw=defaultdict(list);n=valid=0
for d,s in texts:
    for r in csv.DictReader(io.StringIO(s)):
        n+=1
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=d:continue
        except (ValueError,ArithmeticError,TypeError):continue
        valid+=1
        if d in ix:raw[d,c].append((y,u,mat,r['更新时间'],*[r[k].strip() for k in cols.values()]))
assert (n,valid)==(61561,46276)
def uniq(v):
    s=set(v)-na;return next(iter(s)) if len(s)==1 else 'UNKNOWN'
def band(u):return '<=1' if u<=1 else '1-3' if u<=3 else '3-5' if u<=5 else '>5'
by=defaultdict(dict)
for (d,c),r in raw.items():
    u=median(v[1] for v in r);by[d][c]=(median(v[0] for v in r),u,max(r,key=lambda v:v[3])[2],*[uniq(v[j] for v in r) for j in range(4,9)],band(u))
x=pd.concat([pd.read_csv(io.StringIO(s),dtype=str).assign(day=d) for d,s in texts],ignore_index=True).rename(columns={**{v:k for k,v in cols.items()},'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'mat','更新时间':'time'})
for k in ['y','dur']:x[k]=pd.to_numeric(x[k],errors='coerce')
x['mat']=pd.to_datetime(x.mat,format='mixed',errors='coerce').dt.strftime('%Y-%m-%d');x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&x.mat.gt(x.day)&x.code.notna()].copy();assert (len(x),len(x[['day','code']].drop_duplicates()))==(46276,34101);x=x[x.day.isin(days)].copy()
for k in fields:x[k]=x[k].fillna('').str.strip().replace(list(na),pd.NA)
g=x.groupby(['day','code']);a=g[['y','dur']].median().join(x.sort_values('time',kind='stable').groupby(['day','code']).mat.last()).join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str);wide=a.y.unstack().reindex(days)
assert set(a.index)==set(raw)
for (d,c),y,u,mat,*attr in a[['y','dur','mat',*fields,'db']].itertuples():
    v=by[d][c];assert max(abs(float(v[0])-y),abs(float(v[1])-u))<1e-8 and tuple(v[2:])==(mat,*attr)
def state(v,k=3):
    if len(v)<k:return 'unknown'
    return 'up' if 3*sum(y>D('.5') for y in v)>=2*len(v) else 'down' if 3*sum(y<D('-.5') for y in v)>=2*len(v) else 'other'
def ps(v,k):
    return 'unknown' if len(v)<k else 'up' if 3*v.gt(.5).sum()>=2*len(v) else 'down' if 3*v.lt(-.5).sum()>=2*len(v) else 'other'
W=[('W1','2026-10-20','2026-10-23','2026-10-26','2026-11-02','2026-11-06'),('W2','2026-11-03','2026-11-06','2026-11-09','2026-11-16','2026-11-20'),('W3','2026-11-17','2026-11-20','2026-11-23','2026-11-27','2026-12-04')]
# Original Topic06 fixed reference pools, distinct from LAB04 event pools.
fixed={};fixrows=[]
for w,rs,re_,start,peak,end in W:
    ref=defaultdict(list)
    for d in days:
        if rs<=d<=re_:
            for c,v in by[d].items():ref[c].append(v)
    pool={c:(median(v[0] for v in q),median(v[1] for v in q),q[-1][2]) for c,q in ref.items() if q[-1][2]>start};fixed[w]=pool
    r=a.reset_index();r=r[r.day.between(rs,re_)];p=r.groupby('code')[['y','dur']].median().join(r.sort_values('day').drop_duplicates('code',keep='last').set_index('code').mat);p=p[p.mat.gt(start)];assert set(pool)==set(p.index)
    for c,(y,u,mat) in pool.items():assert max(abs(float(y)-p.loc[c,'y']),abs(float(u)-p.loc[c,'dur']))<1e-8 and mat==p.loc[c,'mat']
    for t in [d for d in days if start<=d<=end]:
        s=days[ix[t]-1];live={c for c,v in pool.items() if v[2]>t};seen=live&by[t].keys();match=seen&by[s].keys();loss=[(by[t][c][0]-pool[c][0])*100*pool[c][1] for c in seen];inc=[(by[t][c][0]-by[s][c][0])*100*pool[c][1] for c in match];v=((wide.loc[t,p.index]-p.y)*100*p.dur).round(10).loc[p.mat.gt(t)].dropna();q=((wide.loc[t,p.index]-wide.loc[s,p.index])*100*p.dur).round(10).loc[p.mat.gt(t)].dropna();assert set(v.index)==seen and set(q.index)==match and sum(z>=20 for z in loss)==v.ge(20-1e-9).sum() and sum(z>=20 for z in inc)==q.ge(20-1e-9).sum()
        fixrows.append((w,t,'pressure' if t<=peak else 'repair',len(live),len(seen),sum(z>=20 for z in loss),len(match),sum(z>D('.5') for z in inc),sum(z>=20 for z in inc),sum(z<0 for z in inc),float(median(inc)) if inc else None))
# All adjacent full-market transitions; strict same-endpoint peer sets excluding target.
rows=[];groups=[];targets=[]
for i,t in enumerate(days):
    if t<='2026-10-08':continue
    s=days[i-1];co='old' if t<='2026-12-04' else 'increment';ch={c:(by[t][c][0]-by[s][c][0])*100 for c in by[t].keys()&by[s].keys()};p=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();assert set(p.index)==set(ch) and all(abs(float(v)-p[c])<1e-8 for c,v in ch.items());market=state(list(ch.values()),20);assert market==ps(p,20);rows.append((co,t,len(by[s]),len(by[t]),len(ch),market,sum(v>D('.5') for v in ch.values()),sum(v<D('-.5') for v in ch.values()),float(median(ch.values()))))
    b=a.loc[s].loc[p.index];groupcols=['rating','market','kind','urban','db'];gg=defaultdict(list)
    for c in ch:
        v=by[s][c];key=(*v[3:7],v[-1]);
        if 'UNKNOWN' not in key:gg[key].append(c)
    for key,ids in gg.items():
        ids2=set(b.index[(b[groupcols]==list(key)).all(axis=1)]);assert set(ids)==ids2
        if len(ids)<5:continue
        v=[ch[c] for c in ids];st=state(v,5);assert st==ps(p.loc[ids],5);groups.append((co,t,market,st,len(ids),sum(z<D('-.5') for z in v),sum(z>D('.5') for z in v)))
    for c in ch:
        v=by[s][c];key=(*v[3:7],v[-1]);ids={k for k in gg.get(key,[]) if k!=c and abs(by[s][k][1]-v[1])<=D('.25')};mask=(b[groupcols]==list(key)).all(axis=1)&(b.dur.sub(float(v[1])).abs().round(10)<=.25)&(b.index!=c) if 'UNKNOWN' not in key else pd.Series(False,index=b.index);assert ids==set(b.index[mask]);peer=state([ch[k] for k in ids],3);assert peer==ps(p.loc[list(ids)],3);targets.append((co,t,market,peer,len(ids),'up' if ch[c]>D('.5') else 'down' if ch[c]<D('-.5') else 'flat'))
assert len(rows)==46 and len(targets)==2970
for co in ['old','increment']:
    r=[v for v in rows if v[0]==co];g=[v for v in groups if v[0]==co];q=[v for v in targets if v[0]==co];print(co,'market days',Counter(v[5] for v in r),'pool',*[sum(v[j] for v in r) for j in [2,3,4]],'groups',Counter((v[2],v[3]) for v in g),'group bonds',sum(v[4] for v in g));print('strict targets',Counter((v[2],v[3]) for v in q),'target direction in peer up',Counter(v[5] for v in q if v[3]=='up'),'peer-up while market not up',Counter(v[5] for v in q if v[3]=='up' and v[2]!='up'));print('market up daily',[(v[1],v[4],v[6],v[7],v[8]) for v in r if v[5]=='up']);print('market down daily',[(v[1],v[4],v[6],v[7],v[8]) for v in r if v[5]=='down']);print('up groups on nonup market',[(v[1],v[2],v[4],v[5],v[6]) for v in g if v[3]=='up' and v[2]!='up'])
print('fixed pools',[(w,len(p)) for w,p in fixed.items()]);print('fixed daily',*fixrows,sep='\n')
for w,*_ in W:
    for phase in ['pressure','repair']:
        r=[v for v in fixrows if v[0]==w and v[2]==phase];print(w,phase,'sum live/seen/hit/paired/up/20up/down',*[sum(v[j] for v in r) for j in range(3,10)])
print('PASS 68 hashes; independent raw panel, 46 transitions, 2970 peer sets, 30 fixed-pool days')
