"""LAB06 R04: reconstruct prior cohorts and examine first observable adverse changes.
Usage: python run_lab06_r04.py ARCHIVE NEW_CSV1 ... NEW_CSV5
Aggregate output only. No issuer identity or trading inference.
"""
import sys,zipfile,io,re,hashlib,csv,datetime as dt
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as D
from statistics import median
import pandas as pd
import numpy as np
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
archive,*files=sys.argv[1:];texts=[]
with zipfile.ZipFile(archive) as z:
    m=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'));root=m.split('/05_archive/')[0]+'/';manifest={r['relative_path']:r for r in csv.DictReader(io.StringIO(z.read(m).decode('utf-8-sig')))};names=[n for n in z.namelist() if re.search(r'/02_data/raw_snapshot/[^/]+\.csv$',n)];assert len(names)==63
    for n in sorted(names):
        b=z.read(n);r=manifest[n[len(root):]];assert len(b)==int(r['size_bytes']) and hashlib.sha256(b).hexdigest()==r['sha256'];texts.append((re.search(r'\d{4}-\d{2}-\d{2}',n)[0],b.decode('utf-8-sig')))
assert len(files)==5
for f,h in zip(sorted(files),H):
    b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    texts.append((re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0],s))
fields=['rating','market','kind','urban','province','mat'];cols=dict(zip(fields,['主体评级','所属交易市场','债券类型','是否城投','省份','到期日']));na={'','--','None','nan','N/A','NA','NULL','null'};days=sorted(d for d,s in texts if dt.date.fromisoformat(d).weekday()<5);ix={d:i for i,d in enumerate(days)};cut='2026-12-04';eps=D('.5')
p=defaultdict(list);n=0
for day,s in texts:
    for r in csv.DictReader(io.StringIO(s)):
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        n+=1
        if day not in ix:continue
        try:v=D(r['中债估值']);gg=D(r['成交-中债(BP)']);v=v if v.is_finite() and gg.is_finite() and v>0 and abs((y-v)*100-gg)<=D('.011') else None
        except (ValueError,ArithmeticError,TypeError):v=None
        p[day,c].append((y,u,r['方向'],v,*[r[cols[k]].strip() for k in fields[:-1]],mat,r['更新时间']))
assert n==46276
def uniq(v):
    s=set(v)-na;return next(iter(s)) if len(s)==1 else 'UNKNOWN'
def band(u):return 0 if u<=1 else 1 if u<=3 else 2 if u<=5 else 3
by=defaultdict(dict);du={};meta={};matlast={};gvn=defaultdict(dict);vg={}
for (d,c),rs in p.items():
    by[d][c]=median(r[0] for r in rs);du[d,c]=median(r[1] for r in rs);meta[d,c]=tuple(uniq(r[j] for r in rs) for j in range(4,10));matlast[d,c]=max(rs,key=lambda r:r[10])[9];q=[r[0] for r in rs if r[2]=='GVN'];v=[r for r in rs if r[3] is not None]
    if q:gvn[c][d]=median(q)
    if v:vg[d,c]=(median(r[0] for r in v)-median(r[3] for r in v))*100
x=pd.concat([pd.read_csv(io.StringIO(s),dtype=str).assign(day=d) for d,s in texts],ignore_index=True).rename(columns={**{v:k for k,v in cols.items()},'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','方向':'direction','中债估值':'val','成交-中债(BP)':'reported','更新时间':'time'});assert len(x)==61561
for k in ['y','dur','val','reported']:x[k]=pd.to_numeric(x[k],errors='coerce')
x['mat']=pd.to_datetime(x.mat,format='mixed',errors='coerce').dt.strftime('%Y-%m-%d');x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&x.mat.gt(x.day)&x.code.notna()].copy();assert (len(x),len(x[['day','code']].drop_duplicates()))==(46276,34101);x=x[x.day.isin(days)].copy()
for k in fields:x[k]=x[k].fillna('').str.strip().replace(list(na),pd.NA)
g=x.groupby(['day','code']);a=g[['y','dur']].median().join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-np.inf,1,3,5,np.inf],labels=[0,1,2,3]).astype(int);wide=a.y.unstack().reindex(days);gm=x[x.direction.eq('GVN')].groupby(['day','code']).y.median();q=x[x.val.gt(0)&((x.y-x.val)*100-x.reported).abs().le(.011+1e-10)].groupby(['day','code'])[['y','val']].median();pv=((q.y-q.val)*100).round(10)
assert set(a.index)==set(p) and set(pv.index)==set(vg) and all(abs(float(v)-pv.loc[k])<1e-8 for k,v in vg.items())
for k,y,u,*m in a[['y','dur',*fields,'db']].itertuples():assert abs(float(by[k[0]][k[1]])-y)<1e-8 and abs(float(du[k])-u)<1e-8 and tuple(m[:-1])==meta[k] and m[-1]==band(du[k])
assert len(gm)==sum(len(v) for v in gvn.values()) and all(abs(float(v)-gm.loc[d,c])<1e-8 for c,b in gvn.items() for d,v in b.items())
# Prior LAB02: all old GVN stops, no new selection based on future.
G=[]
for c,b in gvn.items():
    obs=sorted(d for d in b if '2026-10-08'<=d<=cut)
    for s,m,t in zip(obs,obs[1:],obs[2:]):
        if ix[m]-ix[s]<=3 and (b[m]-b[s])*100>eps and ix[t]-ix[m]<=3 and (b[t]-b[m])*100<=eps:G.append((c,t,D(1),'UNKNOWN'))
assert len(G)==40
G2=[]
for c,b in gm.reset_index().groupby('code'):
    z=b[b.day.between('2026-10-08',cut)].sort_values('day');d=z.day.map(ix);v=(z.y.diff()*100).round(10);hit=d.diff().le(3)&d.diff().shift().le(3)&v.shift().gt(.5)&v.le(.5);G2.extend((c,t) for t in z.loc[hit,'day'])
assert {(c,t) for c,t,u,mat in G}==set(G2)
# Prior LAB04: reproduce 405 fixed events and 148 first stops.
R=[];E=0
for w,rs,re_,ss,se in [('W1','2026-10-20','2026-10-27','2026-10-30','2026-11-02'),('W2','2026-11-03','2026-11-06','2026-11-16','2026-11-16'),('W3','2026-11-17','2026-11-20','2026-11-26','2026-11-27')]:
    ref=defaultdict(list)
    for d in days:
        if rs<=d<=re_:
            for c in by[d]:ref[c].append(d)
    for c,ds in ref.items():
        y=median(by[d][c] for d in ds);u=median(du[d,c] for d in ds);mat=matlast[ds[-1],c]
        if mat<=ss:continue
        t=next((d for d in days if ss<=d<=se and d<mat and c in by[d] and (by[d][c]-y)*100*u>=D('9.999999')),None)
        if not t:continue
        E+=1;obs=[t]+[d for d in days[ix[t]+1:ix[t]+6] if d<=cut and d<mat and c in by[d]];stop=next((b for a1,b in zip(obs,obs[1:]) if (by[b][c]-by[a1][c])*100*u<=eps),None);v=(wide.loc[obs,c].diff()*100*float(u)).round(10);q=v[v.le(.5)];assert stop==(q.index[0] if len(q) else None)
        if stop:R.append((c,stop,u,mat))
assert E==405 and len(R)==148
# Prior LAB05: strict peer/historical/valuation high intersection, rebuild all target endpoints.
P=[];HH=[];N=0;HIST=0;hcfields=[0,1,2,3,5]
for i,t in enumerate(days):
    if not '2026-10-08'<t<=cut:continue
    for gap in (1,2,3):
        s=days[i-gap]
        if s<'2026-10-08':continue
        ch={c:(by[t][c]-by[s][c])*100 for c in by[t].keys()&by[s].keys()};dv=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();b=a.loc[s].loc[dv.index];codes=b.index.to_numpy();arr=b[fields[:4]+['db']].to_numpy();dur=b.dur.to_numpy();pos={c:j for j,c in enumerate(codes)};targets=set(ch)-set().union(*(by[d].keys() for d in days[i-gap+1:i]))
        for c in targets:
            N+=1;h=[d for d in days[max(0,i-10):i] if c in by[d]];m=tuple(meta[t,c][k] for k in hcfields);ok=len(h)>=2 and 'UNKNOWN' not in m and all(tuple(meta[d,c][k] for k in hcfields)==m for d in h);hc=(by[t][c]-max(by[d][c] for d in h))*100 if ok else None
            if hc is not None and hc>=5:HH.append((c,t,D(1),meta[t,c][-1]))
            v=meta[s,c][:4];ids={k for k in ch if k!=c and 'UNKNOWN' not in v and meta[s,k][:4]==v and band(du[s,k])==band(du[s,c]) and abs(du[s,k]-du[s,c])<=D('.25')};j=pos[c];mask=(arr==arr[j]).all(axis=1)&(arr[j]!='UNKNOWN').all()&(np.round(abs(dur-dur[j]),10)<=.25)&(codes!=c);assert ids==set(codes[mask]);pr=ch[c]-median(ch[k] for k in ids) if len(ids)>=3 else None
            if hc is not None and hc>=5 and vg.get((t,c),D('-Infinity'))>=5 and pr is not None and pr>=5:P.append((c,t,D(1),meta[t,c][-1]))
assert N==5103 and len(P)==5 and len(HH)==292
# Prior LAB03: all broad duration candidates with observed pressure-end prices, no future selection.
A=[]
for s,t in [('2026-10-27','2026-11-02'),('2026-11-06','2026-11-16'),('2026-11-20','2026-11-27')]:
    both=sorted(by[s].keys()&by[t].keys());groups=defaultdict(list)
    for c in both:
        m=meta[s,c][:5]
        if m[0] in ('AAA','AA+') and 'UNKNOWN' not in m:groups[m].append(c)
    for v in groups.values():
        for j,c in enumerate(v):
            for k in v[j+1:]:
                aa,bb=sorted([c,k],key=lambda b:du[s,b]);u1,u2=du[s,aa],du[s,bb]
                if u2-u1<1:continue
                y1,y2=by[s][aa],by[s][bb];l1=(by[t][aa]-y1)*100*u1;l2=(by[t][bb]-y2)*100*u2;assert y2>y1 and l2>l1;A.append((s,t,aa,bb,y1,y2,u1,u2,l2-l1))
assert len(A)==25 and Counter(t for s,t,*_ in A)=={'2026-11-02':19,'2026-11-16':2,'2026-11-27':4}
assert abs(float(median(z[-1] for z in A))-22.5886)<1e-4
print('PASS hashes, daily fields, frozen cohort counts G/R/P/H/A',len(G),len(R),len(P),len(HH),len(A),flush=True)
# Compare first adverse observed path to synchronized market; do not interpret as prior warning.
def path(co,scale,cutoff,window):
    result=[]
    for c,t,u,mat in co:
        ds=[d for d in days[ix[t]+1:ix[t]+1+window] if d<=cutoff and (mat=='UNKNOWN' or d<mat)];base=by[t][c];obs=[(d,(by[d][c]-base)*100*u) for d in ds if c in by[d]];q=((wide.loc[ds,c].dropna()-float(base))*100*float(u)).round(10);assert list(q.index)==[d for d,v in obs] and all(abs(float(v)-q[d])<1e-8 for d,v in obs);hit=next(((d,v) for d,v in obs if v>scale),None);assert (hit[0] if hit else '')==(q[q.gt(float(scale))].index[0] if q.gt(float(scale)).any() else '')
        market=relative='unknown'
        if hit:
            d,v=hit;other=[(by[d][k]-by[t][k])*100 for k in by[d].keys()&by[t].keys() if k!=c];n=len(other);m=median(other) if n>=20 else None;market='unknown' if m is None else 'pressure' if 3*sum(z>eps for z in other)>=2*n else 'repair' if 3*sum(z< -eps for z in other)>=2*n else 'other';relative='unknown' if m is None else 'worse' if v/u-m>eps else 'better' if v/u-m< -eps else 'near';v2=((wide.loc[d]-wide.loc[t])*100).round(10).dropna().drop(c);assert len(v2)==n and (m is None or abs(float(m)-v2.median())<1e-8)
        result.append((len(ds),len(obs),hit is not None,market,relative,obs[-1][1] if obs else None, bool(hit and obs[0][0]==hit[0])))
    return result
for name,co,w in [('GVN',G,3),('repair',R,5),('triple',P,5),('history',HH,5)]:
    for end in [cut,'2026-12-11']:
        out=path(co,eps,end,w);h=[r for r in out if r[2]];print(name,end,'n',len(out),'seen',sum(r[1]>0 for r in out),'first-adverse',len(h),'at-first',sum(r[6] for r in h),'market',dict(Counter(r[3] for r in h)),'relative',dict(Counter(r[4] for r in h)),'last down/flat/up',sum(r[5] is not None and r[5]<-eps for r in out),sum(r[5] is not None and abs(r[5])<=eps for r in out),sum(r[5] is not None and r[5]>eps for r in out),flush=True)
# Same frozen duration-pair members and baseline duration; joint observations only.
for end in [cut,'2026-12-11']:
    res=[]
    for s,t,c,k,y1,y2,u1,u2,initial in A:
        ds=[d for d in days[ix[t]+1:ix[t]+6] if d<=end];obs=[(d,(by[d][k]-y2)*100*u2-(by[d][c]-y1)*100*u1) for d in ds if c in by[d] and k in by[d]];q=((wide.loc[ds,k]-float(y2))*100*float(u2)-(wide.loc[ds,c]-float(y1))*100*float(u1)).round(10).dropna();assert list(q.index)==[d for d,v in obs] and all(abs(float(v)-q[d])<1e-8 for d,v in obs);res.append((len(obs),obs[-1][1]-initial if obs else None,any(v<=0 for d,v in obs) if obs else None,any(v>initial+eps for d,v in obs) if obs else None))
        if obs:print('duration anonymous',end,'pressure_end',t,'joint_days',len(obs),'initial_gap',initial,'last_date',obs[-1][0],'last_gap',obs[-1][1],flush=True)
    print('duration',end,'joint seen',sum(r[0]>0 for r in res),'last gap narrower/near/wider',sum(r[1] is not None and r[1]<-eps for r in res),sum(r[1] is not None and abs(r[1])<=eps for r in res),sum(r[1] is not None and r[1]>eps for r in res),'ever reverse',sum(r[2] is True for r in res),'ever wider',sum(r[3] is True for r in res),flush=True)
print('PASS follow-up path and synchronized market medians; aggregate-only output')
