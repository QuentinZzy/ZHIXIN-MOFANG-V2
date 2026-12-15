"""R03: frozen stabilization/recovery anchors, yield-gap decomposition and peer checks.
Usage: python run_lab04_r03.py ARCHIVE PRIVATE_OUTPUT NEW_CSV1 ... NEW_CSV5
"""
import sys,zipfile,io,re,hashlib,csv,datetime as dt
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as D
from statistics import median
import pandas as pd
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
W=[('W1','2026-10-20','2026-10-27','2026-10-30','2026-11-02'),('W2','2026-11-03','2026-11-06','2026-11-16','2026-11-16'),('W3','2026-11-17','2026-11-20','2026-11-26','2026-11-27')]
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
days=sorted(d for d,_ in texts if dt.date.fromisoformat(d).weekday()<5)
cols={'债券代码':'code','成交价':'y','中债估值':'val','估值修正久期（中债）':'dur','到期日':'mat','剩余期限':'term','更新时间':'time','方向':'direction','主体评级':'rating','所属交易市场':'market','是否城投':'urban'}
f=pd.concat([pd.read_csv(io.StringIO(s),dtype=str).assign(day=d) for d,s in texts],ignore_index=True).rename(columns=cols);assert len(f)==61561
for k in ['y','val','dur']:f[k]=pd.to_numeric(f[k],errors='coerce')
f['mat']=pd.to_datetime(f.mat,format='mixed',errors='coerce');f=f[f.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&f.y.gt(0)&f.dur.gt(0)&f.mat.gt(pd.to_datetime(f.day))&f.code.notna()].copy();assert len(f)==46276
f=f[f.day.isin(days)].copy();f['mat']=f.mat.dt.strftime('%Y-%m-%d');g=f.groupby(['day','code']);a=g.agg(y=('y','median'),dur=('dur','median')).join(f.sort_values('time',kind='stable').groupby(['day','code']).mat.last());wide=a.y.unstack('code').reindex(days)
fields=['rating','market','urban'];na={'','--','None','nan','N/A','NA','NULL','null'}
for k in fields:f[k]=f[k].fillna('').str.strip().replace(list(na),pd.NA)
g=f.groupby(['day','code']);a=a.join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str)
v=f[f.val.notna()&f.val.gt(0)].groupby(['day','code']).agg(vy=('y','median'),val=('val','median'));direc=f[f.direction.isin(['GVN','TKN'])].groupby(['day','code','direction']).y.median();
# Independently parse raw rows with Decimal, without pandas filters or medians.
p=defaultdict(list);valid=0
for day,s in texts:
    for r in csv.DictReader(io.StringIO(s)):
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        valid+=1
        try:vv=D(r['中债估值']);vv=vv if vv.is_finite() and vv>0 else None
        except (ValueError,ArithmeticError,TypeError):vv=None
        if day in days:p[day,c].append((y,u,mat,r['更新时间'],r['方向'],vv,*[r[k].strip() for k in ['主体评级','所属交易市场','是否城投']]))
assert valid==46276 and set(p)==set(a.index)
def band(u):return '<=1' if u<=1 else '1-3' if u<=3 else '3-5' if u<=5 else '>5'
def uniq(x):
    s=set(x)-na;return next(iter(s)) if len(s)==1 else 'UNKNOWN'
by=defaultdict(dict);meta={};vals={};dr={};daymap=defaultdict(dict)
for (d,c),r in p.items():
    y=median(x[0] for x in r);u=median(x[1] for x in r);mat=max(r,key=lambda x:x[3])[2];by[c][d]=(y,u,mat);daymap[d][c]=y;meta[d,c]=tuple(uniq(x[j] for x in r) for j in (6,7,8))+(band(u),);q=[x for x in r if x[5] is not None]
    if q:vals[d,c]=(median(x[0] for x in q),median(x[5] for x in q))
    for k in ['GVN','TKN']:
        q=[x[0] for x in r if x[4]==k]
        if q:dr[d,c,k]=median(q)
E=[];P={}
for w,rs,re_,ss,se in W:
    b=a.reset_index();b=b[b.day.between(rs,re_)];ref=b.groupby('code').agg(y=('y','median'),dur=('dur','median'));ref=ref.join(b.sort_values('day').drop_duplicates('code',keep='last').set_index('code').mat);ref=ref[ref.mat.gt(ss)];L=(wide.loc[ss:se,ref.index]-ref.y)*ref.dur*100;hits=L.stack();hits=hits[hits.ge(10-1e-6)].reset_index(name='loss').drop_duplicates('code')
    for d,c,l in hits.itertuples(index=False,name=None):P[w,c]=(d,ref.loc[c,'y'],ref.loc[c,'dur'],ref.loc[c,'mat'],l)
    for c,obs in by.items():
        refd=sorted(d for d in obs if rs<=d<=re_)
        if not refd or obs[refd[-1]][2]<=ss:continue
        y=median(obs[d][0] for d in refd);u=median(obs[d][1] for d in refd);mat=obs[refd[-1]][2];hit=next((d for d in sorted(obs) if ss<=d<=se and d<mat and (obs[d][0]-y)*u*100>=D('9.999999')),None)
        if hit:E.append((w,c,hit,y,u,mat,(obs[hit][0]-y)*u*100))
assert len(E)==len(P)==405 and Counter(e[0] for e in E)=={'W1':166,'W2':79,'W3':160}
assert all((d,mat)==(P[w,c][0],P[w,c][3]) and max(abs(float(y)-P[w,c][1]),abs(float(u)-P[w,c][2]),abs(float(l)-P[w,c][4]))<1e-8 for w,c,d,y,u,mat,l in E)
def close(x,y):return (x is None and y is None) or (x is not None and y is not None and abs(float(x)-float(y))<1e-8)
def classify(x):return 'unknown' if x is None else 'up' if x>D('.5') else 'down' if x<D('-.5') else 'flat'
rows=[]
for cohort,cut,h in [('old5','2026-12-04',5),('extended10','2026-12-11',10)]:
    for w,c,e,y,u,mat,l in E:
        if cohort=='extended10' and w!='W3':continue
        ds=[d for d in days if e<d<=cut][:h];obs=[e]+[d for d in ds if d in by[c] and d<mat];stop=next(((s,t) for s,t in zip(obs,obs[1:]) if (by[c][t][0]-by[c][s][0])*100*u<=D('.5')),None);below=next(((e,t) for t in obs[1:] if (by[c][t][0]-by[c][e][0])*100*u<D('-.5')),None)
        ss=wide.loc[[e]+[d for d in ds if d<mat],c].dropna();idx=list(ss.index);dy=(ss.diff()*100*float(u)).round(10);st=dy[dy.le(.5)].index;bl=((ss-ss.iloc[0])*100*float(u)).round(10);bt=bl[bl.lt(-.5)].index;assert stop==((idx[idx.index(st[0])-1],st[0]) if len(st) else None) and below==((e,bt[0]) if len(bt) else None)
        for anchor,pair in [('stop',stop),('below',below)]:
            if not pair:continue
            s,t=pair;delta=(by[c][t][0]-by[c][s][0])*100;assert close(delta,(wide.loc[t,c]-wide.loc[s,c])*100);key=meta[s,c];peers=[(daymap[t][i]-daymap[s][i])*100 for i in daymap[s].keys()&daymap[t].keys() if i!=c and 'UNKNOWN' not in key and meta[s,i]==key];pm=median(peers) if len(peers)>=3 else None
            pv=((wide.loc[t]-wide.loc[s])*100).dropna().drop(c);m=a.loc[s];ids=m.index[(m[fields+['db']]==list(key)).all(axis=1)] if 'UNKNOWN' not in key else [];pv=pv[pv.index.isin(ids)];assert len(peers)==len(pv) and close(pm,pv.median() if len(pv)>=3 else None)
            q=None;dv=None;gap=None
            if (s,c) in vals and (t,c) in vals:
                q=(vals[t,c][0]-vals[s,c][0])*100;dv=(vals[t,c][1]-vals[s,c][1])*100;gap=q-dv;assert close(q,(v.loc[t,c].vy-v.loc[s,c].vy)*100) and close(dv,(v.loc[t,c].val-v.loc[s,c].val)*100)
            row=dict(cohort=cohort,wave=w,code=c,event=e,anchor=anchor,start=s,end=t,dy=delta,loss_change=delta*u,paired_dy=q,valuation_change=dv,gap_change=gap,peer_n=len(peers),peer_med=pm,peer_rel=classify(delta-pm if pm is not None else None))
            for k in ['GVN','TKN']:
                dd=(dr[t,c,k]-dr[s,c,k])*100 if (s,c,k) in dr and (t,c,k) in dr else None;dp=(direc.loc[t,c,k]-direc.loc[s,c,k])*100 if (s,c,k) in direc.index and (t,c,k) in direc.index else None;assert close(dd,dp);row[k]=dd
            rows.append(row)
assert Counter((r['cohort'],r['anchor']) for r in rows)=={('old5','stop'):148,('old5','below'):132,('extended10','stop'):92,('extended10','below'):85}
out.mkdir(parents=True,exist_ok=True)
with (out/'anchors_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print('PASS 68 hashes, 405 events,',len(rows),'anchor rows; Decimal/pandas endpoint decomposition, direction and peer checks')
for co,an in sorted({(r['cohort'],r['anchor']) for r in rows}):
    z=[r for r in rows if (r['cohort'],r['anchor'])==(co,an)];print(co,an,len(z),'paired',sum(r['gap_change'] is not None for r in z),'dy',Counter(classify(r['paired_dy']) for r in z),'valuation',Counter(classify(r['valuation_change']) for r in z),'gap',Counter(classify(r['gap_change']) for r in z),'peer',Counter(r['peer_rel'] for r in z),'direction',[(k,Counter(classify(r[k]) for r in z)) for k in ['GVN','TKN']]);print('gap down and paired dy not down',sum(classify(r['gap_change'])=='down' and classify(r['paired_dy'])!='down' for r in z),'gap up and paired dy down',sum(classify(r['gap_change'])=='up' and classify(r['paired_dy'])=='down' for r in z))
