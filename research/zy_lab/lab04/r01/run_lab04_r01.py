"""LAB04-R01: rebuild Topic04 published aggregates and separate time extension.
Usage: python run_lab04_r01.py ARCHIVE PRIVATE_OUTPUT NEW_CSV1 ... NEW_CSV5
"""
import sys,zipfile,io,re,hashlib,csv,datetime as dt
from pathlib import Path
from collections import defaultdict
from decimal import Decimal as D
from statistics import median
import pandas as pd
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
W=[('W1','2026-10-20','2026-10-27','2026-10-30','2026-11-02'),('W2','2026-11-03','2026-11-06','2026-11-16','2026-11-16'),('W3','2026-11-17','2026-11-20','2026-11-26','2026-11-27')]
CUT='2026-12-04'; EPS=D('0.000001')
archive,out,*files=sys.argv[1:];out=Path(out).resolve();assert '/research/zy_lab' not in str(out)
texts=[]
with zipfile.ZipFile(archive) as z:
    manifest=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'));root=manifest.split('/05_archive/')[0]+'/'
    m={r['relative_path']:r for r in csv.DictReader(io.StringIO(z.read(manifest).decode('utf-8-sig')))};names=[n for n in z.namelist() if re.search(r'/02_data/raw_snapshot/[^/]+\.csv$',n)];assert len(names)==63
    for n in sorted(names):
        b=z.read(n);r=m[n[len(root):]];assert len(b)==int(r['size_bytes']) and hashlib.sha256(b).hexdigest()==r['sha256'];texts.append((re.search(r'\d{4}-\d{2}-\d{2}',n)[0],b.decode('utf-8-sig')))
assert len(files)==5
for f,h in zip(sorted(files),H):
    b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    texts.append((re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0],s))
days=sorted(d for d,_ in texts if dt.date.fromisoformat(d).weekday()<5);ix={d:i for i,d in enumerate(days)}
# Decimal reconstruction from CSV; latest reference record supplies maturity.
panel=defaultdict(list);raw=valid=0
for day,s in texts:
    for r in csv.DictReader(io.StringIO(s)):
        raw+=1
        try:
            c=r['债券代码'];y=D(r['成交价']);du=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not du.is_finite() or y<=0 or du<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        valid+=1
        if day in ix:panel[day,c].append((y,du,mat,r['方向'],r['更新时间']))
assert (raw,valid)==(61561,46276)
by=defaultdict(dict)
for (day,c),r in panel.items():by[c][day]=(median(v[0] for v in r),median(v[1] for v in r),max(r,key=lambda v:v[4])[2],any(v[3]=='TKN' for v in r))
def build(by,windows):
    ev=[];queue=[]
    for w,rs,re,ss,se in windows:
        pool=shock=0;group=[]
        for c,obs in by.items():
            ref=[d for d in sorted(obs) if rs<=d<=re]
            if not ref or obs[ref[-1]][2]<=ss:continue
            pool+=1;y0=median(obs[d][0] for d in ref);du=median(obs[d][1] for d in ref);mat=obs[ref[-1]][2]
            loss={d:(v[0]-y0)*100*du for d,v in obs.items() if d<mat};s=[d for d in sorted(loss) if ss<=d<=se];shock+=bool(s);hit=next((d for d in s if loss[d]>=10-EPS),None)
            if hit:group.append((w,c,hit,y0,du,mat,ref[-1],loss[hit],obs[hit][3],any(re<d<ss and v>=10-EPS for d,v in loss.items())))
        ev+=group;queue.append((w,pool,shock,len(group),sum(e[8] for e in group),sum(e[9] for e in group)))
    return sorted(ev),queue
E,Q=build(by,W);assert Q==[('W1',2295,269,166,106,2),('W2',2277,103,79,37,11),('W3',2425,217,160,88,12)] and len({e[1] for e in E})==383
# Separate pandas raw reconstruction of every event field and fixed horizon outcome.
f=pd.concat([pd.read_csv(io.StringIO(s),dtype=str).assign(day=d) for d,s in texts],ignore_index=True).rename(columns={'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','到期日':'mat','剩余期限':'term','更新时间':'time','方向':'direction'})
for k in ['y','dur']:f[k]=pd.to_numeric(f[k],errors='coerce')
f=f[f.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&f.y.gt(0)&f.dur.gt(0)&pd.to_datetime(f.mat,format='mixed',errors='coerce').gt(pd.to_datetime(f.day))&f.code.notna()].copy();assert len(f)==46276
f=f[f.day.isin(days)].copy();f['mat']=pd.to_datetime(f.mat,format='mixed').dt.strftime('%Y-%m-%d');f['tkn']=f.direction.eq('TKN');g=f.groupby(['day','code']);a=g.agg(y=('y','median'),dur=('dur','median'),tkn=('tkn','any')).join(f.sort_values('time',kind='stable').groupby(['day','code']).mat.last()).reset_index();wide=a.pivot(index='day',columns='code',values='y');pkeys={}
for w,rs,re,ss,se in W:
    b=a[a.day.between(rs,re)];ref=b.groupby('code').agg(y=('y','median'),dur=('dur','median'),last=('day','max'));ref=ref.join(b.sort_values('day').drop_duplicates('code',keep='last').set_index('code').mat);ref=ref[ref.mat.gt(ss)];L=(wide.loc[:,ref.index]-ref.y)*ref.dur*100
    L=L.where(pd.DataFrame({c:L.index<ref.loc[c,'mat'] for c in L.columns},index=L.index));hit=L.loc[ss:se].stack();hit=hit[hit.ge(10-float(EPS))].reset_index(name='loss').drop_duplicates('code');t=a.set_index(['day','code']).tkn
    for d,c,l in hit.itertuples(index=False,name=None):pkeys[w,c]=(d,ref.loc[c,'y'],ref.loc[c,'dur'],ref.loc[c,'mat'],ref.loc[c,'last'],l,bool(t[d,c]),bool(L.loc[(L.index>re)&(L.index<ss),c].ge(10-float(EPS)).any()))
assert len(pkeys)==len(E)
for w,c,d,y,u,mat,last,l,tk,early in E:
    p=pkeys[w,c];assert (d,mat,last,tk,early)==(p[0],p[3],p[4],p[6],p[7]) and max(abs(float(y)-p[1]),abs(float(u)-p[2]),abs(float(l)-p[5]))<1e-8
# Fixed outcomes, no administrative truncation counted as failure.
def outcomes(events,cut):
    rows=[]
    for w,c,d,y,u,mat,last,l,tk,early in events:
        for h in [5,10,20]:
            ds=[t for t in days if d<t<=cut][:h];complete=len(ds)==h;mature=complete and mat<=ds[-1];post=[(t,(by[c][t][0]-y)*100*u) for t in ds if t in by[c] and t<mat];v=post[-1][1] if post else None
            pp=(wide.loc[[t for t in ds if t<mat],c].dropna()-float(y))*100*float(u);assert list(pp.index)==[t for t,_ in post] and all(abs(float(q)-p)<1e-8 for (_,q),p in zip(post,pp))
            rows.append(dict(wave=w,code=c,event=d,h=h,complete=complete,mature=mature,n=len(post),latest=post[-1][0] if post else '',loss=v,positive=v<l-EPS if post else None,half=v<=l/2+EPS if post else None,eighty=v<=l/5+EPS if post else None,full=v<=EPS if post else None,endpoint=bool(post and ds and post[-1][0]==ds[-1]),ever_full=any(q<=EPS for _,q in post) if post else None))
    return rows
def summary(rows):
    for w in ['W1','W2','W3']:
        for h in [5,10,20]:
            r=[x for x in rows if x['wave']==w and x['h']==h];v=[x for x in r if x['complete'] and not x['mature'] and x['n']];print(w,h,'censored',sum(not x['complete'] for x in r),'mature',sum(x['mature'] for x in r),'seen',len(v),'positive/half/80/full/endpoint/ever_full',*[sum(x[k] for x in v) for k in ['positive','half','eighty','full','endpoint','ever_full']])
old=outcomes(E,CUT);ext=outcomes(E,days[-1]);print('PASS 405 event keys and all observed path values; queue',Q);print('OLD');summary(old);print('EXTENSION');summary(ext)
for w,expected in zip(['W1','W2','W3'],[(71,54,37,15,11,16),(32,25,7,1,0,6),(76,53,26,14,6,20)]):
    v=[x for x in old if x['wave']==w and x['h']==5 and x['complete'] and not x['mature'] and x['n']];assert (len(v),*[sum(x[k] for x in v) for k in ['positive','half','eighty','full','endpoint']])==expected
assert [x for x in old if x['h']==5]==[x for x in ext if x['h']==5]
out.mkdir(parents=True,exist_ok=True)
for name,rows in [('events_PRIVATE', [dict(zip(['wave','code','event','y0','dur','maturity','ref_last','loss','tkn','earlier_hit'],e)) for e in E]),('old_horizons_PRIVATE',old),('extended_horizons_PRIVATE',ext)]:
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
