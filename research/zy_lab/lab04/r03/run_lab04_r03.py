"""R03: frozen event-time response, valuation decomposition and peer comparisons."""
import csv,io,re,sys,zipfile,hashlib,datetime as dt
from pathlib import Path
from collections import defaultdict
from decimal import Decimal as D
from statistics import median
import pandas as pd
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
W=[('W1','2026-10-20','2026-10-27','2026-10-30','2026-11-02'),('W2','2026-11-03','2026-11-06','2026-11-16','2026-11-16'),('W3','2026-11-17','2026-11-20','2026-11-26','2026-11-27')]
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
cols={'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','到期日':'mat','剩余期限':'term','更新时间':'time','方向':'direction','中债估值':'val','主体评级':'rating','所属交易市场':'market','是否城投':'urban'}
raw=pd.concat([pd.read_csv(io.StringIO(s),dtype=str).assign(day=d) for d,s in texts],ignore_index=True).rename(columns=cols);assert len(raw)==61561
x=raw.copy()
for k in ['y','dur','val']:x[k]=pd.to_numeric(x[k],errors='coerce')
x['mat']=pd.to_datetime(x.mat,format='mixed',errors='coerce').dt.strftime('%Y-%m-%d');x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&x.mat.gt(x.day)&x.code.notna()].copy();assert (len(x),len(x[['day','code']].drop_duplicates()))==(46276,34101)
days=sorted(d for d,_ in texts if dt.date.fromisoformat(d).weekday()<5);x=x[x.day.isin(days)].copy();keys=['day','code'];g=x.groupby(keys);a=g.agg(y=('y','median'),dur=('dur','median')).join(x.sort_values('time',kind='stable').groupby(keys).mat.last());q=x[x.val.gt(0)].groupby(keys).agg(py=('y','median'),val=('val','median'));a=a.join(q);fields=['rating','market','urban'];x[fields]=x[fields].replace(['','--','None','nan','N/A','NA','NULL','null'],pd.NA);g=x.groupby(keys);a=a.join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str);wide=a.y.unstack('code');direction=x.groupby(keys+['direction']).y.median().to_dict()
# independent Decimal raw aggregation and event path reconstruction
p=defaultdict(list);valid=0
for day,s in texts:
    for r in csv.DictReader(io.StringIO(s)):
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or y<=0 or u<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        valid+=1
        if day not in days:continue
        try:v=D(r['中债估值']);v=v if v.is_finite() and v>0 else None
        except (ArithmeticError,ValueError):v=None
        p[day,c].append((y,u,mat,r['更新时间'],r['方向'],v))
assert valid==46276 and set(p)==set(a.index)
by=defaultdict(dict)
for (d,c),rs in p.items():
    y=median(r[0] for r in rs);u=median(r[1] for r in rs);mat=max(rs,key=lambda r:r[3])[2];v=[r for r in rs if r[5] is not None];b=a.loc[d,c];assert abs(float(y)-b.y)<1e-8 and abs(float(u)-b.dur)<1e-8 and mat==b.mat
    if v:assert abs(float(median(r[0] for r in v))-b.py)<1e-8 and abs(float(median(r[5] for r in v))-b.val)<1e-8
    else:assert pd.isna(b.val)
    for k in set(r[4] for r in rs):assert abs(float(median(r[0] for r in rs if r[4]==k))-direction[d,c,k])<1e-8
    by[c][d]=(y,u,mat)
E=[]
for w,rs,re_,ss,se in W:
    for c,obs in by.items():
        ref=[d for d in sorted(obs) if rs<=d<=re_]
        if not ref or obs[ref[-1]][2]<=ss:continue
        y0=median(obs[d][0] for d in ref);u=median(obs[d][1] for d in ref);mat=obs[ref[-1]][2];hit=next((d for d in sorted(obs) if ss<=d<=se and d<mat and (obs[d][0]-y0)*100*u>=D('9.999999')),None)
        if hit:E.append((w,c,hit,y0,u,mat))
assert [sum(e[0]==w for e in E) for w,*_ in W]==[166,79,160]
# Independent vectorized cohort check, including all keys and reference fields.
other={}
for w,rs,re_,ss,se in W:
    b=a.reset_index();b=b[b.day.between(rs,re_)];ref=b.groupby('code').agg(y=('y','median'),dur=('dur','median'));ref=ref.join(b.sort_values('day').drop_duplicates('code',keep='last').set_index('code').mat);ref=ref[ref.mat.gt(ss)];L=(wide.loc[ss:se,ref.index]-ref.y)*ref.dur*100
    for c in L.columns:
        hit=L[c][(L.index<ref.loc[c,'mat'])&L[c].ge(9.999999)]
        if len(hit):other[w,c]=(hit.index[0],ref.loc[c,'y'],ref.loc[c,'dur'],ref.loc[c,'mat'])
assert len(other)==len(E)
for w,c,e,y,u,mat in E:
    b=other[w,c];assert e==b[0] and mat==b[3] and abs(float(y)-b[1])<1e-8 and abs(float(u)-b[2])<1e-8

def state(v,eps=.5):return 'unknown' if pd.isna(v) else 'up' if v>eps else 'down' if v< -eps else 'flat'
daily=defaultdict(dict)
for c,obs in by.items():
    for d,v in obs.items():daily[d][c]=v[0]
def calc(cut,h,waves):
    rows=[]
    for w,c,e,y0,u,mat in E:
        if w not in waves:continue
        ds=[d for d in days if e<d<=cut][:h];obs=[e]+[d for d in ds if d<mat and d in by[c]];y=wide.loc[obs,c];step=((y.diff()*100)*float(u)).round(10);cum=((y-y.iloc[0])*100*float(u)).round(10)
        stops=step.iloc[1:][step.iloc[1:].le(.5)];below=cum.iloc[1:][cum.iloc[1:].lt(-.5)]
        # independently freeze the same two dates using Decimal comparisons
        s=next((t for prev,t in zip(obs,obs[1:]) if (by[c][t][0]-by[c][prev][0])*100*u<=D('.5')),None);b=next((t for t in obs[1:] if (by[c][t][0]-by[c][e][0])*100*u< -D('.5')),None)
        assert s==(stops.index[0] if len(stops) else None) and b==(below.index[0] if len(below) else None)
        for label,t in [('stop',s),('below',b)]:
            if t is None:continue
            prev=obs[obs.index(t)-1] if label=='stop' else e;v=a.loc[prev,c];z=a.loc[t,c];dy=round((z.y-v.y)*100,10);py=round((z.py-v.py)*100,10);dv=round((z.val-v.val)*100,10);dg=round(py-dv,10)
            dd={k:round((direction.get((t,c,k),float('nan'))-direction.get((prev,c,k),float('nan')))*100,10) for k in ['GVN','TKN']}
            peers=((wide.loc[t]-wide.loc[prev])*100).round(10).dropna().drop(c);md=peers.median() if len(peers)>=20 else float('nan');meta=a.loc[prev];kfields=['rating','market','urban','db'];ids=meta.index[(meta[kfields]==v[kfields]).all(axis=1)] if not any(v[k]=='UNKNOWN' for k in kfields) else [];pv=peers[peers.index.isin(ids)];pm=pv.median() if len(pv)>=3 else float('nan')
            # Independent Decimal reference check, using the same frozen peer membership.
            dp={k:(daily[t][k]-daily[prev][k])*100 for k in daily[t].keys()&daily[prev].keys() if k!=c};assert len(dp)==len(peers)
            assert pd.isna(md) if len(dp)<20 else abs(float(median(dp.values()))-md)<1e-8
            iset=set(ids);vp=[v for k,v in dp.items() if k in iset];assert len(vp)==len(pv)
            assert pd.isna(pm) if len(vp)<3 else abs(float(median(vp))-pm)<1e-8
            rows.append(dict(wave=w,code=c,event=e,label=label,prev=prev,day=t,dy=dy,loss_change=dy*float(u),paired_dy=py,val_change=dv,gap_change=dg,gvn=dd['GVN'],tkn=dd['TKN'],market_n=len(peers),market_med=md,peer_n=len(pv),peer_med=pm,market_rel=state(dy-md),peer_rel=state(dy-pm)))
    return pd.DataFrame(rows).sort_values(['wave','code','label']).reset_index(drop=True)
old=calc('2026-12-04',5,('W1','W2','W3'));ext=calc('2026-12-11',10,('W3',));assert old.label.value_counts().to_dict()=={'stop':148,'below':132} and ext.label.value_counts().to_dict()=={'stop':92,'below':85}
common=['wave','code','label'];o=old[old.wave.eq('W3')].set_index(common).sort_index();n=ext.set_index(common).loc[o.index].sort_index();pd.testing.assert_frame_equal(o,n)
for name,v in [('old',old),('extended',ext)]:
    print(name)
    for k,b in v.groupby('label'):
        print(k,len(b),'gap down',sum(b.gap_change<-.5),'flat',sum(b.gap_change.abs()<=.5),'up',sum(b.gap_change>.5),'unknown',b.gap_change.isna().sum(),'dy/val/gap down counts',sum(b.paired_dy<-.5),sum(b.val_change<-.5),sum(b.gap_change<-.5),'gap down but trade not down',sum((b.gap_change<-.5)&(b.paired_dy>=-.5)),'gap down but val up',sum((b.gap_change<-.5)&(b.val_change>.5)))
        print('direction', {d:b[d].map(state).value_counts().to_dict() for d in ['gvn','tkn']},'peer',b.peer_rel.value_counts().to_dict(),'market',b.market_rel.value_counts().to_dict())
        print('trade down gap up',sum((b.paired_dy<-.5)&(b.gap_change>.5)),'trade down gap flat',sum((b.paired_dy<-.5)&(b.gap_change.abs()<=.5)))
    out.mkdir(parents=True,exist_ok=True);v.to_csv(out/(name+'_PRIVATE.csv'),index=False)
print('PASS hashes, independent Decimal/pandas bond-day fields and event keys; stop/below dates')
