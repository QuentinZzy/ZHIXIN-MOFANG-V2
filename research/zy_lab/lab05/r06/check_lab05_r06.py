"""Independent key-aggregate replay of LAB05; no individual output.
Usage: python check_lab05_r06.py ARCHIVE NEW_CSV1 ... NEW_CSV5
"""
import sys,zipfile,io,re,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
archive,*files=sys.argv[1:];frames=[]
with zipfile.ZipFile(archive) as z:
    m=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'));root=m.split('/05_archive/')[0]+'/'
    manifest=pd.read_csv(io.BytesIO(z.read(m))).set_index('relative_path');names=[n for n in z.namelist() if re.search(r'/02_data/raw_snapshot/[^/]+\.csv$',n)];assert len(names)==63
    for n in sorted(names):
        b=z.read(n);r=manifest.loc[n[len(root):]];assert len(b)==r.size_bytes and hashlib.sha256(b).hexdigest()==r.sha256;frames.append(pd.read_csv(io.BytesIO(b),dtype=str).assign(day=re.search(r'\d{4}-\d{2}-\d{2}',n)[0]))
assert len(files)==5
for f,h in zip(sorted(files),H):
    b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    frames.append(pd.read_csv(io.StringIO(s),dtype=str).assign(day=re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0]))
x=pd.concat(frames,ignore_index=True).rename(columns={'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'mat','主体评级':'rating','所属交易市场':'market','债券类型':'kind','是否城投':'urban','省份':'province','中债估值':'val','成交-中债(BP)':'reported'})
assert len(x)==61561;days=sorted(d for d in x.day.unique() if pd.Timestamp(d).weekday()<5);ix={d:i for i,d in enumerate(days)}
for k in ['y','dur','val','reported']:x[k]=pd.to_numeric(x[k],errors='coerce')
x['mat']=pd.to_datetime(x.mat,format='mixed',errors='coerce').dt.strftime('%Y-%m-%d');x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&x.mat.gt(x.day)&x.code.notna()].copy();assert (len(x),len(x[['day','code']].drop_duplicates()))==(46276,34101)
x=x[x.day.isin(days)].copy();fields=['rating','market','kind','urban','province','mat'];hf=['rating','market','kind','urban','mat']
for k in fields:x[k]=x[k].fillna('').str.strip().replace(['','--','None','nan','N/A','NA','NULL','null'],pd.NA)
def calculate(x):
    g=x.groupby(['day','code']);a=g[['y','dur']].median().join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-np.inf,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']).astype(str);v=x[x.val.gt(0)&((x.y-x.val)*100-x.reported).abs().le(.011+1e-10)].groupby(['day','code'])[['y','val']].median();v['vg']=((v.y-v.val)*100).round(10)
    by={d:b.droplevel(0) for d,b in a.groupby(level=0)};wide=a.y.unstack().reindex(days);hist={c:list(b[['day','y']].itertuples(index=False,name=None)) for c,b in a.reset_index().groupby('code')};attrs=a[fields].to_dict('index');vd=v.to_dict('index');rows=[];follow=[]
    for i,t in enumerate(days):
        if t<='2026-10-08':continue
        for gap in (1,2,3):
            s=days[i-gap]
            if s<'2026-10-08':continue
            delta=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();b=by[s].loc[delta.index];codes=b.index.to_numpy();ar=b[['rating','market','kind','urban','province','db']].to_numpy();du=b.dur.to_numpy();y=b.y.to_numpy();dv=delta.to_numpy();target=set(codes)-set(wide.loc[days[i-gap+1:i]].dropna(axis=1,how='all').columns) if gap>1 else set(codes)
            for j,c in enumerate(codes):
                if c not in target:continue
                mask=codes!=c;other=dv[mask];m=np.median(other) if len(other)>=20 else np.nan;k=ar[j];same=(ar[:,[0,1,5]]==k[[0,1,5]]).all(axis=1)&(k[[0,1,5]]!='UNKNOWN').all()&mask;more=same&(ar[:,2:4]==k[2:4]).all(axis=1)&(k[2:4]!='UNKNOWN').all();d05=more&(np.round(abs(du-du[j]),10)<=.5);base=more&(np.round(abs(du-du[j]),10)<=.25);reg=base&(ar[:,4]==k[4])&(k[4]!='UNKNOWN');yg=base&(np.round(abs(y-y[j])*100,10)<=10);vals,counts=np.unique(ar[base&(ar[:,4]!='UNKNOWN'),4],return_counts=True);top=vals[np.argmax(counts)] if len(vals) else '';rem=base&(ar[:,4]!=top)&(ar[:,4]!='UNKNOWN');med=lambda mm:float(np.median(dv[mm])) if mm.sum()>=3 else np.nan
                h=[(d,z) for d,z in hist[c] if max(0,i-10)<=ix[d]<i];meta=attrs[t,c];ok=len(h)>=2 and all(meta[f]!='UNKNOWN' for f in hf) and all(all(attrs[d,c][f]==meta[f] for f in hf) for d,z in h);yt=wide.loc[t,c];hm=round((yt-np.median([z for d,z in h]))*100,10) if ok else np.nan;hc=round((yt-max(z for d,z in h))*100,10) if ok else np.nan;vg=vd.get((t,c),{}).get('vg',np.nan);p=vd.get((s,c));q=vd.get((t,c));py=round((q['y']-p['y'])*100,10) if p and q else np.nan;dg=round(q['vg']-p['vg'],10) if p and q else np.nan;pr=round(dv[j]-med(base),10);co='old' if t<='2026-12-04' else 'increment'
                row=dict(co=co,s=s,t=t,c=c,gap=gap,dy=dv[j],market=round(dv[j]-m,10),a=int(same.sum()),b=int(more.sum()),d05=int(d05.sum()),base=int(base.sum()),region=int(reg.sum()),yield10=int(yg.sum()),both=int((reg&yg).sum()),top=int(max(counts)) if len(counts) else 0,remain=int(rem.sum()),peer=pr,remain_res=round(dv[j]-med(rem),10),yield_res=round(dv[j]-med(yg),10),hm=hm,hc=hc,vg=vg,py=py,dg=dg);rows.append(row)
                for version,cut in ([('old','2026-12-04'),('extension','2026-12-11')] if co=='old' else [('increment','2026-12-11')]):
                    ds=[d for d in days[i+1:i+6] if d<=cut];eligible=[d for d in ds if meta['mat']=='UNKNOWN' or d<meta['mat']];z=((wide.loc[eligible,c].dropna()-yt)*100).round(10);last=z.iloc[-1] if len(z) else np.nan;follow.append(dict(version=version,t=t,c=c,available=len(ds),eligible=len(eligible),n=len(z),first=z.iloc[0] if len(z) else np.nan,last=last,last_date=z.index[-1] if len(z) else '',max_loss=max(0,by[t].loc[c,'dur']*z.max()) if len(z) else np.nan,any_worse=bool(z.gt(.5).any()) if len(z) else None,hist_last=round(hc+last,10),val_last=vd.get((z.index[-1],c),{}).get('vg',np.nan) if len(z) else np.nan))
    return pd.DataFrame(rows).sort_values(['t','c']).reset_index(drop=True),pd.DataFrame(follow).sort_values(['version','t','c']).reset_index(drop=True)
A,B=calculate(x);assert len(A)==5965 and not A[['t','c']].duplicated().any() and len(B)==11068
old=A[A.co.eq('old')];new=A[A.co.eq('increment')];assert (len(old),len(new),old.market.notna().sum(),new.market.notna().sum())==(5103,862,5052,862)
assert (old.market.le(-5).sum(),old.market.ge(5).sum(),(old.dy.gt(.5)&old.market.le(-5)).sum(),(old.dy.lt(-.5)&old.market.ge(5)).sum())==(269,369,59,11)
assert tuple(old[k].ge(3).sum() for k in ['a','b','d05','base','region','yield10','both','remain'])==(3414,1924,1103,570,14,263,10,200)
assert ((old.base.ge(3))&(2*old.top>=old.base)).sum()==212
assert (old.hm.notna().sum(),old.hm.ge(5).sum(),old.hc.ge(5).sum(),(old.hm.ge(5)&old.hc.le(-5)).sum(),old.vg.notna().sum(),old.dg.notna().sum(),old.dg.lt(-.5).sum(),(old.dg.lt(-.5)&old.py.ge(-.5)).sum())==(2407,673,292,64,5063,5000,2112,597)
assert (old[['hc','vg','peer']].notna().all(axis=1).sum(),new[['hc','vg','peer']].notna().all(axis=1).sum())==(294,42)
f=B[B.version.eq('old')].merge(old,on=['t','c']);h=f[f.hc.ge(5)];assert (len(h),h.n.gt(0).sum(),h.hist_last.lt(5).sum(),h.hist_last.le(0).sum(),h.any_worse.eq(True).sum())==(292,140,55,23,48)
for k,expected in [(3,(7,1,2,4)),(5,(5,1,1,3)),(10,(3,1,1,1))]:
    q=f[f[['hc','vg','peer']].ge(k).all(axis=1)];r=(len(q),q['last'].lt(-.5).sum(),q['last'].gt(.5).sum(),q['last'].isna().sum());assert r==expected;print('threshold',k,r)
p=B[B.version.eq('old')&B.available.eq(5)].drop(columns='version').set_index(['t','c']).sort_index();q=B[B.version.eq('extension')].drop(columns='version').set_index(['t','c']).loc[p.index].sort_index();assert len(p)==4004;pd.testing.assert_frame_equal(p,q)
z=x[~(x.day.gt('2026-12-04')&x.y.gt(10))];assert len(x)-len(z)==1;A2,B2=calculate(z);pd.testing.assert_frame_equal(A,A2);pd.testing.assert_frame_equal(B,B2)
print('PASS 68 hashes; 5965 endpoint key aggregates, 11068 follow-up windows; 4004 complete-window invariance; one extreme removal, all replay fields equal')
