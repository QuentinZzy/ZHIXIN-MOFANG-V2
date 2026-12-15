"""Raw-input closeout replay of selected LAB03 findings; aggregate output only.
Usage: python check_lab03_r06.py ARCHIVE NEW_CSV1 ... NEW_CSV5
"""
import sys, zipfile, io, re, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
H=['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
W=[('W1','2026-10-27','2026-11-02','2026-11-06'),('W2','2026-11-06','2026-11-16','2026-11-20'),('W3','2026-11-20','2026-11-27','2026-12-04'),('NEW','2026-12-04',None,'2026-12-11')]
archive,*files=sys.argv[1:];frames=[]
with zipfile.ZipFile(archive) as z:
    manifest=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv')); root=manifest.split('/05_archive/')[0]+'/'
    m=pd.read_csv(io.BytesIO(z.read(manifest))).set_index('relative_path');names=[n for n in z.namelist() if re.search(r'/02_data/raw_snapshot/[^/]+\.csv$',n)];assert len(names)==63
    for n in sorted(names):
        b=z.read(n);r=m.loc[n[len(root):]];assert len(b)==r.size_bytes and hashlib.sha256(b).hexdigest()==r.sha256
        f=pd.read_csv(io.BytesIO(b),dtype=str,encoding='utf-8-sig');f['day']=re.search(r'\d{4}-\d{2}-\d{2}',n)[0];frames.append(f)
assert len(files)==5
for file,sha in zip(sorted(files),H):
    b=Path(file).read_bytes();assert hashlib.sha256(b).hexdigest()==sha
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    f=pd.read_csv(io.StringIO(s),dtype=str);f['day']=re.search(r'\d{4}-\d{2}-\d{2}',Path(file).name)[0];frames.append(f)
raw=pd.concat(frames,ignore_index=True);assert len(raw)==61561
x=raw.rename(columns={'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','主体评级':'rating','所属交易市场':'market','省份':'province','地市':'city','区县':'district','是否城投':'urban','债券类型':'kind','经纪商':'broker'})
for k in ['y','dur']:x[k]=pd.to_numeric(x[k],errors='coerce')
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce',format='mixed').gt(pd.to_datetime(x.day))&x.code.notna()].copy();assert (len(x),len(x[['day','code']].drop_duplicates()))==(46276,34101)
days=sorted(d for d in raw.day.unique() if pd.Timestamp(d).weekday()<5);x=x[x.day.isin(days)].copy()
fields=['rating','market','province','city','district','urban','kind'];na=['','--','None','nan','N/A','NA','NULL','null']
for k in fields:x[k]=x[k].fillna('').str.strip().replace(na,pd.NA)
t=pd.to_numeric(x.term.str[:-1]);x['term_year']=t.where(x.term.str.endswith('Y'),t/365.25)
def band(v):return pd.cut(v,[-np.inf,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']).astype(str)
x['tenor']=band(x.term_year);fields+=['tenor']
def prepare(x):
    g=x.groupby(['day','code']);a=g.agg(y=('y','median'),dur=('dur','median'),n=('y','size'));a=a.join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=band(a.dur)
    wide=a.y.unstack('code').reindex(days);h=wide.notna().astype(int).shift(1,fill_value=0).rolling(20,min_periods=1).sum();a['active']=['0' if v==0 else '1' if v==1 else '2-3' if v<=3 else '>=4' for v in (h.loc[d,c] for d,c in a.index)]
    return a.reset_index(),wide

def calculate(x):
    a,wide=prepare(x); periods=[];rating=[];duration=[];region=[];pair=[];fixed=[]
    for w,ref,stress,last in W:
        for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
            ds=[d for d in days if s<d<=t];b=a[a.day.isin(ds)].sort_values('day').drop_duplicates('code').set_index('code');z=x[x.day.isin(ds)].join(b[['tenor','rating','urban']],on='code',rsuffix='_first');n=len(z)
            periods.append((w,stage,n,len(b),*[round(100*z.tenor_first.eq(k).sum()/n,1) for k in ['<=1','1-3']],round(100*z.urban_first.eq('是').sum()/n,1)))
            anc=a[a.day.eq(s)].set_index('code');seen=wide.loc[ds].notna().any();
            if stage=='repair':
                for k,u in anc.groupby('active'):fixed.append((w,k,len(u),int(seen.loc[u.index].sum())))
            for end in [ds[0],t]:
                v=anc.copy();v['dy']=((wide.loc[end,v.index]-v.y)*100).round(10);v=v[v.dy.notna()].copy();v['L']=v.dur*v.dy
                for k,u in v.groupby('db'):duration.append((w,stage,end,k,len(u),u.dy.median(),u.L.median()))
                for k,u in v[v.rating.isin(['AAA','AA+'])].groupby(['tenor','market','active']):
                    A=u[u.rating.eq('AAA')];B=u[u.rating.eq('AA+')];
                    if min(len(A),len(B))>=3 and 'UNKNOWN' not in k:rating.append((w,stage,end,*k,len(A),len(B),round(B.dy.median()-A.dy.median(),10)))
                for k,u in v.groupby(['rating','market','db']):
                    if 'UNKNOWN' in k:continue
                    u=u[u.province.ne('UNKNOWN')]
                    for p,g in u.groupby('province'):
                        rest=u[u.province.ne(p)];
                        if min(len(g),len(rest))<3:continue
                        cc=g[g.city.ne('UNKNOWN')].city.value_counts();top=sorted(cc.index,key=lambda c:(-cc[c],c))[0] if len(cc) else '';rem=g[~g.city.isin([top,'UNKNOWN'])];delta=g.L.median()-rest.L.median();delta2=rem.L.median()-rest.L.median() if len(rem)>=2 else np.nan
                        region.append((w,stage,end,*k,p,len(g),len(cc),int(cc.iloc[0]) if len(cc) else 0,len(rem),delta,delta2))
            if stage=='repair':continue
            b=anc.reset_index();b=b[b.rating.isin(['AAA','AA+'])&~b[['province','market','kind','urban']].eq('UNKNOWN').any(axis=1)].copy();b['L']=((wide.loc[t,b.code].to_numpy()-b.y)*100).round(10)*b.dur;b['jz']=b.province.isin(['江苏','浙江','江苏省','浙江省']);q=b.merge(b,on=['market','kind','urban'],suffixes=('_a','_b'));dd=(q.dur_b-q.dur_a).round(10);p=q.province_a.eq(q.province_b);r=q.rating_a.eq(q.rating_b)
            masks={'duration':p&r&dd.ge(1),'credit':p&q.rating_a.eq('AAA')&q.rating_b.eq('AA+')&dd.abs().le(.25),'region':~p&r&~q.jz_a&q.jz_b&dd.abs().le(.25),'visibility':p&r&q.active_a.eq('>=4')&q.active_b.isin(['0','1'])&dd.abs().le(.25)}
            for kind,mask in masks.items():
                u=q[mask];pair.append(pd.DataFrame(dict(w=w,kind=kind,a=u.code_a,b=u.code_b,yield_gap=((u.y_b-u.y_a)*100).round(10),a_loss=u.L_a,b_loss=u.L_b,loss_gap=u.L_b-u.L_a,same_active=u.active_a.eq(u.active_b))))
    return periods,rating,duration,region,pd.concat(pair,ignore_index=True).sort_values(['w','kind','a','b']).reset_index(drop=True),fixed,a
P,R,D,G,Q,F,A=calculate(x)
print('PASS input hashes 68; raw 61561, valid 46276, bond-days 34101')
print('R01 periods',P);assert [r[2] for r in P]==[2955,3539,3864,4008,3359,6181,4259];assert [r[4:6] for r in P]==[(28.5,42.4),(22.9,45.6),(27.4,49.7),(19.7,57.6),(32.5,46.9),(19.7,51.7),(25.2,44.2)]
f=pd.DataFrame(F,columns=['w','active','pool','seen']).groupby('active')[['pool','seen']].sum();assert f.to_dict('index')=={'0':{'pool':767,'seen':200},'1':{'pool':510,'seen':170},'2-3':{'pool':372,'seen':136},'>=4':{'pool':128,'seen':61}};print('PASS R01 composition and fixed coverage')
r=pd.DataFrame(R,columns=['w','stage','end','tenor','market','active','aaa','aap','delta']);print('R02 strict',r.groupby('stage').delta.agg(['size',lambda s:(s>.5).sum(),lambda s:(s.abs()<=.5).sum(),lambda s:(s<-.5).sum()]).to_dict('index'));assert len(r)==16 and len(r[r.stage.eq('pressure')])==3 and not any((w,e) in [(a,b) for a,_,b,_ in W] for w,e in zip(r.w,r.end));assert (r[r.stage.eq('repair')].delta.gt(.5).sum(),r[r.stage.eq('repair')].delta.lt(-.5).sum())==(7,4)
old=A[A.day.between('2026-10-08','2026-12-04')];new=A[A.day.gt('2026-12-04')];assert (old.tenor.ne(old.db).sum(),new.tenor.ne(new.db).sum())==(849,123)
d=pd.DataFrame(D,columns=['w','stage','end','db','n','dy','L']);for_check=d[d.stage.eq('pressure')&d.end.isin([c for _,_,c,_ in W if c])];print('R03 pressure endpoint',for_check.round(5).to_dict('records'));assert for_check.n.sum()==120
for w,_,_,_ in W[:3]:
    u=for_check[for_check.w.eq(w)].set_index('db');assert u.loc['3-5','L']>u.loc['1-3','L']>u.loc['<=1','L']
g=pd.DataFrame(G,columns=['w','stage','end','rating','market','db','province','n','cities','top','remain','delta','after']);flip=((g.delta>.5)&(g.after<-.5))|((g.delta<-.5)&(g.after>.5));assert (len(g),g.cities.eq(1).sum(),(2*g.top>=g.n).sum(),g.remain.ge(2).sum(),flip.sum())==(24,11,18,8,1);print('PASS R04 24 contrasts, city checks')
assert len(Q)==6842 and Q[['w','kind','a','b']].duplicated().sum()==0;oldq=Q[Q.w.ne('NEW')];assert len(oldq)==4646
for tol,expected in [(3,[(147,0),(72,2),(520,7),(30,2)]),(5,[(244,2),(98,2),(762,8),(40,2)])]:
    for kind,(n,m) in zip(['duration','credit','region','visibility'],expected):
        s=oldq[oldq.kind.eq(kind)&oldq.yield_gap.abs().le(tol)];assert (len(s),s.loss_gap.notna().sum())==(n,m)
        print('R05',tol,kind,n,m,round(s.loss_gap.median(),5))
u=oldq[oldq.kind.eq('duration')&oldq.loss_gap.notna()];assert len(u)==25 and u.yield_gap.gt(0).all() and u.loss_gap.gt(0).all();assert np.isclose(u.yield_gap.median(),14.5) and np.isclose(u.loss_gap.median(),22.5886) and np.isclose((365*u.loss_gap/u.yield_gap).median(),690.53,atol=.01);print('PASS R05 duration compensation',round((365*u.loss_gap/u.yield_gap).median(),2))
filtered=x[~(x.day.gt('2026-12-04')&x.y.gt(10))];assert len(x)-len(filtered)==1
P2,R2,D2,G2,Q2,F2,A2=calculate(filtered);pd.testing.assert_frame_equal(Q,Q2);assert P[:-1]==P2[:-1] and R==R2 and D==D2 and G==G2 and F==F2
print('PASS R05 all candidate fields unchanged with fresh attribute/active aggregation; R01 old periods unchanged; new period',P[-1],P2[-1])
