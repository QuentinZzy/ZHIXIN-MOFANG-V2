"""Independent pandas replay of composition and frozen-pool tables."""
import io,re,sys,zipfile
from pathlib import Path
import pandas as pd
archive,out,*files=sys.argv[1:];out=Path(out);frames=[]
with zipfile.ZipFile(archive) as z:
    for n in z.namelist():
        m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
        if m:
            f=pd.read_csv(io.BytesIO(z.read(n)),dtype=str,encoding='utf-8-sig');f['day']=m[1];frames.append(f)
for file in files:
    b=Path(file).read_bytes()
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    f=pd.read_csv(io.StringIO(s),dtype=str);f['day']=re.search(r'\d{4}-\d{2}-\d{2}',Path(file).name)[0];frames.append(f)
raw=pd.concat(frames,ignore_index=True);assert len(raw)==61561
x=raw.rename(columns={'债券代码':'code','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','经纪商':'broker','主体评级':'rating','省份':'province','债券类型':'kind','所属交易市场':'market','是否城投':'urban'})
x['y']=pd.to_numeric(x.y,errors='coerce');x['dur']=pd.to_numeric(x.dur,errors='coerce');x['date']=pd.to_datetime(x.day)
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce',format='mixed').gt(x.date)&x.code.notna()].copy()
assert (len(x),x[['day','code']].drop_duplicates().shape[0])==(46276,34101)
days=sorted(d for d in raw.day.unique() if pd.Timestamp(d).weekday()<5);x=x[x.day.isin(days)].copy();x['broker']=x.broker.fillna('').str.strip();t=pd.to_numeric(x.term.str[:-1]);t=t.where(x.term.str.endswith('Y'),t/365.25);x['tenor']=pd.cut(t,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str)
DIMS=['rating','tenor','province','kind','market','urban'];NA={'','--','None','nan','N/A','NA','NULL','null'}
for k in DIMS:x[k]=x[k].fillna('').str.strip().replace(list(NA),pd.NA)
g=x.groupby(['day','code']);a=g.agg(y=('y','median'),n=('y','size'));q=g[DIMS].nunique();attrs=g[DIMS].first().where(q.eq(1),'UNKNOWN');a=a.join(attrs)
wide=a.y.unstack('code').reindex(days);h=wide.notna().astype(int).shift(1,fill_value=0).rolling(20,min_periods=1).sum();a['active']=[('0' if n==0 else '1' if n==1 else '2-3' if n<=3 else '>=4') for n in (h.loc[d,c] for d,c in a.index)];a=a.reset_index();DIMS+=['active']
quality=[];qc=q.reset_index();qc=qc[qc.day.ge('2026-10-08')];qc['cohort']=qc.day.map(lambda d:'old' if d<='2026-12-04' else 'new')
for co,z in qc.groupby('cohort'):
    for k in DIMS[:-1]:
        for status,n in [('known',z[k].eq(1).sum()),('missing',z[k].eq(0).sum()),('conflict',z[k].gt(1).sum())]:
            if n:quality.append((co,k,status,int(n)))
assert set(quality)==set(pd.read_csv(out/'quality.csv').itertuples(index=False,name=None))
WINDOWS=[('W1','2026-10-27','2026-11-02','2026-11-06'),('W2','2026-11-06','2026-11-16','2026-11-20'),('W3','2026-11-20','2026-11-27','2026-12-04'),('NEW','2026-12-04',None,'2026-12-11')]
P=pd.read_csv(out/'periods.csv').set_index(['window','stage']);DY=pd.read_csv(out/'dynamic.csv',dtype={'group':str}).set_index(['window','stage','dim','group']);F=pd.read_csv(out/'fixed.csv',dtype={'group':str}).set_index(['window','stage','dim','group']);E=pd.read_csv(out/'endpoints.csv',dtype={'group':str}).set_index(['window','stage','dim','group','end']);counts=[0]*4
assert P.index.is_unique and DY.index.is_unique and F.index.is_unique and E.index.is_unique
def check(row,fields,values):
    for k,v in zip(fields,values):
        assert (pd.isna(row[k]) if pd.isna(v) else (abs(float(row[k])-float(v))<1e-8 if isinstance(v,(int,float)) or hasattr(v,'dtype') else row[k]==v)),(k,row[k],v)
def stats(z):
    c=z.groupby('code').size();b=z[z.broker.ne('')].broker.value_counts();return [z.code.nunique(),len(z),len(z[['day','code']].drop_duplicates()),int(c.nlargest(5).sum()),int(b.max()) if len(b) else 0]
def price(v):
    v=v.dropna().round(10);return [len(v),int(v.gt(.5).sum()),int(v.abs().le(.5).sum()),int(v.lt(-.5).sum()),v.median()]
for w,ref,stress,last in WINDOWS:
    for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
        ds=[d for d in days if s<d<=t];z=x[x.day.isin(ds)];b=a[a.day.isin(ds)].sort_values('day').drop_duplicates('code').set_index('code');c,n,bd,top,br=stats(z);n0=int(b.active.eq('0').sum())
        check(P.loc[w,stage],['start','end','days','records','bond_days','codes','new20','repeat20','top5_records','top_broker_records'],[s,t,len(ds),n,bd,c,n0,c-n0,top,br]);counts[0]+=1
        for dim in DIMS:
            for k,ids in b.groupby(dim).groups.items():
                check(DY.loc[w,stage,dim,k],['codes','records','bond_days','top5_records','top_broker_records'],stats(z[z.code.isin(ids)]));counts[1]+=1
        anchor=a[a.day.eq(s)].set_index('code');anchor['all']='ALL';first=b.y.reindex(anchor.index)
        for dim in ['all']+DIMS:
            for k,ids in anchor.groupby(dim).groups.items():
                v=(first.loc[ids]-anchor.loc[ids,'y'])*100;n,u,fl,d,med=price(v)
                check(F.loc[w,stage,dim,k],['pool','seen','unknown','up','flat','down','median_bp'],[len(ids),n,len(ids)-n,u,fl,d,med]);counts[2]+=1
                for end in sorted({ds[0],t}):
                    n,u,fl,d,med=price((wide.loc[end,ids]-anchor.loc[ids,'y'])*100)
                    check(E.loc[w,stage,dim,k,end],['start','pool','matched','up','flat','down','median_bp'],[s,len(ids),n,u,fl,d,med]);counts[3]+=1
assert counts==[len(P),len(DY),len(F),len(E)]==[7,396,377,754]
print('PASS: 13 quality rows; 7 periods, 396 dynamic groups, 377 fixed-pool groups, 754 endpoint groups')
