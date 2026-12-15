"""Independent pandas replay and exact-interval reference verification."""
import csv,io,re,sys,zipfile
from pathlib import Path
import pandas as pd
archive,out,*files=sys.argv[1:];frames=[]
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
x=raw.rename(columns={'债券代码':'code','方向':'direction','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','经纪商':'broker','主体评级':'rating','所属交易市场':'market'})
x['y']=pd.to_numeric(x.y,errors='coerce');x['dur']=pd.to_numeric(x.dur,errors='coerce');x['date']=pd.to_datetime(x.day)
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce',format='mixed').gt(x.date)&x.code.notna()].copy()
assert (len(x),x[['day','code']].drop_duplicates().shape[0])==(46276,34101)
x['broker']=x.broker.fillna('').str.strip();x['rating']=x.rating.fillna('').str.strip();x['market']=x.market.fillna('').str.strip();t=pd.to_numeric(x.term.str[:-1]);t=t.where(x.term.str.endswith('Y'),t/365.25);x['tenor']=pd.cut(t,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str)
a=x[~x.rating.isin(['','--','None','nan'])&~x.market.isin(['','--','None','nan'])][['day','code','rating','market','tenor']].drop_duplicates();a=a[~a.duplicated(['day','code'],keep=False)];meta={(r.day,r.code):(r.rating,r.market,r.tenor) for r in a.itertuples(index=False)}
all_y=x.groupby(['day','code']).y.median().unstack('code');z=x[x.direction.isin(['GVN','TKN'])];d=z.groupby(['day','code','direction']).y.median();dm={k:d.xs(k,level='direction').unstack('code') for k in ['GVN','TKN']};source=z.groupby(['day','code','direction']);keys={};entries=0
for cohort,last in [('old','2026-12-04'),('new','2026-12-11')]:
    days=sorted(v for v in raw.day.unique() if '2026-10-08'<=v<=last and pd.Timestamp(v).weekday()<5);ix={v:i for i,v in enumerate(days)}
    a=d.reset_index();a=a[a.day.isin(days)].sort_values(['code','direction','day']);a['ix']=a.day.map(ix);g=a.groupby(['code','direction']);a['s']=g.day.shift();a['end']=g.day.shift(-1);a['p']=((a.y-g.y.shift())*100).round(10);a['v']=((g.y.shift(-1)-a.y)*100).round(10);a['g1']=a.ix-g.ix.shift();a['g2']=g.ix.shift(-1)-a.ix
    a=a[a.g1.le(3)&a.p.gt(.5)];a=a if cohort=='old' else a[a.day>'2026-12-04'];entries+=len(a)
    for r in a[a.g2.le(3)].itertuples(index=False):keys[cohort,r.code,r.direction,r.s,r.day,r.end]=(r.p,r.v,int(r.g1),int(r.g2))
assert entries==1221 and len(keys)==235
n=0
with open(Path(out)/'events_PRIVATE.csv',encoding='utf8') as f:
    for r in csv.DictReader(f):
        cohort,c,k,s,m,t=[r[q] for q in ('cohort','code','direction','start','anchor','end')];p,v,g1,g2=keys.pop((cohort,c,k,s,m,t));assert (p,v,g1,g2)==(float(r['prior_bp']),float(r['next_bp']),int(r['gap1']),int(r['gap2']));assert r['state']==('stops' if v<=.5 else 'continues')
        av=((all_y.loc[t]-all_y.loc[m])*100).round(10).dropna();own=av.pop(c);nn=len(av);u=int(av.gt(.5).sum());dn=int(av.lt(-.5).sum());state='up' if nn>=20 and 3*u>=2*nn else 'down' if nn>=20 and 3*dn>=2*nn else 'other' if nn>=20 else 'unknown';med=av.median() if nn>=20 else None
        dv=((dm[k].loc[t]-dm[k].loc[m])*100).round(10).dropna();dv=dv.drop(c);di=dv.median() if len(dv)>=5 else None;key=meta.get((m,c));pv=dv[[key is not None and meta.get((m,i))==key for i in dv.index]];pm=pv.median() if len(pv)>=3 else None
        sg=[source.get_group((day,c,k)) for day in (s,m,t)];common=set.intersection(*[set(a.broker)-{''} for a in sg]);rp=rn=None
        if common:
            a,b,h=[g[g.broker.isin(common)].y.median() for g in sg];rp=round((b-a)*100,10);rn=round((h-b)*100,10)
        assert (nn,state,len(dv),len(pv),str(bool(common)))==(int(r['market_n']),r['market_state'],int(r['dir_n']),int(r['peer_n']),r['common'])
        for field,value in [('market_med',med),('all_bp',own),('all_extra',own-med if med is not None else None),('dir_med',di),('dir_extra',v-di if di is not None else None),('peer_med',pm),('peer_extra',v-pm if pm is not None else None),('restricted_prior',rp),('restricted_next',rn)]:
            assert (r[field]=='' if value is None else abs(float(r[field])-value)<1e-8),(field,r[field],value)
        n+=1
assert not keys and n==235
print('PASS: independent raw replay, 1221 entries, 235 responses, exact endpoint references and source-restricted prices')
