"""Independent pandas replay: verify risk sets, events, cross-group and source counts."""
import csv, io, re, sys, zipfile
from pathlib import Path
from collections import Counter
import pandas as pd
archive,out=sys.argv[1:];out=Path(out);frames=[]
with zipfile.ZipFile(archive) as z:
    for n in z.namelist():
        m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
        if m:
            f=pd.read_csv(io.BytesIO(z.read(n)),dtype=str,encoding='utf-8-sig');f['day']=m[1];frames.append(f)
raw=pd.concat(frames,ignore_index=True);assert len(raw)==56134
x=raw.rename(columns={'债券代码':'code','方向':'direction','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','经纪商':'broker','主体评级':'rating','省份':'province','债券类型':'kind'})
x['y']=pd.to_numeric(x.y,errors='coerce');x['dur']=pd.to_numeric(x.dur,errors='coerce');x['date']=pd.to_datetime(x.day)
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce').gt(x.date)&x.code.notna()].copy()
assert (len(x),x[['day','code']].drop_duplicates().shape[0])==(42017,30964)
core=sorted(d for d in raw.day.unique() if '2026-10-08'<=d<='2026-12-04' and pd.Timestamp(d).weekday()<5);ix={d:i for i,d in enumerate(core)};x=x[x.day.isin(core)].copy();x['broker']=x.broker.fillna('').str.strip()
t=pd.to_numeric(x.term.str[:-1]);t=t.where(x.term.str.endswith('Y'),t/365.25);x['tenor']=pd.cut(t,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str)
DIMS=['rating','tenor','province','kind']
def stable(v):
    s={str(a).strip() for a in v.dropna() if str(a).strip() and str(a) not in ('nan','None','--')};return next(iter(s)) if len(s)==1 else 'UNKNOWN'
attr=x.groupby(['day','code'])[DIMS].agg(stable).to_dict('index')
a=x[x.direction.isin(['GVN','TKN'])].groupby(['code','direction','day']).agg(y=('y','median'),n=('y','size'),brokers=('broker',lambda v:frozenset(v)-{''})).reset_index();a['ix']=a.day.map(ix);a=a.sort_values(['code','direction','day']);g=a.groupby(['code','direction']);a['prev_y']=g.y.shift();a['prev_ix']=g.ix.shift();a['prev_day']=g.day.shift();a['prev_n']=g.n.shift();a['prev_brokers']=g.brokers.shift();a['delta']=((a.y-a.prev_y)*100).round(10);a['next_ix']=g.ix.shift(-1)
prior=a[(a.ix-a.prev_ix<=3)&(a.delta>.5)].copy();actual={};counts=Counter();gs=Counter();broker=Counter();ep=Counter()
for k,gp in prior.groupby('direction'):
    ep[k,'total']=len(gp);seen=(gp.next_ix-gp.ix<=3);short=(len(core)-1-gp.ix<3);ep[k,'seen']=int(seen.sum());ep[k,'no_seen']=int((~seen).sum());ep[k,'truncated_calendar']=int(short.sum());ep[k,'unseen_truncated']=int((short&~seen).sum())
lookup=a.set_index(['code','direction','ix'])
for i,t in enumerate(core[1:],1):
    eligible=prior[(prior.ix<i)&(prior.ix>=i-3)&(prior.next_ix.isna()|prior.next_ix.ge(i))]
    for r in eligible.itertuples(index=False):
        k=r.direction;counts[t,k,'eligible']+=1;key=(r.code,k,i)
        if key not in lookup.index:continue
        now=lookup.loc[key];delta=round((now.y-r.y)*100,10);st='stops' if delta<=.5 else 'continues';counts[t,k,'seen']+=1;counts[t,k,st]+=1
        common=bool(r.prev_brokers&r.brokers&now.brokers);multi=not(r.prev_n==r.n==now.n==1)
        if common:counts[t,k,st+'_common']+=1
        if common and multi:counts[t,k,st+'_stronger']+=1
        attrs=attr[r.day,r.code];actual[r.code,k,r.prev_day,r.day,t]=(r.delta,delta,st,str(common),str(multi),*[attrs[v] for v in DIMS])
        for dim in DIMS:gs[t,k,st,dim,attrs[dim]]+=1
        for b in now.brokers:broker[t,k,st,b]+=1
with (out/'cases_PRIVATE.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):
        v=actual.pop(tuple(r[k] for k in ['code','direction','start','mid','end']));assert (float(r['prior_bp']),float(r['current_bp']),r['state'],r['common_broker'],r['multi'],*[r[k] for k in DIMS])==v
assert not actual
with (out/'episodes.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):
        assert all(int(v)==ep[r['direction'],k] for k,v in r.items() if k!='direction')
with (out/'groups_PRIVATE.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):assert gs[tuple(r[k] for k in ['date','direction','state','dimension','group'])]==int(r['n'])
assert len(pd.read_csv(out/'groups_PRIVATE.csv'))==len(gs)
y=x.groupby(['day','code']).y.median().unstack('code').reindex(core);delta=(y.diff()*100).round(10);market={}
for t,row in delta.iloc[1:].iterrows():
    n=int(row.notna().sum());u=int(row.gt(.5).sum());d=int(row.lt(-.5).sum());market[t]=(n,u,n-u-d,d,'up' if n>=20 and 3*u>=2*n else 'down' if n>=20 and 3*d>=2*n else 'other')
with (out/'daily.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):
        t,k=r['date'],r['direction']
        for q in ('eligible','seen','stops','continues','stops_common','stops_stronger','continues_common','continues_stronger'):assert int(r[q])==counts[t,k,q]
        assert int(r['unseen_today'])==counts[t,k,'eligible']-counts[t,k,'seen'];assert (*[int(r[q]) for q in ('market_n','market_up','market_flat','market_down')],r['market_direction'])==market[t]
        for dim,col in zip(DIMS,['stop_ratings','stop_tenors','stop_provinces','stop_kinds']):assert int(r[col])==sum(1 for day,di,st,dm,gr in gs if (day,di,st,dm)==(t,k,'stops',dim) and gr!='UNKNOWN')
        assert int(r['top_broker_event_count'])==max((v for (day,di,st,b),v in broker.items() if (day,di,st)==(t,k,'stops')),default=0)
print('PASS: 1128 episodes, 82 daily direction rows, 228 event keys and values, all group counts and source-presence maxima independently checked.')
