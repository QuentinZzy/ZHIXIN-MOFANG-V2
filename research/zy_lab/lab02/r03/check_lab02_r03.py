"""Independent pandas replay from raw files, check every event field."""
import csv, io, re, sys, zipfile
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
x=raw.rename(columns={'债券代码':'code','方向':'direction','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','经纪商':'broker'})
x['y']=pd.to_numeric(x.y,errors='coerce');x['dur']=pd.to_numeric(x.dur,errors='coerce');x['date']=pd.to_datetime(x.day)
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce',format='mixed').gt(x.date)&x.code.notna()].copy()
assert (len(x),x[['day','code']].drop_duplicates().shape[0])==(46276,34101)
x['broker']=x.broker.fillna('').str.strip();cut='2026-12-04';found={}
def cmp(v,tol=.5):return 'larger' if v>tol else 'smaller' if v< -tol else 'similar'
for cohort,last in [('old',cut),('new','2026-12-11')]:
    days=sorted(d for d in raw.day.unique() if '2026-10-08'<=d<=last and pd.Timestamp(d).weekday()<5);ix={d:i for i,d in enumerate(days)};z=x[x.day.isin(days)]
    anydays=set(zip(z.day,z.code));a=z[z.direction.isin(['GVN','TKN'])].groupby(['code','direction','day']).agg(y=('y','median'),n=('y','size'),brokers=('broker',lambda v:frozenset(v)-{''})).reset_index();a=a.sort_values(['code','direction','day']);a['ix']=a.day.map(ix)
    g=a.groupby(['code','direction']);a['pday']=g.day.shift();a['g1']=a.ix-g.ix.shift();a['prior']=((a.y-g.y.shift())*100).round(10);a['good']=a.g1.le(3)&a.prior.gt(.5)
    a['nxt']=g.day.shift(-1);a['g2']=g.ix.shift(-1)-a.ix;a['next_bp']=((g.y.shift(-1)-a.y)*100).round(10);a['next_n']=g.n.shift(-1);a['next_b']=g.brokers.shift(-1);a['prev_b']=g.brokers.shift()
    a['streak']=a.groupby(['code','direction']).good.transform(lambda s:s.groupby((~s).cumsum()).cumsum())
    for r in a[a.good].itertuples(index=False):
        if cohort=='new' and r.day<=cut:continue
        future=days[r.ix+1:r.ix+4];seen=r.nxt in future;before=[t for t in future if not seen or t<r.nxt];other=sum((t,r.code) in anydays for t in before)
        v=r.next_bp if seen else None;g2=int(r.g2) if seen else None;state='unknown' if not seen else 'continues' if v>.5 else 'stops'
        found[cohort,r.code,r.direction,r.pday,r.day]=(r.prior,int(r.g1),int(r.streak),len(future),r.nxt if seen else '',other,len(before)-other,r.n,int(r.next_n) if seen else None,str(bool(r.prev_b&r.brokers&r.next_b)) if seen else '',state,v,g2,cmp(round(v-r.prior,10)) if state=='continues' else '',cmp(round(v*r.g1-r.prior*g2,10),.5*r.g1*g2) if state=='continues' else '')
with open(Path(out)/'events_PRIVATE.csv',encoding='utf8') as f:
    n=0
    for r in csv.DictReader(f):
        key=tuple(r[k] for k in ['cohort','code','direction','start','anchor']);v=found.pop(key)
        actual=(float(r['prior_bp']),int(r['gap1']),int(r['streak']),int(r['available']),r['end'],int(r['other_days']),int(r['missing_days']),int(r['anchor_n']),int(r['next_n']) if r['next_n'] else None,r['common'],r['state'],float(r['next_bp']) if r['next_bp'] else None,int(r['gap2']) if r['gap2'] else None,r['absolute'],r['pace'])
        assert actual==v,(key,actual,v);n+=1
assert not found and n==1221
print('PASS independent replay: 1221 events, all 15 event fields')
