"""Independent pandas cross-check of direction counts, mixed days, paired and triple paths."""
import csv, io, json, re, sys, zipfile
from collections import Counter
from pathlib import Path
import pandas as pd
archive,out=sys.argv[1:];out=Path(out);expected=json.loads((out/'summary.json').read_text())
frames=[]
with zipfile.ZipFile(archive) as z:
    for n in z.namelist():
        m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
        if m:
            f=pd.read_csv(io.BytesIO(z.read(n)),dtype=str,encoding='utf-8-sig');f['day']=m[1];frames.append(f)
raw=pd.concat(frames,ignore_index=True);assert len(raw)==56134
assert len(raw)-len(raw.drop_duplicates(list(raw.columns[:22])+['day']))==expected['counts']['exact_duplicate_all_raw']
x=raw.rename(columns={'债券代码':'code','方向':'direction','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','经纪商':'broker','更新时间':'update'})
x['y']=pd.to_numeric(x.y,errors='coerce');x['dur']=pd.to_numeric(x.dur,errors='coerce');x['date']=pd.to_datetime(x.day)
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce').gt(x.date)&x.code.notna()].copy()
assert (len(x),x[['day','code']].drop_duplicates().shape[0])==(42017,30964)
core=sorted(d for d in raw.day.unique() if '2026-10-08'<=d<='2026-12-04' and pd.Timestamp(d).weekday()<5);ix={d:i for i,d in enumerate(core)};x=x[x.day.isin(core)].copy();x['broker']=x.broker.fillna('').str.strip();x['update']=x['update'].fillna('').str.strip()
assert (len(x),len(x[['day','code']].drop_duplicates()))==(expected['counts']['records'],expected['counts']['bond_days'])
keys=['day','code','direction'];a=x.groupby(keys).agg(y=('y','median'),lo=('y','min'),hi=('y','max'),n=('y','size'),brokers=('broker',lambda v:frozenset(v)-{''})).reset_index();allmed=x.groupby(['day','code']).y.median();a['all_y']=pd.MultiIndex.from_frame(a[['day','code']]).map(allmed);a['ix']=a.day.map(ix)
for k,g in a.groupby('direction'):
    for key,value in [('records',g.n.sum()),('bond_days',len(g)),('single_record',g.n.eq(1).sum()),('multi_broker',g.brokers.map(len).gt(1).sum())]:assert value==expected['counts'][k+':'+key]
def label(v):return 'up' if v>.5 else 'down' if v<-.5 else 'flat'
def diff(a,b):return round((a-b)*100,10)
mg=a[a.direction=='GVN'].merge(a[a.direction=='TKN'],on=['day','code']);mc=Counter(label(diff(g,t)) for g,t in zip(mg.y_x,mg.y_y));assert len(mg)==expected['mixed']['n']
for k in ['up','flat','down']:assert mc[k]==expected['mixed'][k]
assert ((mg.hi_x<mg.lo_y)|(mg.hi_y<mg.lo_x)).sum()==expected['mixed']['disjoint_ranges']
assert ((mg.n_x==1)&(mg.n_y==1)).sum()==expected['mixed']['one_each']
# Independent shifted table of observed dates, never fill missing days.
a=a.sort_values(['code','direction','day']);g=a.groupby(['code','direction']);a['prev_y']=g.y.shift();a['prev_ix']=g.ix.shift();a['prev_n']=g.n.shift();a['prev_brokers']=g.brokers.shift();a['prev_all']=g.all_y.shift();a['prev_day']=g.day.shift();a['gap']=a.ix-a.prev_ix;a['delta']=((a.y-a.prev_y)*100).round(10);a['prior']=a.groupby(['code','direction']).delta.shift();a['prior_gap']=a.groupby(['code','direction']).gap.shift();a['prior_day']=a.groupby(['code','direction']).prev_day.shift();a['prior_n']=a.groupby(['code','direction']).prev_n.shift();a['prior_brokers']=a.groupby(['code','direction']).prev_brokers.shift()
pc=Counter();tc=Counter();cases={};sc=Counter()
for r in a[a.gap.notna()].itertuples(index=False):
    k=r.direction;st=label(r.delta)
    for group in ['all']+(['short','gap'+str(int(r.gap)),'single_both' if r.n==r.prev_n==1 else 'multi_at_least_one','shared_broker' if r.brokers&r.prev_brokers else 'no_shared_broker'] if r.gap<=3 else []):
        pc['|'.join((k,group,'n'))]+=1;pc['|'.join((k,group,st))]+=1
    if r.gap<=3:
        sc[k,'n']+=1;sc[k,'different']+=st!=label(diff(r.all_y,r.prev_all))
    if r.gap<=3 and r.prior_gap<=3:
        tc['|'.join((k,label(r.prior),st))]+=1
        if r.prior>.5:cases[r.code,k,r.prior_day,r.prev_day,r.day]=(r.prior,r.delta,f'{int(r.prior_n)}/{int(r.prev_n)}/{r.n}',str(r.prior_n==r.prev_n==r.n==1),str(bool(r.prior_brokers&r.prev_brokers&r.brokers)),'stops' if r.delta<=.5 else 'continues')
assert dict(pc)==expected['pairs'];assert dict(tc)==expected['triples']
for k in ['GVN','TKN','TRD']:
    for field in ['n','different']:assert sc[k,field]==expected['sensitivity'][f'{k}|all_comparison|{field}']
with (out/'cases_PRIVATE.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):
        q=cases.pop(tuple(r[k] for k in ['code','direction','start','mid','end']));assert (float(r['prior_bp']),float(r['current_bp']),r['counts'],r['all_single'],r['common_broker'],r['state'])==q
assert not cases
print('PASS: independent pandas counts, 2595 mixed days, all paired/triple classifications, 228 private rising-then-response cases; shared-broker restriction and signature-collapse sensitivities not independently recomputed.')
