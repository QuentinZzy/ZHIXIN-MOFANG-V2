"""R04: same-bond historical references and attached valuation; EOD research only."""
import sys,runpy,csv,io,re,datetime as dt
from pathlib import Path
from decimal import Decimal as D
from statistics import median
from collections import defaultdict,Counter
import pandas as pd
prior,archive,frozen,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);out.mkdir(parents=True,exist_ok=True)
sys.argv=['r01',archive,str(out/'rebuild_r01'),*files];z=runpy.run_path(prior);by,wide,x,texts,targets,days=(z[k] for k in ['by','wide','x','texts','rows','days']);ix={d:i for i,d in enumerate(days)}
cols={'rating':'主体评级','market':'所属交易市场','kind':'债券类型','urban':'是否城投'};fields=list(cols)+['mat'];na={'','--','None','nan','N/A','NA','NULL','null'};raw=defaultdict(list)
for day,s in texts:
    if day not in ix:continue
    for r in csv.DictReader(io.StringIO(s)):
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        try:
            v=D(r['中债估值']);g=D(r['成交-中债(BP)']);ok=v.is_finite() and g.is_finite() and v>0 and abs((y-v)*100-g)<=D('.011')
        except (ValueError,ArithmeticError,TypeError):ok=False;v=None
        raw[day,c].append((y,v if ok else None,*[r[col].strip() for col in cols.values()],mat))
def uniq(v):
    s=set(v)-na;return next(iter(s)) if len(s)==1 else 'UNKNOWN'
meta={k:tuple(uniq(r[j] for r in rs) for j in range(2,7)) for k,rs in raw.items()};val={}
for k,rs in raw.items():
    p=[r for r in rs if r[1] is not None]
    if p:val[k]=(median(r[0] for r in p),median(r[1] for r in p))
x=x.rename(columns={**{v:k for k,v in cols.items()},'中债估值':'valuation','成交-中债(BP)':'reported_gap'}).copy();x['mat']=pd.to_datetime(x.mat,format='mixed').dt.strftime('%Y-%m-%d')
for k in fields:x[k]=x[k].fillna('').str.strip().replace(list(na),pd.NA)
g=x.groupby(['day','code']);a=g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN');assert set(a.index)==set(meta) and all(tuple(v)==meta[k] for k,*v in a.itertuples())
for k in ['valuation','reported_gap']:x[k]=pd.to_numeric(x[k],errors='coerce')
v=x[x.valuation.gt(0)&((x.y-x.valuation)*100-x.reported_gap).abs().le(.011+1e-10)].groupby(['day','code']).agg(py=('y','median'),v=('valuation','median'))
assert set(v.index)==set(val) and all(max(abs(float(b)-c) for b,c in zip(val[k],r))<1e-8 for k,*r in v.itertuples())
old=pd.read_csv(frozen,dtype={'code':str}).set_index(['end','code']);assert old.index.is_unique and len(old)==len(targets)==5965
# Independent historical reference: precompute pandas group sequences, avoid per-row MultiIndex scans.
histories={c:list(g[['day','y']].itertuples(index=False,name=None)) for c,g in wide.stack().rename('y').reset_index().groupby('code')};am=a.to_dict('index');vm=v.to_dict('index');rows=[]
def near(b,d):return (b is None and d is None) or (b is not None and d is not None and abs(float(b)-d)<1e-8)
for r in targets:
    s,t,c=[r[k] for k in ['start','end','code']];p=old.loc[t,c];assert p.start==s and abs(p.dy-float(r['dy']))<1e-8
    ds=days[max(0,ix[t]-10):ix[t]];h=[d for d in ds if c in by[d]];m=meta[t,c];ok=len(h)>=2 and 'UNKNOWN' not in m and all(meta[d,c]==m for d in h);hist=[by[d][c] for d in h];y=by[t][c];hm=(y-median(hist))*100 if ok else None;hc=(y-max(hist))*100 if ok else None;age=ix[t]-ix[h[-1]] if h else None;gap=(val[t,c][0]-val[t,c][1])*100 if (t,c) in val else None
    py=vv=dg=None
    if (s,c) in val and (t,c) in val:py=(val[t,c][0]-val[s,c][0])*100;vv=(val[t,c][1]-val[s,c][1])*100;dg=py-vv
    q=[(d,y) for d,y in histories[c] if d in ds];assert [d for d,y in q]==h;ok2=len(q)>=2 and 'UNKNOWN' not in am[t,c].values() and all(am[d,c]==am[t,c] for d,y in q);assert ok==ok2
    assert near(hm,(wide.loc[t,c]-median(y for d,y in q))*100 if ok2 else None) and near(hc,(wide.loc[t,c]-max(y for d,y in q))*100 if ok2 else None)
    assert near(gap,(vm[t,c]['py']-vm[t,c]['v'])*100 if (t,c) in vm else None)
    if (s,c) in vm and (t,c) in vm:
        p2=(vm[t,c]['py']-vm[s,c]['py'])*100;v2=(vm[t,c]['v']-vm[s,c]['v'])*100;assert near(py,p2) and near(vv,v2) and near(dg,p2-v2)
    else:assert py is vv is dg is None
    rows.append(dict(**r,history_n=len(h),history_age=age,history_ok=ok,hist_median_gap=hm,hist_conservative_gap=hc,valuation_gap=gap,paired_dy=py,valuation_change=vv,gap_change=dg,peer_residual=p.base_residual if pd.notna(p.base_residual) else None))
assert len(rows)==5965 and len({(r['end'],r['code']) for r in rows})==5965
with (out/'references_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def cls(v):return 'unknown' if v is None else 'high' if v>=5 else 'low' if v<=-5 else 'near'
for co in ['old','increment']:
    q=[r for r in rows if r['cohort']==co];print(co,'N',len(q),'history coverage',sum(r['history_ok'] for r in q),'val coverage',sum(r['valuation_gap'] is not None for r in q),'paired endpoints',sum(r['gap_change'] is not None for r in q),'history and val',sum(r['history_ok'] and r['valuation_gap'] is not None for r in q));print('hist vs val',Counter((cls(r['hist_conservative_gap']),cls(r['valuation_gap'])) for r in q));print('history median vs conservative',Counter((cls(r['hist_median_gap']),cls(r['hist_conservative_gap'])) for r in q));print('gap down without paired yield down',sum(r['gap_change'] is not None and r['gap_change']<D('-.5') and r['paired_dy']>=D('-.5') for r in q))
print('PASS 5965 historical references, paired valuation and decomposition checks')
