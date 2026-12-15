"""LAB05 R02: frozen R01 endpoints, nested peer references, independent checks."""
import sys,runpy,csv,io,re,datetime as dt
from pathlib import Path
from decimal import Decimal as D
from collections import defaultdict,Counter
from statistics import median
import pandas as pd
import numpy as np
prior,archive,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);out.mkdir(parents=True,exist_ok=True)
sys.argv=['r01',archive,str(out/'rebuild_r01'),*files];z=runpy.run_path(prior);by,wide,x,texts,targets=(z[k] for k in ['by','wide','x','texts','rows'])
fields=['rating','market','kind','urban'];cols=dict(zip(fields,['主体评级','所属交易市场','债券类型','是否城投']));na={'','--','None','nan','N/A','NA','NULL','null'}
raw=defaultdict(list)
for day,s in texts:
    if day not in wide.index:continue
    for r in csv.DictReader(io.StringIO(s)):
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        raw[day,c].append((u,*[r[col].strip() for col in cols.values()]))
def uniq(v):
    s=set(v)-na;return next(iter(s)) if len(s)==1 else 'UNKNOWN'
def band(u):return '<=1' if u<=1 else '1-3' if u<=3 else '3-5' if u<=5 else '>5'
meta={k:(median(v[0] for v in rs),*[uniq(v[j] for v in rs) for j in range(1,5)]) for k,rs in raw.items()}
x=x.rename(columns={v:k for k,v in cols.items()}).copy()
for k in fields:x[k]=x[k].fillna('').str.strip().replace(list(na),pd.NA)
g=x.groupby(['day','code']);a=g.dur.median().to_frame().join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str)
assert set(meta)==set(a.index)
for k,u,ra,ma,ki,ur,db in a[['dur',*fields,'db']].itertuples():
    v=meta[k];assert abs(float(v[0])-u)<1e-8 and (ra,ma,ki,ur)==v[1:] and db==band(v[0])
def same(a,b,n):return 'UNKNOWN' not in a[1:n+1] and a[1:n+1]==b[1:n+1]
levels=['broad','full','d050','d025'];outrows=[];cache={}
for r in targets:
    s,t,c=[r[k] for k in ['start','end','code']];key=(s,t)
    if key not in cache:
        ch={i:(by[t][i]-by[s][i])*100 for i in by[t].keys()&by[s].keys()};p=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();b=a.loc[s].loc[p.index];cache[key]=(ch,p,b.index.to_numpy(),b[['rating','market','db','kind','urban']].to_numpy(),b.dur.to_numpy(),{i:j for j,i in enumerate(b.index)})
    ch,p,codes,attr,dur,loc=cache[key];m=meta[s,c];sets=[set() for _ in levels]
    for i in ch:
        if i==c:continue
        v=meta[s,i]
        if same(m,v,2) and band(m[0])==band(v[0]):
            sets[0].add(i)
            if same(m,v,4):
                sets[1].add(i)
                if abs(m[0]-v[0])<=D('.5'):sets[2].add(i)
                if abs(m[0]-v[0])<=D('.25'):sets[3].add(i)
    j=loc[c];v=attr[j];mask=(attr[:,:3]==v[:3]).all(axis=1)&(v[:3]!='UNKNOWN').all();full=mask&(attr[:,3:]==v[3:]).all(axis=1)&(v[3:]!='UNKNOWN').all();diff=np.round(np.abs(dur-dur[j]),10);masks=[mask,full,full&(diff<=.5),full&(diff<=.25)];q=dict(r)
    for level,ids,mask in zip(levels,sets,masks):
        ids2=set(codes[mask])-{c};assert ids==ids2
        n=len(ids);med=median(ch[i] for i in ids) if n>=3 else None;med2=float(np.median(p.to_numpy()[mask & (codes!=c)])) if n>=3 else None
        assert (med is None and med2 is None) or abs(float(med)-med2)<1e-8
        q.update({level+'_n':n,level+'_median':med,level+'_residual':r['dy']-med if med is not None else None})
    q['full_known']='UNKNOWN' not in m[1:];q['dur']=m[0];outrows.append(q)
assert len(outrows)==5965 and len({(r['end'],r['code']) for r in outrows})==5965
with (out/'peers_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(outrows[0]));w.writeheader();w.writerows(outrows)
def cls(x):return 'unknown' if x is None else 'better' if x<=-5 else 'worse' if x>=5 else 'near'
for co in ['old','increment']:
    q=[r for r in outrows if r['cohort']==co];print(co,'N',len(q),'full_attr_known',sum(r['full_known'] for r in q))
    for level in levels:
        print(level,'coverage3',sum(r[level+'_n']>=3 for r in q),'coverage5',sum(r[level+'_n']>=5 for r in q),'cross',dict(Counter((cls(r['residual']),cls(r[level+'_residual'])) for r in q)))
print('PASS 5965 endpoints, 4 nested peer sets with exact member equality and medians')
