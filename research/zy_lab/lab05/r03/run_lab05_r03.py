"""R03: peer strictness and regional concentration; issuer identity not inferred."""
import sys,runpy,csv,io,re,datetime as dt
from pathlib import Path
from decimal import Decimal as D
from collections import defaultdict,Counter
from statistics import median
import pandas as pd
import numpy as np
prior,archive,frozen,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);out.mkdir(parents=True,exist_ok=True)
sys.argv=['r01',archive,str(out/'rebuild_r01'),*files];z=runpy.run_path(prior);by,wide,x,texts,targets=(z[k] for k in ['by','wide','x','texts','rows'])
cols={'rating':'主体评级','market':'所属交易市场','kind':'债券类型','urban':'是否城投','province':'省份'};fields=list(cols);na={'','--','None','nan','N/A','NA','NULL','null'}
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
meta={k:(median(v[0] for v in rs),*[uniq(v[j] for v in rs) for j in range(1,6)]) for k,rs in raw.items()}
x=x.rename(columns={v:k for k,v in cols.items()}).copy()
for k in fields:x[k]=x[k].fillna('').str.strip().replace(list(na),pd.NA)
g=x.groupby(['day','code']);a=g.dur.median().to_frame().join(g[fields].first().where(g[fields].nunique().eq(1),'UNKNOWN'));a['db']=pd.cut(a.dur,[-np.inf,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']).astype(str)
assert set(meta)==set(a.index)
for k,u,*v in a[['dur',*fields,'db']].itertuples():assert abs(float(meta[k][0])-u)<1e-8 and tuple(v[:-1])==meta[k][1:] and v[-1]==band(meta[k][0])
old=pd.read_csv(frozen,dtype={'code':str}).set_index(['end','code']);assert old.index.is_unique and len(old)==len(targets)==5965
levels=['base','region','yield10','both'];rows=[];cache={}
for r in targets:
    s,t,c=[r[k] for k in ['start','end','code']];key=(s,t)
    if key not in cache:
        ch={i:(by[t][i]-by[s][i])*100 for i in by[t].keys()&by[s].keys()};p=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();b=a.loc[s].loc[p.index];cache[key]=(ch,p,b.index.to_numpy(),b[[*fields,'db']].to_numpy(),b.dur.to_numpy(),wide.loc[s,b.index].to_numpy(),{i:j for j,i in enumerate(b.index)})
    ch,p,codes,attr,dur,y,loc=cache[key];m=meta[s,c];sets=[set() for _ in levels]
    for i in ch:
        if i==c:continue
        v=meta[s,i]
        if 'UNKNOWN' in m[1:5] or m[1:5]!=v[1:5] or band(m[0])!=band(v[0]) or abs(m[0]-v[0])>D('.25'):continue
        sets[0].add(i);reg=m[5]!='UNKNOWN' and m[5]==v[5];yg=abs(by[s][i]-by[s][c])*100<=10
        if reg:sets[1].add(i)
        if yg:sets[2].add(i)
        if reg and yg:sets[3].add(i)
    j=loc[c];v=attr[j];mask=(attr[:,:4]==v[:4]).all(axis=1)&(v[:4]!='UNKNOWN').all()&(attr[:,5]==v[5])&(np.round(np.abs(dur-dur[j]),10)<=.25);reg=(attr[:,4]==v[4])&(v[4]!='UNKNOWN');yg=np.round(np.abs(y-y[j])*100,10)<=10;masks=[mask,mask&reg,mask&yg,mask&reg&yg];q=dict(r)
    for level,ids,ms in zip(levels,sets,masks):
        assert ids==set(codes[ms])-{c};n=len(ids);med=median(ch[i] for i in ids) if n>=3 else None;med2=float(np.median(p.to_numpy()[ms&(codes!=c)])) if n>=3 else None;assert (med is None and med2 is None) or abs(float(med)-med2)<1e-8
        q.update({level+'_n':n,level+'_median':med,level+'_residual':r['dy']-med if med is not None else None})
    prev=old.loc[t,c];assert prev.start==s and prev.d025_n==q['base_n'] and ((pd.isna(prev.d025_median) and q['base_median'] is None) or abs(prev.d025_median-float(q['base_median']))<1e-8)
    count=Counter(meta[s,i][5] for i in sets[0] if meta[s,i][5]!='UNKNOWN');top=min(count,key=lambda k:(-count[k],k)) if count else '';rem={i for i in sets[0] if meta[s,i][5] not in ('UNKNOWN',top)};med=median(ch[i] for i in rem) if len(rem)>=3 else None
    count2=Counter(attr[loc[i],4] for i in codes[mask] if i!=c and attr[loc[i],4]!='UNKNOWN');assert count==count2;rem2=mask&(codes!=c)&(attr[:,4]!=top)&(attr[:,4]!='UNKNOWN');assert rem==set(codes[rem2]);assert med is None if rem2.sum()<3 else abs(float(med)-np.median(p.to_numpy()[rem2]))<1e-8
    q.update(provinces=len(count),top_province_n=count[top] if top else 0,remaining_n=len(rem),remaining_residual=r['dy']-med if med is not None else None);rows.append(q)
assert len(rows)==5965 and len({(r['end'],r['code']) for r in rows})==5965
with (out/'strict_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def cls(v):return 'unknown' if v is None else 'better' if v<=-5 else 'worse' if v>=5 else 'near'
for co in ['old','increment']:
    q=[r for r in rows if r['cohort']==co];b=[r for r in q if r['base_n']>=3];print(co,'total',len(q),'base',len(b),'single province',sum(r['provinces']==1 for r in b),'top at least half',sum(2*r['top_province_n']>=r['base_n'] for r in b),'remaining3',sum(r['remaining_n']>=3 for r in b))
    for level in levels[1:]+['remaining']:
        print(level,'cross',dict(Counter((cls(r['base_residual']),cls(r[level+'_residual'])) for r in b)))
print('PASS 5965 endpoints; 4 exact peer sets and largest-province removal; frozen R02 strict counts/medians match')
