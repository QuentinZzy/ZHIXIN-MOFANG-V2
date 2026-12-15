"""Independent pandas regional contrasts, after verifying R03 raw-data pairs."""
import runpy,sys
from pathlib import Path
import pandas as pd
archive,out,r03out,r01out,*files=sys.argv[1:];out=Path(out)
sys.argv=['check',archive,r03out,r01out,*files]
z=runpy.run_path(str(Path(__file__).resolve().parent.parent/'r03'/'check_lab03_r03.py'))
x=z['x'].copy();a=z['a'];wide=z['wide'];windows=z['windows'];days=z['days']
fields=['province','city','district','urban'];x=x.rename(columns={'地市':'city','区县':'district'});na=['','--','None','nan','N/A','NA','NULL','null']
for k in fields:x[k]=x[k].fillna('').str.strip().replace(na,pd.NA)
g=x.groupby(['day','code']);n=g[fields].nunique();geo=g[fields].first().where(n.eq(1),'UNKNOWN');n=n.reset_index();n=n[n.day.ge('2026-10-08')];n['cohort']=n.day.map(lambda d:'old' if d<='2026-12-04' else 'new');quality={}
for co,b in n.groupby('cohort'):
    for k in fields:
        for s,v in [('known',b[k].eq(1).sum()),('missing',b[k].eq(0).sum()),('conflict',b[k].gt(1).sum())]:
            if v:quality[co,k,s]=v
assert pd.read_csv(out/'quality.csv').set_index(['cohort','field','status']).n.to_dict()==quality
tab=pd.read_csv(out/'contrasts.csv').set_index(['window','stage','start','end','level','group','province']);assert tab.index.is_unique
count=0
for w,ref,stress,last in windows:
    for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
        ds=[d for d in days if s<d<=t];anchor=a[a.day.eq(s)].set_index('code').drop(columns=['province','urban']).join(geo.loc[s][['province','city','urban']]);anchor['anchor_y']=anchor.y
        for end in sorted({ds[0],t}):
            b=anchor.copy();b['dy']=((wide.loc[end,b.index]-b.y)*100).round(10);b=b[b.dy.notna()];b['loss']=b.dur*b.dy
            for level,cols in [('all',[]),('rating_market_db',['rating','market','db']),('active',['rating','market','db','active']),('urban',['rating','market','db','active','urban'])]:
                v=b[b.province.ne('UNKNOWN')&~b[cols].eq('UNKNOWN').any(axis=1)].copy();v['group']=v[cols].agg('|'.join,axis=1) if cols else 'ALL'
                for key,st in v.groupby('group'):
                    for province,u in st.groupby('province'):
                        rest=st[st.province.ne(province)]
                        if min(len(u),len(rest))<2:continue
                        cc=u[u.city.ne('UNKNOWN')].city.value_counts();top=sorted(cc.index,key=lambda k:(-cc[k],k))[0] if len(cc) else '';rem=u[~u.city.isin([top,'UNKNOWN'])];row=tab.loc[w,stage,s,end,level,key,province]
                        expected={'n':len(u),'other_n':len(rest),'other_provinces':rest.province.nunique(),'dy':u.dy.median(),'other_dy':rest.dy.median(),'loss':u.loss.median(),'other_loss':rest.loss.median(),'city_known':cc.sum(),'city_count':len(cc),'top_city_n':cc[top] if len(cc) else 0,'remain_n':len(rem),'remain_dy':rem.dy.median(),'remain_loss':rem.loss.median(),'anchor_y':u.anchor_y.median(),'other_anchor_y':rest.anchor_y.median(),'dur':u.dur.median(),'other_dur':rest.dur.median()}
                        for f,vv in expected.items():assert pd.isna(row[f]) if pd.isna(vv) else abs(row[f]-vv)<1e-8,(w,stage,end,level,key,province,f,row[f],vv)
                        count+=1
assert count==len(tab)==305
print('PASS 12 geography-quality rows, 305 regional contrasts, 17 numeric fields')
