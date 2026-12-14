"""Independent pandas replay; R01 private summaries required as separate input."""
import sys, runpy
from pathlib import Path
import pandas as pd
archive,out,r01out,*files=sys.argv[1:];out=Path(out)
sys.argv=['check',archive,r01out,*files]
z=runpy.run_path(str(Path(__file__).resolve().parent.parent/'r01'/'check_lab03_r01.py'))
a,wide,days,windows=(z[k] for k in ('a','wide','days','WINDOWS'))
levels=[('rating',[]),('tenor',['tenor']),('market',['tenor','market']),('active',['tenor','market','active'])]
keys=['window','stage','start','end','level','group'];r=pd.read_csv(out/'strata.csv',dtype={'group':str}).set_index(keys);assert r.index.is_unique
count=0
for w,ref,stress,last in windows:
    for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
        ds=[d for d in days if s<d<=t];anchor=a[a.day.eq(s)&a.rating.isin(['AAA','AA+'])].set_index('code');seen=wide.loc[ds].notna().any()
        for level,fields in levels:
            b=anchor.copy();b['key']=b[fields].agg('|'.join,axis=1) if fields else 'ALL';b=b[~b[fields].eq('UNKNOWN').any(axis=1)]
            for key,g in b.groupby('key'):
                for end in sorted({ds[0],t}):
                    row=r.loc[w,stage,s,end,level,key]
                    for label,rating in [('aaa','AAA'),('aap','AA+')]:
                        ids=g[g.rating.eq(rating)].index;v=((wide.loc[end,ids]-wide.loc[s,ids])*100).round(10).dropna()
                        expected=[len(ids),int(seen.loc[ids].sum()),len(v),int(v.gt(.5).sum()),int(v.abs().le(.5).sum()),int(v.lt(-.5).sum()),v.median(),wide.loc[s,v.index].median()]
                        for field,val in zip(['pool','seen','matched','up','flat','down','median','anchor_y'],expected):
                            actual=row[label+'_'+field];assert pd.isna(actual) if pd.isna(val) else abs(actual-val)<1e-8,(key,field,actual,val)
                    count+=1
assert count==len(r)==776
print('PASS 776 rating strata-endpoint rows, 16 numeric fields per row')
