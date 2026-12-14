"""Independent pandas replay using R01 raw-data verifier; private tables only."""
import runpy,sys
from pathlib import Path
import pandas as pd
archive,out,r01out,*files=sys.argv[1:];out=Path(out)
sys.argv=['check',archive,r01out,*files]
z=runpy.run_path(str(Path(__file__).resolve().parent.parent/'r01'/'check_lab03_r01.py'))
a,x,wide,days,windows=(z[k] for k in ('a','x','wide','days','WINDOWS'))
def band(v):return pd.cut(v,[-float('inf'),1,3,5,float('inf')],labels=['<=1','1-3','3-5','>5']).astype(str)
t=pd.to_numeric(x.term.str[:-1]);x['term_year']=t.where(x.term.str.endswith('Y'),t/365.25)
d=x.groupby(['day','code']).agg(dur=('dur','median'),term=('term_year','median'),lo=('dur','min'),hi=('dur','max')).reset_index();a=a.merge(d,on=['day','code'],validate='one_to_one');a['db']=band(a.dur);a['tb']=band(a.term)
q=pd.read_csv(out/'quality.csv').set_index(['cohort','metric']);expected={}
for co,b in [('old',a[a.day.between('2026-10-08','2026-12-04')]),('new',a[a.day.gt('2026-12-04')])]:
    for k,n in [('all',len(b)),('band_diff',b.tenor.ne(b.db).sum()),('term_unknown',b.tenor.eq('UNKNOWN').sum()),('dur_above_term_025',(b.dur-b.term).gt(.25).sum()),('dur_range_gt025',(b.hi-b.lo).gt(.25).sum())]:expected[co,k]=n
    for (t,u),n in b.groupby(['tb','db']).size().items():expected[co,'cross:'+t+':'+u]=n
assert q.n.to_dict()==expected
keys=['window','stage','start','end','code'];p=pd.read_csv(out/'pairs_PRIVATE.csv',dtype={'code':str,'active':str}).set_index(keys);g=pd.read_csv(out/'groups.csv',dtype={'group':str}).set_index(['window','stage','start','end','level','group','db']);assert p.index.is_unique and g.index.is_unique
pc=gc=0
for w,ref,stress,last in windows:
    for stage,s,t in ([('pressure',ref,stress),('repair',stress,last)] if stress else [('increment',ref,last)]):
        ds=[d for d in days if s<d<=t];anchor=a[a.day.eq(s)].set_index('code');seen=wide.loc[ds].notna().any()
        for end in sorted({ds[0],t}):
            b=anchor.copy();b['dy']=((wide.loc[end,b.index]-b.y)*100).round(10);b['loss']=b.dur*b.dy;matched=b[b.dy.notna()]
            r=p.loc[w,stage,s,end];assert set(r.index)==set(matched.index);r=r.reindex(matched.index)
            for field in ('rating','market','tenor','db','active'):assert r[field].equals(matched[field])
            for field in ('dur','term','dy','loss','anchor_y'):
                target=matched['y' if field=='anchor_y' else field];assert (r[field]-target).abs().max()<1e-8
            pc+=len(r)
            for level,fields in [('all',[]),('rating',['rating']),('market',['rating','market']),('active',['rating','market','active'])]:
                v=b[~b[fields].eq('UNKNOWN').any(axis=1)].copy();v['group']=v[fields].agg('|'.join,axis=1) if fields else 'ALL'
                for (key,db),u in v.groupby(['group','db']):
                    h=u[u.dy.notna()];row=g.loc[w,stage,s,end,level,key,db]
                    expected=[len(u),int(seen.loc[u.index].sum()),len(h),h.dy.median(),h.loss.median(),h.dur.median()]
                    for field,value in zip(['pool','seen','matched','median_dy','median_loss','median_dur'],expected):assert pd.isna(row[field]) if pd.isna(value) else abs(row[field]-value)<1e-8
                    gc+=1
assert pc==len(p)==766 and gc==len(g)==1766
print('PASS: 24 duration-quality rows, 766 exact-endpoint pairs, 1766 groups')
