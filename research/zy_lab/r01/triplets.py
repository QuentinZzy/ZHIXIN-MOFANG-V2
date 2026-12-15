"""Check return to pre-stress levels on three common observation dates."""
import pandas as pd,numpy as np
def triplets(a,curves):
    rows=[]
    for w,pre,s,ends in [('W1','2026-10-27','2026-11-02',['2026-11-03','2026-11-06']),('W2','2026-11-06','2026-11-16',['2026-11-17','2026-11-20']),('W3','2026-11-20','2026-11-27',['2026-11-30','2026-12-04'])]:
        start=a[(a.curve=='gov')&(a['mode']=='rolling')&(a.s==pre)].set_index('code')
        cv=curves[(curves.curve=='gov')&(curves.day==pre)].sort_values('term')
        for t in ends:
            g=a[(a.curve=='gov')&(a.wave==w)&(a.t==t)].dropna(subset=['spread']).join(start[['y']].rename(columns={'y':'y0'}),on='code',how='inner')
            cv1=curves[(curves.curve=='gov')&(curves.day==s)].sort_values('term')
            def ref(c,day):return np.interp((g.mat-pd.Timestamp(day)).dt.days/365.25,c.term,c.y,left=np.nan,right=np.nan)
            g['shock_base']=100*(ref(cv1,s)-ref(cv,pre));g['shock_credit']=100*(g.y-g.y0)
            z=g[(g.shock_base>.5)&(g.shock_credit>.5)]
            r=z.shock_base+z.benchmark<=.5;c=z.shock_credit+z.dy<=.5
            rows.append([w,pre,s,t,len(g),len(z),sum(r&c),sum(r&~c),sum(~r&c),sum(~r&~c)])
    return pd.DataFrame(rows,columns='wave pre stress end matched both_shocked both_recovered only_base only_credit neither'.split())
