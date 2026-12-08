import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import spearmanr
P=Path('.'); r=pd.read_csv(P/'ZXMF_V2_专题二_个券事件实验.csv'); a=pd.concat([pd.read_csv(f,dtype=str).iloc[:,:22].assign(date=pd.Timestamp(f.stem[-10:])) for f in sorted((P/'zxmf_v2_liquidity').glob('*.csv'))],ignore_index=True);a=a[a['是否城投'].eq('是') & (a.date.dt.dayofweek<5)].copy();a['code']=a['债券代码']; a['bp']=pd.to_numeric(a['成交-中债(BP)'],errors='coerce'); a['y']=pd.to_numeric(a['成交价'],errors='coerce'); a['val']=pd.to_numeric(a['中债估值'],errors='coerce'); a['duration']=pd.to_numeric(a['估值修正久期（中债）'],errors='coerce'); a['tenor']=a['剩余期限'].str.extract(r'^\s*(\d+(?:\.\d+)?)[YD]')[0].astype(float);a.loc[a['剩余期限'].str.match(r'^\s*\d+(?:\.\d+)?D',na=False),'tenor']/=365;a['embedded']=a['剩余期限'].str.contains('+',regex=False,na=False);a['gvnbp']=a.bp.where(a['方向'].eq('GVN'));a['gvny']=a.y.where(a['方向'].eq('GVN'));a['gvnval']=a.val.where(a['方向'].eq('GVN'))
events={'E1':('2026-10-30','2026-11-02'),'E2':('2026-11-12','2026-11-16'),'E3':('2026-11-25','2026-11-27')};dates=sorted(a.date.unique()); xs=[]
for e,(s,t) in events.items():
 s,t=pd.Timestamp(s),pd.Timestamp(t);pre=[d for d in dates if d<s][-20:]; w=a[a.date.isin(pre)].sort_values(['date','更新时间']); last=w.drop_duplicates('code',keep='last').set_index('code'); st=a[a.date.between(s,t)];g=st.groupby('code').agg(stress_gvn_days=('date',lambda x: x[st.loc[x.index,'gvnbp'].notna()].nunique()),stress_gvny=('gvny','median'),stress_gvnval=('gvnval','median')); b=w.groupby('code').agg(base_gvny=('gvny','median'),base_gvnval=('gvnval','median')); x=last[['tenor','duration','embedded']].join(g).join(b).reset_index();x['event']=e;xs.append(x)
r=r.merge(pd.concat(xs),on=['code','event'],how='left',validate='1:1');r['tenor_group']=pd.cut(r.tenor,[0,1,2,3,5,100],labels=['<=1','1-2','2-3','3-5','>5'],include_lowest=True);r['highbroker']=r.base_brokers>=3;r['stress_gvn_days']=r.stress_gvn_days.fillna(0);r['obsint']=r.observed.astype(int)
print('tenor coverage',r.tenor.notna().sum(), 'embedded',r.embedded.sum());
for c in ['tenor_group','rating','type','event']:
 print('\n',c);print(r.groupby(c,observed=True).agg(n=('code','size'),obs=('observed','mean'),costn=('has_gvn','sum'),cost=('stress_gvn_bp','median')).round(3).to_string())
# exact strata same event, province, rating, type, tenor bin, base days; base records optional
u=r[r.base_days.isin([2,3]) & r.rating.isin(['AAA','AA+','AA']) & r.tenor_group.notna() & r.province.notna() & r.type.notna()].copy()
def match(df,keys):
 g=df.groupby(keys+['highbroker'],observed=True).agg(n=('code','size'),obs=('obsint','mean'),costn=('has_gvn','sum'),cost=('stress_gvn_bp','mean')).unstack('highbroker').dropna(subset=[('n',False),('n',True)])
 n0=g['n'][False];n1=g['n'][True];w=np.minimum(n0,n1);d=g['obs'][True]-g['obs'][False];print('match',len(g),'N',int(n0.sum()),int(n1.sum()),'weight',int(w.sum()),'obs',np.average(g['obs'][False],weights=w),np.average(g['obs'][True],weights=w),'diff',np.average(d,weights=w));v=g.dropna(subset=[('cost',False),('cost',True)]);ww=np.minimum(v['costn'][False],v['costn'][True]);print('cost strata',len(v),'N',v['costn'].sum().to_dict(),'weighted mean cost',np.average(v['cost'][False],weights=ww) if len(v) else None,np.average(v['cost'][True],weights=ww) if len(v) else None);return g
keys=['event','province','rating','type','tenor_group','base_days'];m=match(u,keys); m.to_csv(P/'ZXMF_V2_专题二_同类匹配实验.csv',encoding='utf-8-sig');print('sensitivity base records exact');match(u,keys+['base_records']);
for e in events:
 print(e);match(u[u.event.eq(e)],keys)
# pair same bonds eligible for both event windows
from itertools import combinations
for e1,e2 in combinations(events,2):
 x=r[r.event.eq(e1)].merge(r[r.event.eq(e2)],on='code',suffixes=('_1','_2'));o1=x.observed_1;o2=x.observed_2;both=x[x.has_gvn_1 & x.has_gvn_2];print('pair',e1,e2,'n',len(x),'both obs',sum(o1&o2),'obs1',o1.sum(),'obs2',o2.sum(),'p2|1',o2[o1].mean(),'p2|not1',o2[~o1].mean(),'both cost',len(both),'rho',spearmanr(both.stress_gvn_bp_1,both.stress_gvn_bp_2).statistic if len(both)>2 else None,'low1',sum(both.stress_gvn_bp_1<10),'lowboth',sum((both.stress_gvn_bp_1<10)&(both.stress_gvn_bp_2<10)),'highboth',sum((both.stress_gvn_bp_1>=10)&(both.stress_gvn_bp_2>=10)));print('both 2+ gvn days',len(both[(both.stress_gvn_days_1>=2)&(both.stress_gvn_days_2>=2)]))
x=r.pivot(index='code',columns='event',values='observed').dropna();print('all3 eligible',len(x),'count',x.sum(axis=1).value_counts().to_dict());q=r.pivot(index='code',columns='event',values='stress_gvn_bp').dropna();print('all3 costs',len(q));print(q.to_string());
print('cost stress vs base with 2 dates',r[(r.base_gvn_days>=2)&(r.stress_gvn_days>=2)][['stress_change_bp','base_gvny','stress_gvny','base_gvnval','stress_gvnval']].describe().to_string());
r.to_csv(P/'ZXMF_V2_专题二_第二轮个券明细.csv',index=False,encoding='utf-8-sig')
