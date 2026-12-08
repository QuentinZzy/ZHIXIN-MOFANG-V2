import pandas as pd, numpy as np, glob, os
from pathlib import Path
p=Path('zxmf_v2_liquidity'); files=sorted(p.glob('*.csv'))
a=pd.concat([pd.read_csv(f,dtype=str).iloc[:,:22].assign(date=pd.Timestamp(f.stem[-10:])) for f in files],ignore_index=True)
a=a[a['是否城投'].eq('是')].copy(); a['bp']=pd.to_numeric(a['成交-中债(BP)'],errors='coerce'); a['code']=a['债券代码']; a['broker']=a['经纪商']; a['gvn']=a['方向'].eq('GVN'); a['validgvn']=a.gvn&a.bp.notna(); a['gvnbp']=a.bp.where(a.gvn); a=a[a.date.dt.dayofweek<5].copy()
dates=sorted(a.date.unique()); events=[('E1','2026-10-30','2026-11-02'),('E2','2026-11-12','2026-11-16'),('E3','2026-11-25','2026-11-27')]
print('rows',len(a),'dates',len(dates),'bonds',a.code.nunique(),'valid GVN',a.validgvn.sum(),'GVN',a.gvn.sum())
allres=[]
for name,start,end in events:
 start,end=pd.Timestamp(start),pd.Timestamp(end); before=[d for d in dates if d<start][-20:]; before5=before[-5:]; stress=[d for d in dates if start<=d<=end]; post=[d for d in dates if d>end][:5];
 b=a[a.date.isin(before)]; s=a[a.date.isin(stress)]; f=a[a.date.isin(post)];
 base=b.groupby('code').agg(base_days=('date','nunique'),base_brokers=('broker','nunique'),base_records=('date','size'),name=('债券简称','last'),rating=('主体评级','last'),province=('省份','last'),type=('债券类型','last'))
 base['base5_days']=b[b.date.isin(before5)].groupby('code').date.nunique();base['base5_days']=base.base5_days.fillna(0)
 base['base_gvn_bp']=b[b.gvn].groupby('code').gvnbp.median();base['base_gvn_days']=b[b.validgvn].groupby('code').date.nunique()
 st=s.groupby('code').agg(stress_days=('date','nunique'),stress_brokers=('broker','nunique'),stress_records=('date','size'),stress_gvn_bp=('gvnbp','median'),stress_gvn_n=('validgvn','sum'))
 z=base.join(st);z['event']=name; z['stress_window_days']=len(stress);z['base_window_days']=len(before);z['post_window_days']=len(post)
 for col in ['stress_days','stress_brokers','stress_records','stress_gvn_n']:z[col]=z[col].fillna(0)
 z['observed']=z.stress_days.gt(0);z['has_gvn']=z.stress_gvn_n.gt(0);z['stress_day_rate']=z.stress_days/len(stress);z['base5_rate']=z.base5_days/5; z['rate_change']=z.stress_day_rate-z.base5_rate;z['post_days']=f.groupby('code').date.nunique().reindex(z.index).fillna(0);z['post_first_day']=f.groupby('code').date.min().map({d:i+1 for i,d in enumerate(post)});z['post_observed']=z.post_days.gt(0);z['post_gvn_bp']=f.groupby('code').gvnbp.median();z['stress_change_bp']=z.stress_gvn_bp-z.base_gvn_bp
 z['freq_group']=pd.cut(z.base_days,[0,1,3,6,20],labels=['1','2-3','4-6','7+']); z['broker_group']=pd.cut(z.base_brokers,[0,1,2,6],labels=['1','2','3+']); z['above10']=z.stress_gvn_bp.ge(10).where(z.has_gvn);z['pre5_active']=z.base5_days.gt(0);allres.append(z.reset_index())
 print(name,'pre',len(before),'stress',len(stress),'post',len(post),'base',len(z),'stress codes',s.code.nunique(),'new',len(set(s.code)-set(b.code)),'base & stress',z.observed.sum())
 print(z.groupby('freq_group',observed=True).agg(n=('observed','size'),obs=('observed','mean'),gvn=('has_gvn','mean'),costn=('has_gvn','sum'),cost=('stress_gvn_bp','median'),hi=('above10','mean'),brokers=('base_brokers','median'),post=('post_observed','mean')).round(3).to_string())
 print('matched delta',z.loc[z.base_gvn_days.ge(2)&z.has_gvn].groupby('freq_group',observed=True).stress_change_bp.agg(['count','median']).round(2).to_string())
 print('prior5 active',z[z.pre5_active].groupby('freq_group',observed=True).agg(n=('observed','size'),pre=('base5_rate','mean'),stress=('stress_day_rate','mean'),delta=('rate_change','mean')).round(3).to_string())
res=pd.concat(allres,ignore_index=True);print('POOL');print(res.groupby('freq_group',observed=True).agg(n=('observed','size'),obs=('observed','mean'),gvn=('has_gvn','mean'),costn=('has_gvn','sum'),cost=('stress_gvn_bp','median'),hi=('above10','mean'),post=('post_observed','mean')).round(3).to_string());print('brokers'); print(res.groupby(['freq_group','broker_group'],observed=True).agg(n=('observed','size'),obs=('observed','mean'),costn=('has_gvn','sum'),cost=('stress_gvn_bp','median')).round(3).to_string())
print('post for stress observed only');print(res[res.observed].groupby('freq_group',observed=True).agg(n=('observed','size'),post=('post_observed','mean'),first=('post_first_day','median'),cost=('post_gvn_bp','median')).round(3).to_string());print('7+ expensive',res[(res.base_days>=7)&(res.stress_gvn_bp>=20)].sort_values('stress_gvn_bp',ascending=False)[['event','code','name','base_days','base_brokers','stress_days','stress_gvn_n','stress_gvn_bp','post_days']].head(10).to_string(index=False));print('7+ absent',res[(res.base_days>=7)&~res.observed][['event','code','name','base_days','base_brokers','post_days']].sort_values('base_days',ascending=False).head(10).to_string(index=False));res.to_csv('ZXMF_V2_专题二_个券事件实验.csv',index=False,encoding='utf-8-sig')
