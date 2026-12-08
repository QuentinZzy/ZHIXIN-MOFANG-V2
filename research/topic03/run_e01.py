"""E01 frozen calculations (2026-12-04). No prediction or network access."""
import argparse, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', type=Path, required=True, help='Authorized CSV directory, including history dates')
parser.add_argument('--out-dir', type=Path, required=True, help='Local output outside public repository')
args=parser.parse_args()
P=args.out_dir.resolve()
P.mkdir(parents=True,exist_ok=True)
# Only dates included in V1.0 freeze; identical duplicates permitted, conflicts rejected.
manifest=pd.read_csv(Path(__file__).with_name('input_manifest.csv'),dtype=str)
expected=dict(zip(manifest.date,manifest.sha256))
bydate={}
for f in sorted(args.data_dir.glob('*.csv')):
    m=re.search(r'\d{4}-\d{2}-\d{2}', f.name)
    if not m or m[0] not in expected: continue
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    if digest!=expected[m[0]]: raise ValueError(f'Frozen input hash mismatch: {f.name}')
    bydate.setdefault(m[0],f)
missing=set(expected)-set(bydate)
if missing: raise ValueError(f'Missing frozen dates: {sorted(missing)}')
def read(dates):
    return pd.concat([pd.read_csv(bydate[d],dtype=str).iloc[:,:22].assign(date=d) for d in dates],ignore_index=True)
a=read(sorted(d for d in expected if d>='2026-10-08'))
h=read(sorted(d for d in expected if d<'2026-10-08'))
a=a.rename(columns={'债券代码':'code','债券简称':'name','主体评级':'rating','省份':'prov','地市':'city','债券类型':'type','方向':'side','更新时间':'time','是否城投':'lg','所属交易市场':'market','经纪商':'broker','到期日':'maturity','剩余期限':'tenor','成交价':'y','中债估值':'v','估值修正久期（中债）':'dur','成交-中债(BP)':'bp'});h=h.rename(columns={'债券代码':'code'});a['y']=pd.to_numeric(a.y,errors='coerce');a['dur']=pd.to_numeric(a.dur,errors='coerce');a['v']=pd.to_numeric(a.v,errors='coerce');a['bp']=pd.to_numeric(a.bp,errors='coerce');v=a[a.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&a.y.gt(0)&a.dur.gt(0)].copy()
windows=[('10-20','10-27','10-28','10-29','10-30','11-02','11-03','11-06'),('11-03','11-06','11-09','11-13','11-16','11-16','11-17','11-20'),('11-17','11-20','11-23','11-25','11-26','11-27','11-30','12-04')];w=[tuple('2026-'+s for s in x) for x in windows];hist=pd.concat([a[['date','code']],h[['date','code']]],ignore_index=True)
def sel(df,l,r):return df[df.date.between(l,r)]
def base(l,r):
 z=sel(v,l,r);b=z.sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code')[['name','rating','prov','city','type','lg','market','maturity','tenor']].join(z.groupby('code').agg(y0=('y','median'),d0=('dur','median'),v0=('v','median')));ds=sorted(hist.loc[hist.date<=r,'date'].unique())[-20:];act=hist[hist.date.isin(ds)].groupby('code').date.nunique();b['days20']=act.reindex(b.index).fillna(0);b['act']=pd.cut(b.days20,[0,1,3,np.inf],labels=['1','2-3','4+']).astype(object);b['db']=pd.cut(b.d0,[0,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']).astype(object);b['yb']=pd.cut(b.y0,[0,1.5,1.7,1.8,2,2.5,np.inf],right=False,labels=['<1.5','1.5-1.7','1.7-1.8','1.8-2','2-2.5','>=2.5']).astype(object);return b
bs=[base(*x[:2]) for x in w];print('base',list(map(len,bs)));print('groups',bs[0].yb.value_counts());
def stage(b,l,r):
 raw=sel(a,l,r);z=sel(v,l,r);m=z.groupby('code').agg(y1=('y','median'),days=('date','nunique'),records=('y','size'));m['gvn']=z[z.side=='GVN'].groupby('code').size();m['tkn']=z[z.side=='TKN'].groupby('code').size();m[['gvn','tkn']]=m[['gvn','tkn']].fillna(0);q=b.join(m);q['any']=q.index.isin(raw.code);q['loss']=q.d0*(q.y1-q.y0)*100;q['dy']=(q.y1-q.y0)*100;return q
rows=[];allstage={}
for pool in ['fixed','rolling']:
 for i,x in enumerate(w):
  b=bs[0 if pool=='fixed' else i]
  for s,(l,r) in zip(['warning','shock','repair'],[x[2:4],x[4:6],x[6:8]]):
   q=stage(b,l,r);allstage[(pool,i+1,s)]=q
   for dim in ['rating','prov','city','db','type','yb','act']:
    for g,t in q.groupby(dim,dropna=False,observed=True):
     m=t[t.loss.notna()];rows.append(dict(pool=pool,round=i+1,stage=s,dimension=dim,group=g,base_bonds=len(t),matched_bonds=len(m),any_trade_bonds=int(t['any'].sum()),any_trade_no_valid_price_bonds=int(t['any'].sum()-len(m)),no_observed_trade_bonds=int((~t['any']).sum()),coverage_pct=100*len(m)/len(t),any_trade_coverage_pct=100*t['any'].mean(),loss_median_price_bp=m.loss.median(),loss_p90_price_bp=m.loss.quantile(.9),yield_change_median_bp=m.dy.median(),mean_valid_trade_days_matched=m.days.mean(),observed_GVN_records=m.gvn.sum(),observed_TKN_records=m.tkn.sum(),valid_price_records=m.records.sum(),small_sample_lt10=len(m)<10))
new=pd.DataFrame(rows)
for k,q in allstage.items():print(k,len(q),q.loss.count(),q['any'].sum(),round(q.loss.median(),2),round(q.loss.quantile(.9),2))
# candidate pool and path daily median
b=bs[0];post=v[v.date>'2026-10-27'];daily=post.groupby(['code','date']).agg(y=('y','median'),n=('y','size'),v=('v','median')).reset_index().merge(b[['d0','y0']],left_on='code',right_index=True);daily['loss']=daily.d0*(daily.y-daily.y0)*100;daily['dy']=(daily.y-daily.y0)*100;metrics=daily.groupby('code').agg(post_days=('date','nunique'),max_loss=('loss','max'),max_abs_dy=('dy',lambda s:s.abs().max()),max_dy=('dy','max'),last_date=('date','max'));p=b.join(metrics);p['shock_count']=sum(allstage[('fixed',i,'shock')].loss.notna().astype(int) for i in [1,2,3]);p['end_loss']=allstage[('fixed',3,'repair')].loss;p['end_dy']=allstage[('fixed',3,'repair')].dy;p['end_y']=p.y0+p.end_dy/100
for i in [1,2,3]:
 for s in ['shock','repair']:
  p[f'{s}{i}_loss']=allstage[('fixed',i,s)].loss;p[f'{s}{i}_dy']=allstage[('fixed',i,s)].dy
c=p[p.end_loss.notna()&p.shock_count.ge(2)&p.post_days.ge(4)].copy()
c['low']=c.max_loss.le(50)
# Observed post-baseline trades only. Neither dates nor GVN imply filled orders.
c['gvn_days']=post[post.side.eq('GVN')].groupby('code').date.nunique().reindex(c.index).fillna(0).astype(int)
c['tkn_days']=post[post.side.eq('TKN')].groupby('code').date.nunique().reindex(c.index).fillna(0).astype(int)
c['broker_n']=post.groupby('code').broker.nunique().reindex(c.index).fillna(0).astype(int)
c['valid_records']=post.groupby('code').size().reindex(c.index).fillna(0).astype(int)
c['max_dy_abs']=c.max_abs_dy
c['last_price']=daily.sort_values('date').drop_duplicates('code',keep='last').set_index('code').y.reindex(c.index)
c['profile']=np.select([c.low & c.max_abs_dy.le(20) & c.d0.le(1),c.low & c.max_abs_dy.le(20),c.low,~c.low & c.max_abs_dy.le(30) & c.d0.gt(2)],['双重防御线索','相对定价稳定+中久期','久期缓冲为主','久期放大为主线索'],default='定价压力/久期共同作用')
print('Aggregate rows:',len(new),'profiles:',len(c),'low loss:',int(c.low.sum()))

new.to_csv(P/'ZXMF_V2_E01_aggregate_V1.0_corrected.csv',index=False,encoding='utf-8-sig',float_format='%.5f',lineterminator='\n');c.sort_values('max_loss').to_csv(P/'ZXMF_V2_E01_behavior_profiles.csv',encoding='utf-8-sig',float_format='%.5f',lineterminator='\n')
