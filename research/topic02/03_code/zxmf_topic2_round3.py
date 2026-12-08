import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
a=pd.concat([pd.read_csv(f,dtype=str).iloc[:,:22].assign(date=pd.Timestamp(f.stem[-10:])) for f in sorted(Path(args.data).glob('*.csv'))],ignore_index=True); a=a[a['是否城投'].eq('是') & (a.date.dt.dayofweek<5)].copy();a=a.rename(columns={'债券代码':'code','债券简称':'name','经纪商':'broker','主体评级':'rating','省份':'province','债券类型':'type','所属交易市场':'market'}); a['y']=pd.to_numeric(a['成交价'],errors='coerce');a['v']=pd.to_numeric(a['中债估值'],errors='coerce');a['bp']=pd.to_numeric(a['成交-中债(BP)'],errors='coerce');a['tenor']=a['剩余期限'].str.extract(r'^\s*(\d+(?:\.\d+)?)[YD]')[0].astype(float);a.loc[a['剩余期限'].str.match(r'^\s*\d+(?:\.\d+)?D',na=False),'tenor']/=365;a['g']=a['方向'].eq('GVN');a['calc']=(a.y-a.v)*100;a['ok']=a.g & a.y.notna() & a.v.notna() & a.bp.notna() & (a.calc-a.bp).abs().le(.011);a['validbp']=a.calc.where(a.ok); dates=sorted(a.date.unique()); events={'E1':('2026-10-30','2026-11-02'),'E2':('2026-11-12','2026-11-16'),'E3':('2026-11-25','2026-11-27')};events={k:(pd.Timestamp(s),pd.Timestamp(t)) for k,(s,t) in events.items()};print('data',len(a),len(dates),a.code.nunique(),'valid GVN',a.ok.sum(),'bad GVN',sum(a.g&a.y.notna()&a.v.notna()&a.bp.notna()&~a.ok))
# daily median of matched GVN yields, valuation unique per code date in this source
q=a[a.ok].groupby(['code','date']).agg(y=('y','median'),v=('v','median'),n=('y','size'),name=('name','last')).reset_index();q['bp']=(q.y-q.v)*100
pairs=[]; frames=[]
for e,(s,t) in events.items():
 pre=[d for d in dates if d<s]; assert len(pre)>=20; st=a[a.date.between(s,t)]; sq=q[q.date.between(s,t)]; bq=q[q.date.isin(pre[-20:])]; first=sq.sort_values('date').drop_duplicates('code').set_index('code'); last=bq.sort_values('date').drop_duplicates('code',keep='last').set_index('code'); z=last.join(first,lsuffix='_pre',rsuffix='_stress',how='inner');z['event']=e;z['gap_calendar']=(z.date_stress-z.date_pre).dt.days;z['dy']=(z.y_stress-z.y_pre)*100;z['dv']=(z.v_stress-z.v_pre)*100;z['dbp']=z.bp_stress-z.bp_pre;z['pre_gvn_days']=bq.groupby('code').date.nunique();z['stress_gvn_days']=sq.groupby('code').date.nunique();pairs.append(z.reset_index());
 # common universe: as-of bonds observed within 40 available dates, or all available if <40 (20 pool nested)
 hist=a[a.date.isin(pre[-40:])].sort_values(['date','更新时间']); base=hist.drop_duplicates('code',keep='last').set_index('code')[['name','rating','province','type','market','tenor']].copy();base['event']=e;base['hist_available']=len(pre);base['observed']=base.index.isin(st.code);base['valid_stress_gvn']=base.index.isin(sq.code);base['stress_bp']=sq.groupby('code').bp.median();base['low_gvn_observed']=base.valid_stress_gvn & base.stress_bp.lt(10);base['stress_days']=st.groupby('code').date.nunique().reindex(base.index).fillna(0);base['recency']=hist.groupby('code').date.max().map({d:len(pre)-i for i,d in enumerate(pre)});base['prior_stress']=0;base['prior_stress_count']=0
 for pe,(ps,pt) in events.items():
  if pt<s:
   past=a[a.date.between(ps,pt)];base['prior_stress']+=base.index.isin(past.code).astype(int);base['prior_stress_count']+=1
 for w in [5,10,20,40]:
  if len(pre)<w: continue
  h=hist[hist.date.isin(pre[-w:])];g=h.groupby('code');base[f'days{w}']=g.date.nunique().reindex(base.index).fillna(0);base[f'brokers{w}']=g.broker.nunique().reindex(base.index).fillna(0);base[f'records{w}']=g.date.size().reindex(base.index).fillna(0);hgv=q[q.date.isin(pre[-w:])];base[f'gvn_days{w}']=hgv.groupby('code').date.nunique().reindex(base.index).fillna(0);base[f'bp{w}']=hgv.groupby('code').bp.median();base[f'tail{w}']=hgv.assign(tail=hgv.bp.ge(10)).groupby('code').tail.mean() if False else hgv.assign(tail=hgv.bp.ge(10)).groupby('code')['tail'].mean()
 base['active_ratio']=4*base.days5/base.days20.replace(0,np.nan);frames.append(base.reset_index());print(e,'prior dates',len(pre),'universe20',sum(base.days20>0),'observed20',sum((base.days20>0)&base.observed))
z=pd.concat(pairs,ignore_index=True); eps=2
z['class']=np.select([z.dbp<=-eps,z.dbp>=eps],['narrow','widen'],'stable');z['yield_state']=np.select([z.dy>=eps,z.dy<=-eps],['up','down'],'stable');z.to_csv(out/'L14_valuation_decomposition.csv',index=False,encoding='utf-8-sig');print('L14 n',len(z),'identity error',(z.dy-z.dv-z.dbp).abs().max()); print(pd.crosstab(z['class'],z.yield_state));print(z.groupby('event')[['dy','dv','dbp']].agg(['count','median']).round(2));print('L14 sensitivity <=7days',pd.crosstab(z[z.gap_calendar<=7]['class'],z[z.gap_calendar<=7].yield_state));print('L14 multi-day pre and stress',pd.crosstab(z[(z.pre_gvn_days>=2)&(z.stress_gvn_days>=2)]['class'],z[(z.pre_gvn_days>=2)&(z.stress_gvn_days>=2)].yield_state));print('examples',z[(z['class']=='narrow')&(z.yield_state=='up')].sort_values('dbp').head(5)[['event','code','name_pre','date_pre','date_stress','y_pre','y_stress','v_pre','v_stress','dy','dv','dbp']].to_string(index=False))
r=pd.concat(frames,ignore_index=True);r.to_csv(out/'L13_L15_asof_features.csv',index=False,encoding='utf-8-sig');r20=r[r.days20>0].copy();results=[];preds=[]
def top_rate(y,p):
 y=np.asarray(y,dtype=float);p=np.asarray(p);n=.2*len(y);cut=np.sort(p)[-int(np.ceil(n))];above=p>cut;eq=p==cut;return (y[above].sum()+(n-above.sum())*y[eq].mean())/n

def metric(y,p):
 return dict(n=len(y),positives=int(np.sum(y)),rate=np.mean(y),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),top20=top_rate(y,p)) if len(np.unique(y))>1 else dict(n=len(y),positives=int(np.sum(y)),rate=np.mean(y),auc=np.nan,ap=np.nan,top20=np.nan)
def fitpred(train,test,nums,cats,label):
 pre=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),nums),('c',make_pipeline(SimpleImputer(strategy='constant',fill_value='unknown'),OneHotEncoder(handle_unknown='ignore')),cats)]);m=make_pipeline(pre,LogisticRegression(C=.3,max_iter=1000));m.fit(train[nums+cats],train[label].astype(int));return m.predict_proba(test[nums+cats])[:,1]
cat=['rating','type','market','province'];features={'days20':['days20'],'activity':['days20','days5','brokers20','records20','recency','active_ratio'],'activity_attrs':['days20','days5','brokers20','records20','recency','active_ratio','tenor'],'full':['days20','days5','brokers20','records20','recency','active_ratio','tenor','gvn_days20','bp20','tail20'],'history_stress':['days20','days5','brokers20','records20','recency','active_ratio','tenor','gvn_days20','bp20','tail20','prior_stress']}
for tr,te in [(['E1'],'E2'),(['E1','E2'],'E3'),(['E1'],'E3')]:
 train=r20[r20.event.isin(tr)];test=r20[r20.event.eq(te)];
 for label in ['observed','low_gvn_observed','conditional_low']:
  x,y=train.copy(),test.copy()
  if label=='conditional_low':
   x=x[x.valid_stress_gvn].copy();y=y[y.valid_stress_gvn].copy();x[label]=x.stress_bp<10;y[label]=y.stress_bp<10
  for name,cols in features.items():
   if name=='history_stress':continue # E1 has no past stress, do not extrapolate this effect
   c=cat if name in ['activity_attrs','full'] else [];pr=fitpred(x,y,cols,c,label);results.append(dict(experiment='L13',train='+'.join(tr),test=te,target=label,model=name,**metric(y[label],pr)));preds.append(pd.DataFrame({'code':y.code,'event':te,'train':'+'.join(tr),'target':label,'model':name,'score':pr,'actual':y[label]}))
# L15 common sample 20-day pool all 3; 40-day comparison only E2->E3 in same 40-day pool
for pool,ws,splits in [(r20,[5,10,20],[(['E1'],'E2'),(['E1','E2'],'E3')]),(r[r.hist_available>=40],[5,10,20,40],[(['E2'],'E3')])]:
 for tr,te in splits:
  x=pool[pool.event.isin(tr)];y=pool[pool.event.eq(te)]
  for w in ws:
   for label in ['observed','low_gvn_observed']:
    cols=[f'days{w}',f'brokers{w}',f'records{w}'];pr=fitpred(x,y,cols,[],label);results.append(dict(experiment='L15',train='+'.join(tr),test=te,target=label,model=f'{w}d_pool{20 if pool is r20 else 40}',**metric(y[label],pr)))
m=pd.DataFrame(results);m.to_csv(out/'L13_L15_validation_metrics.csv',index=False,encoding='utf-8-sig');pd.concat(preds).to_csv(out/'L13_out_of_time_predictions.csv',index=False,encoding='utf-8-sig');print(m.round(4).to_string(index=False))
