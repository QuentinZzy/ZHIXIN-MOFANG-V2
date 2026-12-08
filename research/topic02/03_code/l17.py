import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--features',required=True);p.add_argument('--out',required=True);args=p.parse_args();o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
a=pd.concat([pd.read_csv(f,dtype=str).iloc[:,:22].assign(date=pd.Timestamp(f.stem[-10:])) for f in sorted(Path(args.data).glob('*.csv')) if '(1)' not in f.name],ignore_index=True);a=a[a['是否城投'].eq('是')&(a.date.dt.dayofweek<5)].copy();a=a.rename(columns={'债券代码':'code','债券简称':'name','方向':'direction','更新时间':'time'});a['y']=pd.to_numeric(a['成交价'],errors='coerce');a['v']=pd.to_numeric(a['中债估值'],errors='coerce');a['bp']=pd.to_numeric(a['成交-中债(BP)'],errors='coerce');a['dur']=pd.to_numeric(a['估值修正久期（中债）'],errors='coerce');a['maturity']=pd.to_datetime(a['到期日'],errors='coerce');a['valid']=a.direction.eq('GVN') & a.y.notna() & a.v.notna() & a.bp.notna() & ((a.y-a.v)*100-a.bp).abs().le(.011);dates=sorted(a.date.unique());events={k:tuple(map(pd.Timestamp,v)) for k,v in {'E1':('2026-10-30','2026-11-02'),'E2':('2026-11-12','2026-11-16'),'E3':('2026-11-25','2026-11-27')}.items()}
r=pd.read_csv(args.features);r=r[r.days20>0].copy();frames=[]
for e,(s,t) in events.items():
 pre=[d for d in dates if d<s];h=a[a.date.isin(pre[-20:])].sort_values(['date','time']);st=a[a.date.between(s,t)];z=r[r.event.eq(e)].set_index('code').copy();last=h.drop_duplicates('code',keep='last').set_index('code');z['maturity']=last.maturity;z=z[~z.maturity.le(s)];z['dur']=last.dur;z['ref_pre']=last.v;z['ref_date']=last.date;z['ref_age']=z.ref_date.map({d:len(pre)-i for i,d in enumerate(pre)});z['known_ref']=z.ref_pre.notna()&z.dur.gt(0);g=st[st.direction.eq('GVN')];first=g.groupby('code').date.min();z['first_gvn_date']=first;valid=g[g.valid].join(first.rename('first'),on='code');valid=valid[valid.date.eq(valid['first'])];# first observed sell-day median, not ex-post best trade
 med=valid.groupby('code').agg(first_y=('y','median'),first_v=('v','median'),first_bp=('bp','median'),first_n=('y','size'));z=z.join(med);z['day_idx']=z.first_gvn_date.map({d:i+1 for i,d in enumerate(sorted(st.date.unique()))});z['fast2']=z.day_idx.le(2)&z.first_y.notna();z['loss_pre_pricebp']=z.dur*(z.first_y-z.ref_pre)*100;z['loss_now_pricebp']=z.dur*(z.first_y-z.first_v)*100;z['worst_loss']=z[['loss_pre_pricebp','loss_now_pricebp']].max(axis=1,skipna=False);z['joint']=z.fast2&z.known_ref&z.worst_loss.le(20);z['prior_low']=0;z['prior_high']=0
 for pe,(ps,pt) in events.items():
  if pt<s:
   past=a[a.date.between(ps,pt)&a.valid];pp=past.groupby(['code','date']).bp.median().groupby('code').median();z['prior_low']+=z.index.isin(pp[pp<10].index);z['prior_high']+=z.index.isin(pp[pp>=10].index)
 frames.append(z.reset_index())
x=pd.concat(frames,ignore_index=True);x.to_csv(o/'L17_event_outcomes.csv',index=False,encoding='utf-8-sig');print('DATA',len(a),a.code.nunique(),len(x));print(x.groupby('event').agg(n=('code','size'),known=('known_ref','sum'),fast=('fast2','sum'),joint=('joint','sum')));print(x[x.fast2].groupby('event')[['loss_pre_pricebp','loss_now_pricebp','worst_loss']].median());print('ref age',x.ref_age.describe());
nums=['days20','days5','brokers20','records20','recency','active_ratio','tenor'];cats=['rating','type','market','province'];full=nums+['dur','gvn_days20','bp20','tail20'];
def fit(tr,te,label,n,c):
 y=tr[label].astype(int);assert y.nunique()==2
 prep=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),n),('c',make_pipeline(SimpleImputer(strategy='constant',fill_value='unknown'),OneHotEncoder(handle_unknown='ignore')),c)]);m=make_pipeline(prep,LogisticRegression(C=.3,max_iter=1000));m.fit(tr[n+c],y);return m.predict_proba(te[n+c])[:,1]
# Equal size, deterministic fractional allocation at cutoff for ties.
def top_weights(score,fraction):
 a=np.asarray(score,float);a=np.nan_to_num(a,nan=-1e30);k=int(np.ceil(len(a)*fraction));cut=np.sort(a)[-k];above=a>cut;eq=a==cut;return above.astype(float)+eq*((k-above.sum())/eq.sum())
def wmean(y,w):
 y=np.asarray(y,float);ok=np.isfinite(y);return np.sum(y[ok]*w[ok])/np.sum(w[ok]) if np.sum(w[ok]) else np.nan
results=[];pred=[]
for ev,trs in [('E2',['E1']),('E3',['E1','E2'])]:
 tr=x[x.event.isin(trs)].copy();te=x[x.event.eq(ev)].copy();te['M3_access']=fit(tr,te,'observed',nums,cats);te['fast_model']=fit(tr,te,'fast2',nums+['dur'],cats);te['direct_joint']=fit(tr,te,'joint',full,cats);te['direct_basic']=fit(tr,te,'joint',nums+['dur'],cats);cond=tr[tr.fast2&tr.known_ref].copy();te['cost_cond']=fit(cond,te,'joint',full,cats);te['two_stage']=te.fast_model*te.cost_cond;te['attributes_only']=fit(tr,te,'joint',['dur','tenor'],cats);te['short_duration']=-te.dur;te['short_tenor']=-te.tenor;te['frequency']=te.days20;te['V2_history']=te.M3_access+2*((te.prior_low>0)&(te.prior_high==0))-2*(te.prior_high>0);te['random']=0.;te['M3_duration_heuristic']=te.M3_access/(1+te.dur.clip(lower=0));pred.append(te)
 for name in ['random','short_tenor','short_duration','frequency','M3_access','V2_history','attributes_only','direct_basic','direct_joint','two_stage','M3_duration_heuristic']:
  for frac in [.1,.2,.3]:
   w=top_weights(te[name],frac);fast=te.fast2&te.known_ref;row=dict(event=ev,method=name,fraction=frac,n_selected=w.sum(),auc=roc_auc_score(te.joint,te[name].fillna(-1e30)),ap=average_precision_score(te.joint,te[name].fillna(-1e30)),fast_rate=wmean(te.fast2,w),joint_rate=wmean(te.joint,w),cost_known_rate=wmean(fast,w),pre_loss_mean=wmean(te.loss_pre_pricebp.where(fast),w),current_loss_mean=wmean(te.loss_now_pricebp.where(fast),w),extreme_joint=wmean(fast&te.worst_loss.gt(50),w),mean_duration=wmean(te.dur,w))
   for b in [10,20,30,50]:
    for day in [1,2]:
     row[f'joint_{day}d_{b}bp']=wmean(te.day_idx.le(day)&te.known_ref&te.worst_loss.le(b),w)
   row['joint_2d_20bp_fresh5']=wmean(te.joint&te.ref_age.le(5),w);row['joint_2d_20bp_fresh10']=wmean(te.joint&te.ref_age.le(10),w);results.append(row)
m=pd.DataFrame(results);m.to_csv(o/'L17_strategy_comparison.csv',index=False,encoding='utf-8-sig');pd.concat(pred).to_csv(o/'L17_predictions.csv',index=False,encoding='utf-8-sig');print(m[m.fraction.eq(.2)][['event','method','auc','fast_rate','joint_rate','pre_loss_mean','current_loss_mean','extreme_joint','mean_duration','joint_2d_20bp_fresh5']].round(4).to_string(index=False));print('sensitivity');print(m[m.fraction.eq(.2)][['event','method','joint_1d_20bp','joint_2d_10bp','joint_2d_30bp','joint_2d_50bp']].round(4).to_string(index=False))
assert x.groupby(['event','code']).size().max()==1;assert (x.ref_date<pd.to_datetime(x.event.map({k:v[0] for k,v in events.items()}))).all();assert not (x.joint&~x.fast2).any()
# descriptive duration buckets and paired bootstrap of fixed rankings (not model-fit uncertainty)
pp=pd.concat(pred,ignore_index=True);pp['duration_group']=pd.cut(pp.dur,[0,.5,1,2,3,np.inf],include_lowest=True).astype(str);print('DURATION GROUPS');print(pp.groupby(['event','duration_group']).agg(n=('code','size'),fast=('fast2','mean'),joint=('joint','mean')).round(4).to_string());pp.groupby(['event','duration_group']).agg(n=('code','size'),fast=('fast2','mean'),joint=('joint','mean')).to_csv(o/'L17_duration_groups.csv',encoding='utf-8-sig')
rng=np.random.default_rng(20261208);bs=[]
for ev,t in pp.groupby('event'):
 y=t.joint.to_numpy(float);base=top_weights(t.M3_access,.2);N=len(t)
 for method in ['short_duration','attributes_only','two_stage','M3_duration_heuristic']:
  w=top_weights(t[method],.2);d=[]
  for i in range(1000):
   ix=rng.integers(0,N,N);d.append(wmean(y[ix],w[ix])-wmean(y[ix],base[ix]))
  bs.append(dict(event=ev,method=method,delta=wmean(y,w)-wmean(y,base),lo=np.quantile(d,.025),hi=np.quantile(d,.975)))
b=pd.DataFrame(bs);b.to_csv(o/'L17_fixed_ranking_bootstrap.csv',index=False,encoding='utf-8-sig');print('BOOTSTRAP',b.round(4).to_string(index=False))
# as-of latest screening: experimental rank intersection, no calibrated probability.
profile=Path(args.features).parent.parent/'ZXMF_V2_topic2_round4/L16_latest_bond_profiles.csv'
if profile.exists():
 latest=pd.read_csv(profile);latest=latest[latest.eligible].copy();last=a.sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');latest['dur']=latest.code.map(last.dur);latest['M3_access']=fit(x,latest,'observed',nums,cats);latest['fast_model']=fit(x,latest,'fast2',nums+['dur'],cats);latest['cost_cond']=fit(x[x.fast2&x.known_ref],latest,'joint',full,cats);latest['two_stage']=latest.fast_model*latest.cost_cond;latest['M3_duration_heuristic']=latest.M3_access/(1+latest.dur.clip(lower=0));latest['rank_two_stage']=latest.two_stage.rank(pct=True);latest['rank_heuristic']=latest.M3_duration_heuristic.rank(pct=True);latest['dual_top20']=(latest.rank_two_stage>=.8)&(latest.rank_heuristic>=.8);latest['fresh_short']=latest.dual_top20 & latest.dur.gt(0)&latest.dur.le(1)&latest.recency.le(5)&latest.last_trade_v.notna();latest['min_rank']=latest[['rank_two_stage','rank_heuristic']].min(axis=1);hist=x.groupby('code').agg(past_joint_count=('joint','sum'),past_fast_count=('fast2','sum'));latest=latest.join(hist,on='code');latest[['past_joint_count','past_fast_count']]=latest[['past_joint_count','past_fast_count']].fillna(0).astype(int);latest=latest.sort_values('min_rank',ascending=False);latest.to_csv(o/'L17_latest_screening.csv',index=False,encoding='utf-8-sig');sel=latest[latest.fresh_short];sel.to_csv(o/'L17_latest_candidates.csv',index=False,encoding='utf-8-sig');print('LATEST',len(latest),latest.dual_top20.sum(),len(sel),sel.past_joint_count.gt(0).sum());print(sel[sel.past_joint_count.gt(0)][['code','name','rating','dur','recency','days20','brokers20','past_joint_count','past_fast_count','min_rank','maturity']].head(10).round(4).to_string(index=False))
