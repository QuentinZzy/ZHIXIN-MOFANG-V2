import argparse
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--l17',required=True);p.add_argument('--out',required=True);args=p.parse_args();o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
base=Path(args.l17);x=pd.read_csv(base/'L17_event_outcomes.csv');pred=pd.read_csv(base/'L17_predictions.csv');latest=pd.read_csv(base/'L17_latest_candidates.csv');a=pd.concat([pd.read_csv(f,dtype=str).iloc[:,:22].assign(date=pd.Timestamp(f.stem[-10:])) for f in sorted(Path(args.data).glob('*.csv')) if '(1)' not in f.name],ignore_index=True);a=a[a['是否城投'].eq('是')&(a.date.dt.dayofweek<5)].copy();a=a.rename(columns={'债券代码':'code','方向':'direction'});a['y']=pd.to_numeric(a['成交价'],errors='coerce');a['v']=pd.to_numeric(a['中债估值'],errors='coerce');a['bp']=pd.to_numeric(a['成交-中债(BP)'],errors='coerce');a['valid']=a.direction.eq('GVN') & a.y.notna() & a.v.notna() & a.bp.notna() & ((a.y-a.v)*100-a.bp).abs().le(.011);dates=sorted(a.date.unique());starts={'E1':'2026-10-30','E2':'2026-11-12','E3':'2026-11-25'};daily=[];eventdates=[]
for e,start in starts.items():
 ds=[d for d in dates if d>=pd.Timestamp(start)][:5];eventdates.append({'event':e,**{f'day{i+1}':str(pd.Timestamp(d).date()) for i,d in enumerate(ds)}});g=a[a.date.isin(ds)&a.direction.eq('GVN')];first=g.groupby('code').date.min().rename('first_observed_gvn');m=g[g.valid].groupby(['code','date']).agg(y=('y','median'),v=('v','median'),n=('y','size')).reset_index();m=m.merge(first,on='code').merge(x[x.event.eq(e)][['code','dur','ref_pre','ref_age','known_ref','maturity']],on='code');m=m[m.known_ref & ((m.date<pd.to_datetime(m.maturity,errors='coerce'))|m.maturity.isna())].copy();m['day']=m.date.map({d:i+1 for i,d in enumerate(ds)});m['pre_loss']=m.dur*(m.y-m.ref_pre)*100;m['now_loss']=m.dur*(m.y-m.v)*100;m['worst']=m[['pre_loss','now_loss']].max(axis=1);m['first_day']=m.date.eq(m.first_observed_gvn);m['event']=e;daily.append(m)
d=pd.concat(daily,ignore_index=True);d.to_csv(o/'L18_daily_gvn_opportunities.csv',index=False,encoding='utf-8-sig');pd.DataFrame(eventdates).to_csv(o/'L18_window_dates.csv',index=False)
# First observed GVN day policy; waiting policy observes first qualifying daily median, not a filled order.
for policy in ['first','wait']:
 for b in [5,10,20,30,50]:
  m=d[d.worst.le(b)&(d.first_day if policy=='first' else True)];s=m.groupby(['event','code']).day.min();x[f'{policy}_{b}']=pd.MultiIndex.from_frame(x[['event','code']]).map(s)
assert (x.first_20.le(2)==x.joint).all(), 'L17 reconciliation failed'
x.to_csv(o/'L18_event_outcomes.csv',index=False,encoding='utf-8-sig');p=pred.merge(x[['event','code']+[c for c in x if c.startswith(('first_','wait_')) and c.split('_')[-1].isdigit()]],on=['event','code'],validate='one_to_one');
def weights(s,f=.2):
 a=np.nan_to_num(np.asarray(s,float),nan=-1e30);k=int(np.ceil(len(a)*f));cut=np.sort(a)[-k];gt=a>cut;eq=a==cut;return gt.astype(float)+eq*((k-gt.sum())/eq.sum())
def mean(y,w):return np.dot(np.asarray(y,float),w)/w.sum() if w.sum() else np.nan
methods=['random','short_duration','frequency','M3_access','attributes_only','two_stage','M3_duration_heuristic'];rows=[]
for e,t in p.groupby('event'):
 for method in methods:
  for fresh in [False,True]:
   u=t[t.known_ref&t.ref_age.le(5)] if fresh else t;w=weights(u[method]);
   for policy in ['first','wait']:
    for b in [5,10,20,30,50]:
     for h in [1,2,3,5]:
      y=u[f'{policy}_{b}'].le(h);rows.append(dict(event=e,method=method,fresh5=fresh,policy=policy,budget_pricebp=b,horizon=h,pool=len(u),selected=w.sum(),success_weight=np.dot(y,w),rate=mean(y,w)))
r=pd.DataFrame(rows);r.to_csv(o/'L18_time_loss_frontier.csv',index=False,encoding='utf-8-sig')
# Stratified within rating, duration (narrow), market, type. Compare high M3 within group vs equal weighted full group; fixed group weights.
strata=[]
for e,t in p.groupby('event'):
 t=t[t.known_ref&t.dur.gt(0)&t.rating.isin(['AA','AA+','AAA'])].copy();t['duration_bin']=pd.cut(t.dur,[0,.25,.5,.75,1,1.5,2,3,5,np.inf]).astype(str)
 for keys,u in t.groupby(['rating','duration_bin','market','type']):
  if len(u)<20:continue
  w=weights(u.M3_access);v=np.ones(len(u));
  for h,b in [(2,10),(2,20),(5,20)]:
   y=u[f'first_{b}'].le(h);strata.append(dict(event=e,rating=keys[0],duration_bin=keys[1],market=keys[2],type=keys[3],n=len(u),selected=w.sum(),horizon=h,budget_pricebp=b,base_rate=mean(y,v),high_rate=mean(y,w),delta=mean(y,w)-mean(y,v)))
s=pd.DataFrame(strata);s.to_csv(o/'L18_matched_strata.csv',index=False,encoding='utf-8-sig');summ=s.groupby(['event','horizon','budget_pricebp']).apply(lambda z:pd.Series({'groups':len(z),'n':z.n.sum(),'base_rate':np.average(z.base_rate,weights=z.n),'high_rate':np.average(z.high_rate,weights=z.n)}),include_groups=False).reset_index();summ.to_csv(o/'L18_matched_summary.csv',index=False)
# E3 as-of reserve groups, same baseline eligibility rule (rank intersection + recent + short).
q=p[p.event.eq('E3')].copy();q['dual']=(q.two_stage.rank(pct=True)>=.8)&(q.M3_duration_heuristic.rank(pct=True)>=.8);q['reserve']=q.dual&q.dur.gt(0)&q.dur.le(1)&q.recency.le(5)&q.known_ref;hist=x[x.event.isin(['E1','E2'])].groupby('code').agg(prior_eligible=('event','size'),prior_joint=('joint','sum'));q=q.join(hist,on='code');q[['prior_eligible','prior_joint']]=q[['prior_eligible','prior_joint']].fillna(0).astype(int);q['evidence']=np.select([q.prior_joint.ge(2),q.prior_joint.eq(1),q.prior_eligible.eq(0)],['2 prior successes','1 prior success','no prior eligible event'],default='eligible, no observed success');q.to_csv(o/'L18_reserve_E3_validation.csv',index=False,encoding='utf-8-sig');groups={'all':q,'dual_top20':q[q.dual],'reserve':q[q.reserve],'reserve_recent_history':q[q.reserve&q.prior_joint.gt(0)]};groups.update({k:u for k,u in q[q.reserve].groupby('evidence')});out=[]
for k,u in groups.items():
 out.append(dict(group=k,n=len(u),first2_20_n=u.first_20.le(2).sum(),first2_20_rate=u.first_20.le(2).mean(),wait5_20_n=u.wait_20.le(5).sum(),wait5_20_rate=u.wait_20.le(5).mean()))
res=pd.DataFrame(out);res.to_csv(o/'L18_reserve_E3_summary.csv',index=False)
# Extend latest candidate evidence, descriptive historical not forward validation.
h=x.groupby('code').agg(eligible_events=('event','size'),first2_10_count=('first_10',lambda t:t.le(2).sum()),first2_20_count=('first_20',lambda t:t.le(2).sum()),first5_20_count=('first_20',lambda t:t.le(5).sum()),wait5_20_count=('wait_20',lambda t:t.le(5).sum()),first2_30_count=('first_30',lambda t:t.le(2).sum()));l=latest.merge(h,on='code',how='left');cs=list(h.columns);l[cs]=l[cs].fillna(0).astype(int);l.to_csv(o/'L18_latest_reserve_evidence.csv',index=False,encoding='utf-8-sig');print('DATES',eventdates);print('L17 matched',len(x),x.groupby('event').joint.sum().to_dict());print('FRONTIER',r[(~r.fresh5)&r.policy.eq('first')&r.method.isin(['random','M3_access','two_stage','M3_duration_heuristic'])&r.budget_pricebp.eq(20)].pivot_table(index=['event','method'],columns='horizon',values='rate').round(4));print('BUDGET',r[(~r.fresh5)&r.policy.eq('first')&r.method.isin(['random','two_stage','M3_duration_heuristic'])&r.horizon.eq(2)].pivot_table(index=['event','method'],columns='budget_pricebp',values='rate').round(4));print('WAIT',r[(~r.fresh5)&r.method.eq('M3_duration_heuristic')&r.budget_pricebp.eq(20)].pivot_table(index=['event','policy'],columns='horizon',values='rate').round(4));print('FRESH',r[r.fresh5&r.policy.eq('first')&r.method.isin(['random','M3_access','two_stage','M3_duration_heuristic'])&r.budget_pricebp.eq(20)&r.horizon.eq(2)][['event','method','pool','rate']].round(4).to_string(index=False));print('MATCH',summ.round(4).to_string(index=False));print('RESERVE',res.round(4).to_string(index=False));print('LATEST',l[cs].apply(lambda z:z.value_counts()).fillna(0).to_string())
