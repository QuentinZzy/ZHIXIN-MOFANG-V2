"""V1.1: targeted new as-of recovery diagnostics. Private output, no trading model."""
import argparse, hashlib, re, json
from pathlib import Path
import numpy as np
import pandas as pd
P=argparse.ArgumentParser(); P.add_argument('--data-dir',type=Path,required=True);P.add_argument('--manifest',type=Path,required=True);P.add_argument('--out-dir',type=Path,required=True);P.add_argument('--validation-config',type=Path,required=True);a=P.parse_args();validation=json.loads(a.validation_config.read_text(encoding='utf-8'))
o=a.out_dir.resolve(); assert not o.exists(), 'Refuse overwrite'; assert not o.is_relative_to(a.data_dir.resolve());o.mkdir(parents=True)
m=pd.read_csv(a.manifest);assert len(m)==validation['input_files'] and m.date.nunique()==validation['input_files']
rows=[]
for r in m.itertuples():
 f=list(a.data_dir.glob('*'+r.date+'.csv'));assert len(f)==1;assert hashlib.sha256(f[0].read_bytes()).hexdigest()==r.sha256
 t=pd.read_csv(f[0],dtype=str).iloc[:,:22];assert len(t)==r.rows;rows.append(t.assign(date=pd.Timestamp(r.date)))
raw=pd.concat(rows,ignore_index=True).rename(columns={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','省份':'province','所属交易市场':'market','债券类型':'type','更新时间':'time','到期日':'maturity'})
for c in ['y','d','v']:raw[c]=pd.to_numeric(raw[c],errors='coerce')
raw.maturity=pd.to_datetime(raw.maturity,errors='coerce');v=raw[raw.date.dt.dayofweek.lt(5)&raw.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&raw.y.gt(0)&raw.d.gt(0)&(raw.maturity.isna()|raw.maturity.gt(raw.date))].copy();v.loc[v.v.le(0),'v']=np.nan
assert len(raw)==validation['raw_rows'] and len(v)==validation['valid_rows']
D=v.groupby(['code','date']).agg(y=('y','median'),d=('d','median'),n=('y','size')).reset_index();paired=v[v.v.notna()].groupby(['code','date']).agg(y_pair=('y','median'),valuation=('v','median')).reset_index();D=D.merge(paired,on=['code','date'],how='left');D['gap']=(D.y_pair-D.valuation)*100
for side in ['TKN','GVN']:
 D=D.merge(v[v.side.eq(side)].groupby(['code','date']).y.median().rename(side.lower()).reset_index(),on=['code','date'],how='left')
dates=list(sorted(v.date.unique()));ix={pd.Timestamp(d):i for i,d in enumerate(dates)};lastdate=pd.Timestamp(dates[-1]);by={c:t.set_index('date').sort_index() for c,t in D.groupby('code')};W=[('W1','10-20','10-27','10-28','10-30','11-02','11-03','11-06','11-09'),('W2','11-03','11-06','11-09','11-16','11-16','11-17','11-20','11-23'),('W3','11-17','11-20','11-23','11-26','11-27','11-30','12-04','12-04')];W=[(w,*[pd.Timestamp('2026-'+d) for d in ds]) for w,*ds in W]
def save(x,n):pd.DataFrame(x).to_csv(o/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
def base(b0,b1):
 p=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'),ref_last=('date','max'),pre_days=('date','size'));l=v[v.date.between(b0,b1)].sort_values(['date','time'],kind='stable').drop_duplicates('code',keep='last').set_index('code');return p.join(l[['name','rating','province','market','type','maturity']])
def state(t,b):
 return t.assign(loss=b.d0*(t.y-b.y0)*100,entry_loss=b.d0*(t.tkn-b.y0)*100)
def cap(t,maturity):
 return t if pd.isna(maturity) else t[t.index<maturity]
# R01: audit legacy membership counts; create event from first observed threshold crossing, no repair-end survival filter.
E=[];B=[];A=[];L=[];H=[];F=[];S=[];PTH=[];X=[];C=[];eps=1e-8
for w,b0,b1,warning,s0,s1,r0,r1,weak in W:
 b=base(b0,b1);legacy_s=D[D.date.between(s0,s1)].groupby('code').y.max();old=b.join(legacy_s.rename('ys'));old['loss']=old.d0*(old.ys-old.y0)*100;old=old[old.loss.ge(10)];legacy=old[~old.maturity.le(r1)];pool=b[~b.maturity.le(s0)];n_shock=n_entry=0;shock_seen=0
 for code,z in pool.iterrows():
  t=cap(state(by[code],z),z.maturity);sh=t.loc[s0:s1];shock_seen+=int(len(sh)>0);hits=sh[sh.loss.ge(10)];
  B.append(dict(wave=w,code=code,**z.to_dict(),shock_seen=bool(len(sh)),first_shock=hits.index[0] if len(hits) else pd.NaT))
  # EOD landmark for everyone in pre-defined base pool; no future membership used in feature rows.
  if not len(hits):continue
  n_shock+=1;dt=hits.index[0];q=hits.iloc[0];entry=q.tkn;has=pd.notna(entry);n_entry+=int(has);hist=t.loc[:dt];prev=hist.iloc[-2] if len(hist)>=2 else None
  pre=t[t.index<dt].tail(1);ref_age=ix[dt]-ix[z.ref_last];prev_age=ix[dt]-ix[pre.index[-1]] if len(pre) else np.nan
  row=dict(wave=w,code=code,name=z['name'],rating=z.rating,market=z.market,type=z['type'],province=z.province,maturity=z.maturity,y0=z.y0,d0=z.d0,ref_last=z.ref_last,reference_age=ref_age,prev_age=prev_age,event_date=dt,initial_loss=q.loss,event_y=q.y,event_gap=q.gap,tkn_entry_y=entry,entry_loss=q.entry_loss,gvn_same_day=q.gvn,pre_days=z.pre_days,legacy_member=code in legacy.index)
  E.append(row)
  post=t[t.index>dt]; repair=t.loc[r0:r1]; peak=sh.loss.max();peak_date=sh.loss.idxmax();afterpeak=t[t.index>peak_date];
  for d,p in t.loc[dt:].iterrows():PTH.append(dict(wave=w,code=code,date=d,age=ix[d]-ix[dt],y=p.y,valuation=p.valuation,tkn=p.tkn,gvn=p.gvn,loss=p.loss,gain_from_event=q.loss-p.loss,gain_from_entry=z.d0*(entry-p.y)*100 if has else np.nan))
  # Event-relative horizons. End-of-data and maturity censor separately; all denominators preserved.
  for h in [1,3,5,10,20]:
   endidx=ix[dt]+h; complete=endidx<len(dates);end=pd.Timestamp(dates[min(endidx,len(dates)-1)]);mature=pd.notna(z.maturity) and z.maturity<=end;sub=post.loc[:end];gv=sub[sub.gvn.notna()];obs=len(sub)>0;last=sub.iloc[-1] if obs else None; last_loss=last.loss if obs else np.nan
   H.append(dict(wave=w,code=code,event_date=dt,horizon=h,complete=complete,maturity_censored=mature,seen=obs,n_seen=len(sub),first_seen_age=ix[sub.index[0]]-ix[dt] if obs else np.nan,latest_age=ix[sub.index[-1]]-ix[dt] if obs else np.nan,last_loss=last_loss,last_gain=q.loss-last_loss,ratio=(q.loss-last_loss)/q.loss if obs else np.nan,max_observed_loss=max(q.loss,sub.loss.max()) if obs else q.loss,entry_available=has,entry_gain=z.d0*(entry-last.y)*100 if has and obs else np.nan,entry_max_adverse=max(0.,z.d0*(sub.y.max()-entry)*100) if has and obs else np.nan,first_gvn_gain=z.d0*(entry-gv.gvn.iloc[0])*100 if has and len(gv) else np.nan,first_gvn_age=ix[gv.index[0]]-ix[dt] if len(gv) else np.nan))
  # Retrospective repair classification, tags can overlap. Strictly after shock peak, only repair dates.
  rp=repair[repair.index>peak_date];rpl=rp.loss.to_numpy();ages=[ix[d]-ix[peak_date] for d in rp.index];gains=peak-rpl;positive=gains>eps;half=gains>=peak*.5-eps;full=rpl<=eps
  rebreak=any(positive[:i].any() and x>peak+eps for i,x in enumerate(rpl));drop_after_gain=any(positive[:i].any() and x>min(rpl[:i])+eps for i,x in enumerate(rpl) if i>0);last_r=rp.loss.iloc[-1] if len(rp) else np.nan
  F.append(dict(wave=w,code=code,peak_date=peak_date,peak_loss=peak,repair_n=len(rp),first_repair_age=next((i for i,p in zip(ages,positive) if p),np.nan),first_half_age=next((i for i,p in zip(ages,half) if p),np.nan),last_repair_loss=last_r,last_repair_gain=peak-last_r,last_repair_ratio=(peak-last_r)/peak,fast_half_observed=bool(len(rp)>=2 and any(i<=3 and h for i,h in zip(ages,half)) and half[-1] and not rebreak),delayed_half_observed=bool(len(rp)>=2 and any(i<=3 and not h for i,h in zip(ages,half)) and not any(i<=3 and h for i,h in zip(ages,half)) and any(i>3 and h for i,h in zip(ages,half)) and half[-1]),rebreak=rebreak,drop_after_gain=drop_after_gain,continued_worse=bool(len(rp)>=2 and np.all(rpl>=peak-eps) and rpl[-1]>peak+eps),sparse=len(rp)<2))
  # As-of landmarks: cohort only known when event_date <= landmark. Freeze current features; outcome starts NEXT date. 
  for label,k in [('first_shock',dt),('initial_absorption',r0),('repair_end',r1),('weakening',weak)]:
   if k<dt or (pd.notna(z.maturity) and z.maturity<=k):continue
   cur=t.loc[:k];cur=cur[cur.index>b1];today=cur[cur.index==k];prev=cur[cur.index<k].tail(1);latest=cur.iloc[-1];fresh=ix[k]-ix[cur.index[-1]];on=len(today)>0
   now=today.iloc[0] if on else None;current_loss=now.loss if on else np.nan;delta=(prev.loss.iloc[-1]-current_loss) if on and len(prev) else np.nan;gap_change=(prev.gap.iloc[-1]-now.gap) if on and len(prev) and pd.notna(prev.gap.iloc[-1]) and pd.notna(now.gap) else np.nan
   # current observed price required for outcome anchor; no stale-price carry-forward.
   endidx=ix[k]+3;complete=endidx<len(dates);end=pd.Timestamp(dates[min(endidx,len(dates)-1)]);mature=pd.notna(z.maturity) and z.maturity<=end;future=t[(t.index>k)&(t.index<=end)];gain=current_loss-future.loss.iloc[-1] if on and len(future) else np.nan
   Frow=dict(wave=w,code=code,landmark=label,date=k,initial_loss=q.loss,d0=z.d0,y0=z.y0,rating=z.rating,market=z.market,type=z['type'],observed_today=on,latest_age=fresh,latest_loss=latest.loss,current_loss=current_loss,observed_improvement=delta,observed_new_low=bool(on and len(prev) and current_loss>cur[cur.index<k].loss.max()+eps),gap=now.gap if on else np.nan,gap_closure=gap_change,tkn_today=bool(on and pd.notna(now.tkn)),gvn_today=bool(on and pd.notna(now.gvn)),reference_age=ix[k]-ix[z.ref_last],prior_event_days=len(cur[cur.index<k]),prior20_valid_days=int(sum(ix[k]-20<=ix[d]<ix[k] for d in t.index if d<k)),prior_trade_age=ix[k]-ix[prev.index[-1]] if len(prev) else np.nan,trade_gap_contribution=(prev.y_pair.iloc[-1]-now.y_pair)*100 if on and len(prev) else np.nan,valuation_gap_contribution=(now.valuation-prev.valuation.iloc[-1])*100 if on and len(prev) else np.nan,complete=complete,maturity_censored=mature,future_seen=bool(len(future)),future_gain=gain,future_new_low=bool(on and len(future) and future.loss.max()>cur.loss.max()+eps),future_gvn_seen=bool(future.gvn.notna().any()))
   S.append(Frow)
  # Entry price path through end of observation, never assume sale.
  if has:
   g=post[post.gvn.notna()];entry_sub=post;X.append(dict(wave=w,code=code,entry_date=dt,entry_y=entry,entry_loss=q.entry_loss,post_seen=len(post),last_observed_date=post.index[-1] if len(post) else pd.NaT,last_gain=z.d0*(entry-post.y.iloc[-1])*100 if len(post) else np.nan,max_adverse=max(0.,z.d0*(post.y.max()-entry)*100) if len(post) else np.nan,first_gvn_date=g.index[0] if len(g) else pd.NaT,first_gvn_gain=z.d0*(entry-g.gvn.iloc[0])*100 if len(g) else np.nan,ever_favorable_gvn=bool((g.gvn<entry-eps).any()),maturity_censored=bool(pd.notna(z.maturity) and z.maturity<=lastdate)))
 A.append(dict(wave=w,baseline_all=len(b),at_start_pool=len(pool),shock_seen=shock_seen,legacy_peak_pool=len(legacy),legacy_excluded_maturity=len(old)-len(legacy),first_shock=n_shock,tkn_same_day=n_entry,legacy_intersection=sum(x['legacy_member'] for x in E if x['wave']==w),unknown_maturity=pool.maturity.isna().sum()))
 # Frozen baseline pre-warning snapshot: all base members, not just future damaged events. Record availability only.
 for label,k in [('pressure_initial',warning),('shock_start',s0),('absorption',r0),('repair_end',r1),('weakening',weak)]:
  q=pool[~pool.maturity.le(k)];cur=D[D.date.eq(k)&D.code.isin(q.index)];L.append(dict(wave=w,landmark=label,date=k,pool=len(q),visible_today=len(cur),unknown_today=len(q)-len(cur),tkn_today=cur.tkn.notna().sum(),gvn_today=cur.gvn.notna().sum()))
# R03 fixed initial W1 base, compare latest within each shock/repair window; no future survival selection. Observe protection then late loss.
fixed=base(W[0][1],W[0][2]);fixed=fixed[~fixed.maturity.le(W[0][4])]
for code,z in fixed.iterrows():
 t=cap(state(by[code],z),z.maturity);r=dict(code=code,name=z['name'],rating=z.rating,type=z['type'],d0=z.d0,y0=z.y0,maturity=z.maturity)
 for w,_,_,_,s0,s1,r0,r1,_ in W:
  for lab,l,u in [('s',s0,s1),('r',r0,r1)]:
   sub=t.loc[l:u];r[w+'_'+lab]=sub.loss.iloc[-1] if len(sub) else np.nan;r[w+'_'+lab+'_n']=len(sub)
 C.append(r)
E=pd.DataFrame(E);H=pd.DataFrame(H);F=pd.DataFrame(F);S=pd.DataFrame(S);X=pd.DataFrame(X);C=pd.DataFrame(C);PTH=pd.DataFrame(PTH)
assert [x['legacy_peak_pool'] for x in A]==validation['peak_counts'];assert not E.duplicated(['wave','code']).any();assert (E.event_date>=E.ref_last).all();assert (S.date>=S.merge(E[['wave','code','event_date']],on=['wave','code']).event_date).all()
# Summary with denominators; counts for complete & not matured only, partial results preserved in detail.
HS=[]
for (w,h),g in H.groupby(['wave','horizon']):
 elig=g[g.complete&~g.maturity_censored];seen=elig[elig.seen];ent=elig[elig.entry_available];pair=ent[ent.first_gvn_gain.notna()];HS.append(dict(wave=w,horizon=h,pool=len(g),complete_not_mature=len(elig),right_censored=(~g.complete).sum(),maturity_censored=g.maturity_censored.sum(),seen=len(seen),unknown=len(elig)-len(seen),positive=seen.last_gain.gt(eps).sum(),half=seen.ratio.ge(.5-eps).sum(),full=seen.last_loss.le(eps).sum(),median_last_gain=seen.last_gain.median(),median_residual=seen.last_loss.median(),entry_pool=len(ent),entry_seen=ent.entry_gain.notna().sum(),entry_positive=ent.entry_gain.gt(eps).sum(),entry_gvn=len(pair),first_gvn_positive=pair.first_gvn_gain.gt(eps).sum(),median_entry_gain=ent.entry_gain.median(),median_entry_adverse=ent.entry_max_adverse.median()))
FS=F.groupby('wave').agg(events=('code','size'),repair_seen=('repair_n',lambda x:x.gt(0).sum()),sparse=('sparse','sum'),fast_half_observed=('fast_half_observed','sum'),delayed_half_observed=('delayed_half_observed','sum'),rebreak=('rebreak','sum'),drop_after_gain=('drop_after_gain','sum'),continued_worse=('continued_worse','sum')).reset_index()
# R04 simple groups; explicit group coverage and fair within-cell support; no target selection by future.
R4=[]
for (w,landmark),g in S.groupby(['wave','landmark']):
 for label,sub in [('all',g),('improved',g[g.observed_improvement.gt(eps)]),('not_improved',g[g.observed_improvement.le(eps)]),('new_low',g[g.observed_new_low]),('prior_change_unknown',g[g.observed_improvement.isna()]),('both_directions',g[g.tkn_today&g.gvn_today]),('one_direction',g[g.tkn_today^g.gvn_today])]:
  elig=sub[sub.complete&~sub.maturity_censored];x=elig[elig.future_gain.notna()];R4.append(dict(wave=w,landmark=landmark,group=label,pool=len(sub),complete=len(elig),anchor_today=elig.observed_today.sum(),future_any=elig.future_seen.sum(),comparable=len(x),unknown=len(elig)-len(x),positive=x.future_gain.gt(eps).sum(),new_low=x.future_new_low.sum(),median_gain=x.future_gain.median()))
# Strict small paired diagnostic: as-of absorption, match improved vs nonimproved by same rating/market/type and tolerances; require two observed current prices; no lookahead. 
M=[]
for w,g in S[(S.landmark=='initial_absorption')&S.observed_improvement.notna()].groupby('wave'):
 lo=g[g.observed_improvement.le(eps)];hi=g[g.observed_improvement.gt(eps)];edges=[]
 for a0 in lo.itertuples():
  for b0 in hi.itertuples():
   if (a0.rating,a0.market,a0.type)!=(b0.rating,b0.market,b0.type) or any(pd.isna(x) for x in [a0.rating,a0.market,a0.type]):continue
   dd=abs(a0.d0-b0.d0);dy=abs(a0.y0-b0.y0)*100;dl=abs(a0.initial_loss-b0.initial_loss)
   if dd<=.25+eps and dy<=10+eps and dl<=10+eps:edges.append((dd/.25+dy/10+dl/10,a0.code,b0.code))
 used=set();lo=lo.set_index('code');hi=hi.set_index('code')
 for _,i,j in sorted(edges):
  if i in used or j in used:continue
  used.update([i,j]);l=lo.loc[i];h=hi.loc[j];M.append(dict(wave=w,nonimproved=i,improved=j,initial_loss_low=l.initial_loss,initial_loss_high=h.initial_loss,complete=bool(l.complete and h.complete and not l.maturity_censored and not h.maturity_censored),gain_nonimproved=l.future_gain,gain_improved=h.future_gain))
# Preserve all details for audit.
for d,n in [(A,'R01_queue_audit'),(B,'R01_reference_pool'),(E,'R01_first_shock_events'),(L,'R04_base_landmark_coverage'),(H,'R02_horizon_detail'),(HS,'R02_horizon_summary'),(F,'R02_behavior_detail'),(FS,'R02_behavior_summary'),(PTH,'R02_observed_paths'),(C,'R03_fixed_base_crosswave'),(S,'R04_asof_landmarks'),(R4,'R04_asof_summary'),(M,'R04_matched_diagnostic'),(X,'R05_entry_path')]:save(d,n)
print('R01',pd.DataFrame(A).to_string(index=False));print('unique events',E.code.nunique(),'repeated',E.code.duplicated().sum());print('R02',pd.DataFrame(HS).to_string(index=False));print('FLAGS',FS.to_string(index=False));print('R04',pd.DataFrame(R4).query("landmark=='initial_absorption' and group in ['all','improved','not_improved','prior_change_unknown']").to_string(index=False));print('M',pd.DataFrame(M).to_string(index=False));print('entry',X.groupby('wave').agg(n=('code','size'),seen=('last_gain','count'),positive=('last_gain',lambda x:x.gt(eps).sum()),gvn=('first_gvn_gain','count'),first_pos=('first_gvn_gain',lambda x:x.gt(eps).sum()),med_gain=('last_gain','median'),med_adverse=('max_adverse','median')).to_string());print('crosswave',len(C),C[['W1_s','W1_r','W2_s','W2_r','W3_s','W3_r']].notna().sum().to_dict())

# New observations strictly after day 5, not reusing day-5 last price.
R=[]
for w,h in [('W1',20),('W2',10)]:
 a5=H[(H.wave==w)&(H.horizon==5)&H.complete&~H.maturity_censored];bh=H[(H.wave==w)&(H.horizon==h)&H.complete&~H.maturity_censored];j=a5.merge(bh,on=['wave','code'],suffixes=('_5','_long'));j=j[j.entry_available_5];joint=j[j.entry_gain_5.notna()&j.entry_gain_long.notna()];z=joint[joint.latest_age_long>5];early=z[z.entry_gain_5>eps];R.append(dict(wave=w,horizon=h,entry_pool=len(j),joint_seen=len(joint),joint_with_new_after5=len(z),median_gain5=z.entry_gain_5.median(),median_gain_long=z.entry_gain_long.median(),early_positive=len(early),later_positive=int(early.entry_gain_long.gt(eps).sum()),later_zero=int(early.entry_gain_long.abs().le(eps).sum()),later_negative=int(early.entry_gain_long.lt(-eps).sum()),median_paired_change=(z.entry_gain_long-z.entry_gain_5).median()))
save(R,'R03_entry_same_member')
j=C[C.W1_s.notna()&C.W3_s.notna()]; early=j[j.W1_s.le(10+eps)];save([dict(fixed_pool=len(C),joint_W1_W3_shock=len(j),first_loss_le10=len(early),third_loss_gt10=int(early.W3_s.gt(10+eps).sum()),third_loss_le10=int(early.W3_s.le(10+eps).sum()),three_shocks_complete=len(C.dropna(subset=['W1_s','W2_s','W3_s'])),six_stages_complete=len(C.dropna(subset=['W1_s','W1_r','W2_s','W2_r','W3_s','W3_r'])))],'R03_late_decline_summary')
# As-of initial shock descriptive loss-bin / freshness comparison. Reference age defined by last baseline date.
Q=[]
for w,g in S[S.landmark.eq('first_shock')].groupby('wave'):
 for field,groups in [('initial_loss',[('10-30',g[g.initial_loss.lt(30)]),('30+',g[g.initial_loss.ge(30)])]),('reference_age',[('<=5',g[g.reference_age.le(5)]),('>5',g[g.reference_age.gt(5)])]),('prior20_valid_days',[('1',g[g.prior20_valid_days.eq(1)]),('2+',g[g.prior20_valid_days.ge(2)])])]:
  for tag,z in groups:
   k=z[z.complete&~z.maturity_censored];q=k[k.future_gain.notna()];Q.append(dict(wave=w,feature=field,group=tag,pool=len(z),complete=len(k),seen=len(q),unknown=len(k)-len(q),positive=int(q.future_gain.gt(eps).sum()),median_gain=q.future_gain.median(),median_initial_loss=k.initial_loss.median()))
save(Q,'R04_first_shock_feature_summary')
