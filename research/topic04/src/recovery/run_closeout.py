"""Targeted V1.1 closeout. Private research only; reuses first-round results, no new matching or prediction."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--prior-results',type=Path,required=True);p.add_argument('--case-config',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--validation-config',type=Path,required=True);a=p.parse_args();validation=json.loads(a.validation_config.read_text(encoding='utf-8'))
out=a.out_dir.resolve();assert not out.exists() and not out.is_relative_to(a.data_dir.resolve());out.mkdir(parents=True)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def old(n):return pd.read_csv(a.prior_results/(n+'.csv'),dtype={'code':str})
E=old('R01_first_shock_events');B=old('R01_reference_pool');F=old('R02_behavior_detail');P=old('R02_observed_paths');H=old('R02_horizon_detail');S=old('R04_asof_landmarks');C=old('R03_fixed_base_crosswave')
assert len(E)==validation['event_count'] and len(S)==validation['landmark_count']
m=pd.read_csv(a.manifest);rs=[]
for r in m.itertuples():
 f=list(a.data_dir.glob('*'+r.date+'.csv'));assert len(f)==1 and sha(f[0])==r.sha256
 d=pd.read_csv(f[0],dtype=str).iloc[:,:22];assert len(d)==r.rows;rs.append(d.assign(date=pd.Timestamp(r.date)))
raw=pd.concat(rs,ignore_index=True).rename(columns={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','省份':'province','所属交易市场':'market','债券类型':'type','更新时间':'time','到期日':'maturity'})
for col in ['y','v','d']:raw[col]=pd.to_numeric(raw[col],errors='coerce')
raw.maturity=pd.to_datetime(raw.maturity,errors='coerce');v=raw[raw.date.dt.dayofweek.lt(5)&raw.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&raw.y.gt(0)&raw.d.gt(0)&(raw.maturity.isna()|raw.maturity.gt(raw.date))].copy();v.loc[v.v.le(0),'v']=np.nan
assert len(raw)==validation['raw_rows'] and len(v)==validation['valid_rows']
D=v.groupby(['code','date']).agg(y=('y','median'),d=('d','median'),n=('y','size')).reset_index();pv=v[v.v.notna()].groupby(['code','date']).agg(y_pair=('y','median'),valuation=('v','median')).reset_index();D=D.merge(pv,on=['code','date'],how='left');D['gap']=(D.y_pair-D.valuation)*100
for side in ['TKN','GVN']:D=D.merge(v[v.side.eq(side)].groupby(['code','date']).y.median().rename(side.lower()).reset_index(),on=['code','date'],how='left')
dates=sorted(pd.Timestamp(x) for x in v.date.unique());ix={d:i for i,d in enumerate(dates)};cut=dates[-1];by={c:t.set_index('date').sort_index() for c,t in D.groupby('code')}
W={'W1':('10-20','10-27','10-28','10-30','11-02','11-03','11-06','11-09'),'W2':('11-03','11-06','11-09','11-16','11-16','11-17','11-20','11-23'),'W3':('11-17','11-20','11-23','11-26','11-27','11-30','12-04','12-04')};W={w:tuple(pd.Timestamp('2026-'+d) for d in ds) for w,ds in W.items()}
for d in [E,B,F,P,H,S,C]:
 for c in ['date','event_date','ref_last','maturity','peak_date','first_shock']:
  if c in d:d[c]=pd.to_datetime(d[c],errors='coerce')
def save(x,n):pd.DataFrame(x).to_csv(out/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
eps=1e-6
# Use exact source-derived base values, not six-decimal stored numbers, for price arithmetic.
BASE={}
for w,(b0,b1,*_) in W.items():
 BASE[w]=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'))
def path(z):
 t=by[z.code];m=z.maturity;t=t if pd.isna(m) else t[t.index<m];b=BASE[z.wave].loc[z.code];assert abs(b.y0-z.y0)<eps and abs(b.d0-z.d0)<eps
 return t.assign(loss=b.d0*(t.y-b.y0)*100),b
# A: targeted pre-event attributes for all already observed nonexclusive labels (retrospective selection).
X=E.merge(F,on=['wave','code']);flags={'快速修复':'fast_half_observed','滞后修复':'delayed_half_observed','反弹后再跌':'drop_after_gain','持续恶化':'continued_worse'};rows=[]
for label,flag in flags.items():
 for z in X[X[flag]].itertuples():
  b0,b1,*_=W[z.wave];t,b=path(z);h=t.loc[:b1].tail(999);h=h[h.index>=dates[max(0,ix[b1]-19)]];chg=h.y.diff().abs()*100;gap=h.gap.dropna()
  rows.append(dict(behavior=label,wave=z.wave,code=z.code,name=z.name,rating=z.rating,province=z.province,market=z.market,type=z.type,baseline_y=b.y0,baseline_d=b.d0,history_start=dates[max(0,ix[b1]-19)],history_end=b1,history_days=len(h),history_age=ix[b1]-ix[h.index[-1]],history_step_n=chg.count(),median_abs_step_yield_bp=chg.median(),median_abs_step_price_bp=b.d0*chg.median(),history_range_yield_bp=(h.y.max()-h.y.min())*100 if len(h)>=2 else np.nan,gap_days=len(gap),median_gap_yield_bp=gap.median(),median_abs_gap_yield_bp=gap.abs().median(),initial_loss=z.initial_loss,repair_n=z.repair_n,strict_rebreak=z.rebreak,entry_available=pd.notna(z.tkn_entry_y),last_repair_loss=z.last_repair_loss))
A=pd.DataFrame(rows);save(A,'R04_case_pre_attributes');G=A.groupby('behavior').agg(n=('code','size'),unique=('code','nunique'),aaa=('rating',lambda x:x.eq('AAA').sum()),aa_plus=('rating',lambda x:x.eq('AA+').sum()),y_med=('baseline_y','median'),d_med=('baseline_d','median'),history_days_med=('history_days','median'),step_available=('median_abs_step_yield_bp','count'),step_med=('median_abs_step_yield_bp','median'),gap_available=('median_gap_yield_bp','count'),gap_med=('median_gap_yield_bp','median'),abs_gap_med=('median_abs_gap_yield_bp','median'),initial_loss_med=('initial_loss','median')).reset_index();save(G,'R04_case_pre_summary')
# strict pair of divergent retrospective labels within same wave, rating, province, market, type; initial loss and d/y tolerances unchanged. No claim prospectively available.
keys=['wave','rating','province','market','type'];pairs=[]
for i,l in A.iterrows():
 for j,r in A.iloc[i+1:].iterrows():
  if l.behavior==r.behavior or l.code==r.code or any(pd.isna(l[k]) or pd.isna(r[k]) or l[k]!=r[k] for k in keys):continue
  if abs(l.baseline_d-r.baseline_d)<=.25+eps and abs(l.baseline_y-r.baseline_y)*100<=10+eps and abs(l.initial_loss-r.initial_loss)<=10+eps:pairs.append(dict(a=l.code,b=r.code,wave=l.wave,behavior_a=l.behavior,behavior_b=r.behavior))
save(pd.DataFrame(pairs,columns=['a','b','wave','behavior_a','behavior_b']),'R04_case_strict_pairs')
# B: pressure warning full original baseline (including bonds known to mature before later shock); no future membership selection. Count early actual threshold crossing, and chronological replay on all baseline pool.
wa=[];aud=[];early=[];replay=[]
for w,(b0,b1,warning,s0,s1,r0,r1,weak) in W.items():
 # R01_reference_pool excludes known maturity <= s0. Reconstruct only missing members of pre-warning pool from baseline, not all other research.
 b=BASE[w];meta=v[v.date.between(b0,b1)].sort_values(['date','time'],kind='stable').drop_duplicates('code',keep='last').set_index('code');pool=b.join(meta[['name','rating','province','market','type','maturity']]);pool=pool[~pool.maturity.le(warning)]
 event_codes=set(E[E.wave.eq(w)].code);actual=[];seen_warning=0;prior_seen=prior_hit=0;prior_event_hit=0;warning_hit=warning_to_event=0;event_earlier=0
 for code,z in pool.iterrows():
  t=by[code];t=t if pd.isna(z.maturity) else t[t.index<z.maturity];t=t.assign(loss=z.d0*(t.y-z.y0)*100);hist=t[(t.index>b1)&(t.index<s0)];hits=hist[hist.loss>=10];today=t.loc[warning:warning];sh=t.loc[s0:s1];sh=sh[sh.loss>=10]
  prior_seen+=bool(len(hist));prior_hit+=bool(len(hits));prior_event_hit+=bool(len(hits) and code in event_codes);seen_warning+=bool(len(today));warning_hit+=bool(len(today) and today.loss.iloc[0]>=10);warning_to_event+=bool(len(today) and today.loss.iloc[0]>=10 and code in event_codes)
  if len(sh):actual.append((code,sh.index[0]));event_earlier+=bool(len(hits))
  if len(hits):early.append(dict(wave=w,code=code,first_pre_window_hit=hits.index[0],first_pre_window_loss=hits.loss.iloc[0],later_frozen_event=code in event_codes))
 expected=set(zip(E[E.wave.eq(w)].code,E[E.wave.eq(w)].event_date));assert set(actual)==expected
 for day in [d for d in dates if s0<=d<=s1]:
  # Rebuild same-day hit using only history to that day; cumulative first-hit membership is known EOD.
  trunc=D[D.date.between(s0,day)].merge(pool[['y0','d0','maturity']],left_on='code',right_index=True);trunc=trunc[(trunc.maturity.isna()|trunc.date.lt(trunc.maturity)) & ((trunc.y-trunc.y0)*trunc.d0*100>=10)];first=trunc.groupby('code').date.min();known=set(zip(first.index,first));assert known=={(c,d) for c,d in expected if d<=day};replay.append(dict(wave=w,asof=day,new_events=int((first==day).sum()),cumulative_events=len(first),matches_frozen_prefix=True))
 wa.append(dict(wave=w,warning=warning,full_baseline=len(b),eligible_at_warning=len(pool),visible_on_warning=seen_warning,warning_hit=warning_hit,warning_hit_later_shock=warning_to_event,pre_window_seen=prior_seen,pre_window_hit=prior_hit,pre_window_hit_later_shock=prior_event_hit,window_events=len(actual),window_events_with_earlier_hit=event_earlier))
save(wa,'R04_event_availability_audit');save(early,'R04_pre_window_hits');save(replay,'R04_prefix_replay')
# R04 audit previous feature rows using only event date, explicit reference date/feature cutoff; separate outcomes.
J=S.merge(E[['wave','code','event_date','ref_last','maturity']],on=['wave','code'],validate='many_to_one');assert (J.date>=J.event_date).all() and (J.event_date>J.ref_last).all();assert (J.reference_age==J.apply(lambda z:ix[z.date]-ix[z.ref_last],axis=1)).all();assert not (J.maturity.notna() & (J.maturity<=J.date)).any()
for (w,k),g in J.groupby(['wave','landmark']):
 aud.append(dict(wave=w,landmark=k,n=len(g),observed_today=int(g.observed_today.sum()),unknown_today=int((~g.observed_today).sum()),latest_age_gt3=int(g.latest_age.gt(3).sum()),complete_window=int(g.complete.sum()),administrative_censored=int((~g.complete).sum()),maturity_censored=int(g.maturity_censored.sum()),reference_age_med=g.reference_age.median(),both_direction=int((g.tkn_today&g.gvn_today).sum())))
save(aud,'R04_landmark_audit')
# Case timelines: selected ex post. Snapshot before entry, at event, calendar landmarks, first subsequent observation, first positive and first drawdown AFTER positive. Chronological detection, not future label input.
sel=json.loads(a.case_config.read_text(encoding='utf-8'))['case_names']
caseE=E[E.name.isin(sel)].copy();caseE=caseE[~caseE.duplicated(['name','wave'])];snap=[];timeline=[];review=[]
for z in caseE.itertuples():
 t,b=path(z);b0,b1,warning,s0,s1,r0,r1,weak=W[z.wave];dt=z.event_date;entry=z.tkn_entry_y;post=t[t.index>dt];triggers={}
 def add(day,label):triggers.setdefault(day,[]).append(label)
 add(warning,'压力初现(回顾日历)');add(dates[ix[dt]-1],'事件前一数据日(回顾对齐)');add(dt,'窗口首次冲击EOD');add(r0,'初步承接(回顾日历)');add(r1,'修复末(回顾日历)');add(weak,'转弱(回顾日历)')
 if len(post):add(post.index[0],'入场参考后首次观察')
 if pd.notna(entry):
  g=b.d0*(entry-post.y)*100;pos=g[g>eps]
  if len(pos):
   add(pos.index[0],'首次观察入场正收益');later=g[g.index>pos.index[0]];neg=later[later< -eps];
   if len(neg):add(neg.index[0],'正收益后首次转负')
  gv=post[post.gvn.notna()];fav=gv[gv.gvn<entry-eps]
  if len(fav):add(fav.index[0],'首次有利GVN')
 for k,labels in sorted(triggers.items()):
  if pd.notna(z.maturity) and z.maturity<=k:continue
  hist=t.loc[:k];last=hist.iloc[-1];today=hist[hist.index==k];previous=hist[hist.index<k].tail(1);on=len(today)>0;now=today.iloc[0] if on else None;entknown=k>=dt and pd.notna(entry);gain=b.d0*(entry-last.y)*100 if entknown else np.nan;since=t.loc[dt:k] if entknown else t.iloc[:0];# entry reference known only EOD
  # Never import future event loss or entry into earlier snapshots.
  cur_loss=now.loss if on else np.nan;chg=previous.loss.iloc[-1]-cur_loss if on and len(previous) else np.nan
  pos_before=bool(entknown and len(since[since.index>dt]) and ((entry-since[since.index>dt].y)*b.d0*100>eps).any());current_newlow=bool(on and len(hist[(hist.index>b1)&(hist.index<k)]) and cur_loss>hist[(hist.index>b1)&(hist.index<k)].loss.max()+eps)
  snap.append(dict(wave=z.wave,code=z.code,name=z.name,asof=k,retrospective_alignment=';'.join(labels),next_possible_use=dates[ix[k]+1] if ix[k]+1<len(dates) else pd.NaT,baseline_y=b.y0,baseline_d=b.d0,ref_last=z.ref_last,ref_age=ix[k]-ix[z.ref_last],latest_date=hist.index[-1],latest_age=ix[k]-ix[hist.index[-1]],observed_today=on,current_loss=cur_loss,latest_observed_loss=last.loss,change_from_previous=chg,observed_new_low=current_newlow,gap_today=now.gap if on else np.nan,trade_gap_contribution=(previous.y_pair.iloc[-1]-now.y_pair)*100 if on and len(previous) else np.nan,valuation_gap_contribution=(now.valuation-previous.valuation.iloc[-1])*100 if on and len(previous) else np.nan,tkn_today=now.tkn if on else np.nan,gvn_today=now.gvn if on else np.nan,entry_reference=entry if entknown else np.nan,latest_entry_gain=gain,ever_positive_seen=pos_before,credit='未知',executable_quote='未知'))
 for k,r in t.loc[dt:].iterrows():
  timeline.append(dict(wave=z.wave,code=z.code,name=z.name,date=k,age_data=ix[k]-ix[dt],age_calendar=(k-dt).days,y=r.y,valuation=r.valuation,tkn=r.tkn,gvn=r.gvn,residual_loss=r.loss,entry_gain=b.d0*(entry-r.y)*100 if pd.notna(entry) else np.nan))
save(snap,'R04_case_asof_snapshots');save(timeline,'R05_case_paths')
# C: reuse 231 entry paths; no price fill. GVN favorable relative to entry, separate first and later, no simulated sale. Right-censor explicit.
R=[]
for z in E[E.tkn_entry_y.notna()].itertuples():
 t,b=path(z);dt=z.event_date;entry=z.tkn_entry_y;post=t[t.index>dt];gain=b.d0*(entry-post.y)*100;gv=post[post.gvn.notna()];gvg=b.d0*(entry-gv.gvn)*100;fav=gvg[gvg>eps];mature=pd.notna(z.maturity) and z.maturity<=cut;end=min(cut,z.maturity) if mature else cut;pos=gain[gain>eps];after=gain[gain.index>pos.index[0]] if len(pos) else gain.iloc[:0];negative=after[after< -eps];track=np.r_[0,gain.values];dd=np.max(np.maximum.accumulate(track)-track) if len(gain) else np.nan;last=post.iloc[-1] if len(post) else None
 R.append(dict(wave=z.wave,code=z.code,name=z.name,entry_date=dt,entry_y=entry,entry_loss=b.d0*(entry-b.y0)*100,followup_data_days=ix[cut]-ix[dt],calendar_days_to_admin_end=(end-dt).days,maturity_censored=mature,post_n=len(post),last_seen=post.index[-1] if len(post) else pd.NaT,last_seen_age=(cut-post.index[-1]).days if len(post) else np.nan,entry_gain_last=gain.iloc[-1] if len(gain) else np.nan,residual_last=last.loss if len(post) else np.nan,max_adverse=max(0,-gain.min()) if len(gain) else np.nan,max_observed_peak_to_trough=dd,first_positive_date=pos.index[0] if len(pos) else pd.NaT,first_negative_after_positive=negative.index[0] if len(negative) else pd.NaT,first_gvn_date=gv.index[0] if len(gv) else pd.NaT,first_gvn_gain=gvg.iloc[0] if len(gvg) else np.nan,first_favorable_gvn_date=fav.index[0] if len(fav) else pd.NaT,first_favorable_gvn_gain=fav.iloc[0] if len(fav) else np.nan,calendar_wait_to_favorable=(fav.index[0]-dt).days if len(fav) else np.nan,any_price_positive=bool(len(pos)),positive_then_negative=bool(len(negative))))
R=pd.DataFrame(R);assert len(R)==validation['entry_count'];save(R,'R05_entry_review');summary=[]
for w,g in R.groupby('wave'):
 seen=g[g.post_n>0];fav=g[g.first_favorable_gvn_date.notna()];positive=g[g.any_price_positive];summary.append(dict(wave=w,n=len(g),seen=len(seen),unknown=len(g)-len(seen),positive_ever=len(positive),positive_then_negative=int(g.positive_then_negative.sum()),last_positive=int(g.entry_gain_last.gt(eps).sum()),last_negative=int(g.entry_gain_last.lt(-eps).sum()),favorable_gvn=len(fav),positive_but_no_fav_gvn=int((g.any_price_positive&g.first_favorable_gvn_date.isna()).sum()),median_adverse=seen.max_adverse.median(),median_observed_drawdown=seen.max_observed_peak_to_trough.median(),median_favorable_wait_calendar=fav.calendar_wait_to_favorable.median(),max_followup_data=g.followup_data_days.max(),min_followup_data=g.followup_data_days.min(),maturity_censored=int(g.maturity_censored.sum())))
save(summary,'R05_entry_summary');save(R[R.name.isin(sel)],'R05_case_review')
print('PRE',G.to_string(index=False));print('STRICT PAIRS',len(pairs));print('WARN',pd.DataFrame(wa).to_string(index=False));print('AUDIT',pd.DataFrame(aud).to_string(index=False));print('ENTRY',pd.DataFrame(summary).to_string(index=False));print('CASE',R[R.name.isin(sel)][['wave','name','entry_y','entry_gain_last','residual_last','max_adverse','max_observed_peak_to_trough','first_positive_date','first_negative_after_positive','first_favorable_gvn_date','first_favorable_gvn_gain','last_seen','calendar_days_to_admin_end']].to_string(index=False));print('INPUT',len(m));print('OK')
