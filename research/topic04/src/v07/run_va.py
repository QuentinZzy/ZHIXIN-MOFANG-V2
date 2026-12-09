import argparse,hashlib,itertools,re,json
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--case-config',type=Path,required=True);p.add_argument('--validation-config',type=Path,required=True);a=p.parse_args();validation=json.loads(a.validation_config.read_text(encoding='utf-8'));case_config=json.loads(a.case_config.read_text(encoding='utf-8'));o=a.out_dir;o.mkdir(parents=True,exist_ok=True)
def save(x,n):pd.DataFrame(x).to_csv(o/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
m=pd.read_csv(a.manifest);R=[]
for r in m.itertuples():
 f=list(a.data_dir.glob('*'+r.date+'.csv'));assert len(f)==1 and hashlib.sha256(f[0].read_bytes()).hexdigest()==r.sha256;z=pd.read_csv(f[0],dtype=str).iloc[:,:22];assert len(z)==r.rows;R.append(z.assign(date=r.date))
x=pd.concat(R,ignore_index=True).rename(columns={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','债项评级':'bond_rating','省份':'province','地市':'city','所属交易市场':'market','债券类型':'type','是否城投':'lg','更新时间':'time','到期日':'maturity','票面利率(%)':'coupon','行业':'industry','成交-中债(BP)':'bp'})
for c in ['y','v','d','coupon','bp']:x[c]=pd.to_numeric(x[c],errors='coerce')
x.maturity=pd.to_datetime(x.maturity,errors='coerce');dt=pd.to_datetime(x.date);v=x[dt.dt.dayofweek.lt(5)&x.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.d.gt(0)&(x.maturity.isna()|x.maturity.gt(dt))].copy();v.loc[v.v.le(0),'v']=np.nan;v['v_check']=v.v.where(((v.y-v.v)*100-v.bp).abs().le(.011))
D=v.groupby(['code','date']).agg(y=('y','median'),val=('v','median'),val_check=('v_check','median'),d=('d','median'),n=('y','size')).reset_index();D=D.merge(v.sort_values(['date','time']).drop_duplicates(['code','date'],keep='last')[['code','date','name','rating','bond_rating','province','city','market','type','lg','industry','coupon','maturity']],on=['code','date']);D=D.merge(v[v.side.isin(['TKN','GVN'])].groupby(['code','date','side']).y.median().unstack().reset_index(),on=['code','date'],how='left')
dates=sorted(x.loc[dt.dt.dayofweek.lt(5),'date'].unique());idx={d:i for i,d in enumerate(dates)};D['i']=D.date.map(idx);D=D.sort_values(['code','i']);g=D.groupby('code')
for c in ['y','i','val','TKN','GVN']:D['next_'+c]=g[c].shift(-1)
D['prior_age']=D.i-g.i.shift();D['next_age']=D.next_i-D.i;D['gap']=(D.y-D.val)*100;D['next_gap']=(D.next_y-D.next_val)*100
# Topic01 R06: weakening takes precedence on overlapping days; 12/4 preliminary weakening.
def phase(d):
 s=d[5:]
 if s<='10-27':return '常态'
 if s in ['11-09','11-23','12-04']:return '修复转弱'
 if s in ['10-28','10-29','11-10','11-11','11-12','11-13','11-24','11-25']:return '压力积累'
 if s in ['10-30','11-02','11-16','11-26','11-27']:return '压力释放'
 if s in ['11-03','11-17','11-30']:return '有效承接'
 if s in ['11-04','11-05','11-06','11-18','11-19','11-20','12-01','12-02','12-03']:return '持续修复'
 return '未分类'
def wave(d):return 'W1' if d<='2026-11-06' else ('W2' if d<='2026-11-20' else 'W3')
D['phase']=D.date.map(phase);D['wave']=D.date.map(wave);D['e_trade']=(D.y-D.next_y)*100;D['e_val']=(D.val-D.next_y)*100;D['e_valcheck']=(D.val_check-D.next_y)*100
save([dict(date=d,phase=phase(d),wave=wave(d),bond_days=(D.date==d).sum(),raw_rows=(x.date==d).sum()) for d in dates],'VA00_calendar');save([dict(files=len(m),raw=len(x),valid=len(v),bond_days=len(D),codes=D.code.nunique(),val_rows=v.v.notna().sum(),val_checked_rows=v.v_check.notna().sum())],'VA00_quality')
def eligible(t,h):
 q=t[t.i.le(len(dates)-1-h)].copy();end=pd.to_datetime(q.i.add(h).map(dict(enumerate(dates))));return q[q.maturity.isna()|q.maturity.gt(end)]
def metrics(q,h):
 z=q[q.next_age.le(h)&q.val.notna()];e=z.e_trade.abs();f=z.e_val.abs();out=dict(pool=len(q),val_present=q.val.notna().sum(),next_seen=q.next_age.le(h).sum(),joint=len(z),trade_mae=e.mean(),val_mae=f.mean(),trade_med=e.median(),val_med=f.median(),trade_p90=e.quantile(.9),val_p90=f.quantile(.9),trade_signed=z.e_trade.median(),val_signed=z.e_val.median(),trade_closer=(e<f-1e-8).sum(),val_closer=(f<e-1e-8).sum(),tie=((e-f).abs()<=1e-8).sum(),gap_med=q.gap.median(),gap_abs_p90=q.gap.abs().quantile(.9),gap_positive_gt5=(q.gap>5+1e-8).sum(),gap_negative_lt5=(q.gap< -5-1e-8).sum(),prior_seen_5=q.prior_age.le(5).sum(),prior_age_median=q.prior_age.median(),next_age_median=z.next_age.median(),unknown_maturity=q.maturity.isna().sum());assert out['joint']==out['trade_closer']+out['val_closer']+out['tie'];return out
S=[];Daily=[];Q=D[D.date.ge('2026-10-08')]
for h in [1,3,5]:
 for (ph,w),t in Q.groupby(['phase','wave']):S.append(dict(scope='wave',phase=ph,wave=w,h=h,**metrics(eligible(t,h),h)))
 for ph,t in Q.groupby('phase'):S.append(dict(scope='pooled',phase=ph,wave='all',h=h,**metrics(eligible(t,h),h)))
 for d,t in Q.groupby('date'):Daily.append(dict(date=d,phase=phase(d),wave=wave(d),h=h,**metrics(eligible(t,h),h)))
 for label,t in [('Sep+Oct',D[D.phase.eq('常态')]),('checked_val',Q.assign(val=lambda q:q.val_check,e_val=lambda q:q.e_valcheck))]:
  for ph,u in t.groupby('phase'):S.append(dict(scope=label,phase=ph,wave='all',h=h,**metrics(eligible(u,h),h)))
save(S,'VA01_phase');save(Daily,'VA01_daily');Z=[]
for sd in ['TKN','GVN']:
 q=Q[Q[sd].notna() & Q['next_'+sd].notna()].copy();q['e_trade']=(q[sd]-q['next_'+sd])*100;q['e_val']=(q.val-q['next_'+sd])*100
 for ph,t in q.groupby('phase'):Z.append(dict(side=sd,phase=ph,h=1,**metrics(eligible(t,1),1)))
save(Z,'VA01_direction_sensitivity')
# Gap closure, including non-closing cases and signed decomposition.
E=eligible(Q,3);E=E[E.next_age.le(3)&E.val.notna()&E.next_val.notna()].copy();E['trade_move']=(E.next_y-E.y)*100;E['val_move']=(E.next_val-E.val)*100;E['closure']=E.gap.abs()-E.next_gap.abs();E['direction']=np.sign(E.gap);E['trade_toward']=-E.trade_move*E.direction;E['val_toward']=E.val_move*E.direction
G=[]
for (ph,w,side),u in E[E.gap.abs().gt(5+1e-8)].groupby(['phase','wave','direction']):
 cl=u[u.closure.gt(1e-8)];G.append(dict(phase=ph,wave=w,gap_sign=side,n=len(u),closed=len(cl),widened=(u.closure< -1e-8).sum(),same_sign_persist=((np.sign(u.next_gap)==side)&(u.next_gap.abs()>5)).sum(),overshoot=(np.sign(u.next_gap)==-side).sum(),trade_only=((cl.trade_toward>1e-8)&(cl.val_toward<=1e-8)).sum(),val_only=((cl.trade_toward<=1e-8)&(cl.val_toward>1e-8)).sum(),both=((cl.trade_toward>1e-8)&(cl.val_toward>1e-8)).sum(),trade_median=cl.trade_toward.median(),val_median=cl.val_toward.median()))
save(G,'VA05_gap_paths');save(E[['code','date','phase','wave','y','val','gap','next_y','next_val','next_age','next_gap','trade_toward','val_toward','closure']],'VA05_gap_details')
# Peer references: current peer trade plus median pre-date common-day spread; no current target price used in matching.
def stem(s):
 s=re.sub(r'[（(][^）)]*[）)]$','',str(s));s=re.sub(r'^[A-Z]?\d{2,4}','',s);s=re.sub(r'(?:MTN|SCP|CP|PPN|GN|ABN)?\d{1,3}[A-Z]?$','',s,flags=re.I);return s if len(s)>=2 and not s.isascii() else ''
D['stem']=D.name.map(stem);H={k:dict(zip(t.i,t.y)) for k,t in D.groupby('code')};M=[];pairs=[];ctrl=['rating','province','city','market','type','lg','industry','bond_rating'];verified={frozenset(pair) for pair in case_config['verified_pairs']}
for date,t in D[D.date.ge('2026-10-08')].groupby('date'):
 i=idx[date];t=t.copy();hist={k:{d:y for d,y in H[k].items() if i-20<=d<i} for k in t.code};anchors={k:{'static':[],'behavior':[],'issuer':[]} for k in t.code};t['bond_rating']=t.bond_rating.fillna('未披露')
 for _,u in t.groupby(ctrl,dropna=True):
  records=list(u[u.rating.isin(['AAA','AA+','AA']) & u.coupon.notna() & u.maturity.notna()].itertuples())
  for l,r in itertools.combinations(records,2):
   if abs(l.d-r.d)>.25 or abs((l.maturity-r.maturity).days)>180 or abs(l.coupon-r.coupon)>1:continue
   hl,hr=hist[l.code],hist[r.code];c=sorted(hl.keys()&hr.keys());
   if len(c)<2:continue
   yl=np.array([hl[k] for k in c]);yr=np.array([hr[k] for k in c]);sp=(yl-yr)*100;off=np.median(sp);mad=np.median(np.abs(sp-off));change=np.median(np.abs(np.diff(yl)-np.diff(yr)))*100;beh=len(c)>=3 and mad<=3+1e-8 and change<=5+1e-8 and max(len(hl),len(hr))<=2*min(len(hl),len(hr));same=bool(l.stem and l.stem==r.stem);confirmed=frozenset([l.code,r.code]) in verified;typ='issuer' if confirmed else ('clue' if same else 'static')
   if typ=='clue':continue
   pairs.append(dict(date=date,phase=phase(date),wave=wave(date),left=l.code,right=r.code,tier=typ,prior_common=len(c),prior_spread=off,prior_spread_mad=mad,prior_change_diff=change,behavior=beh,left_y=l.y,right_y=r.y,left_val=l.val,right_val=r.val,current_spread=(l.y-r.y)*100,spread_shift=(l.y-r.y)*100-off,left_activity=len(hl),right_activity=len(hr)))
   for tar,peer,s in [(l,r,off),(r,l,-off)]:
    rec=(peer.y+s/100,peer.code,len(c));anchors[tar.code][typ].append(rec)
    if typ=='static' and beh:anchors[tar.code]['behavior'].append(rec)
 for r in t.itertuples():
  row=dict(code=r.code,name=r.name,date=date,phase=phase(date),wave=wave(date),y=r.y,val=r.val,prior_age=r.prior_age,next_age=r.next_age,next_y=r.next_y,maturity=r.maturity,i=i)
  for typ in ['static','behavior','issuer']:
   q=anchors[r.code][typ];row[typ]=np.median([z[0] for z in q]) if q else np.nan;row[typ+'_n']=len(q);row[typ+'_peers']=';'.join(z[1] for z in q);row[typ+'_common_min']=min([z[2] for z in q],default=np.nan)
  M.append(row)
M=pd.DataFrame(M);P=pd.DataFrame(pairs);save(M,'VA02_anchors');save(P,'VA04_peer_pairs');K=[];C=[]
for h in [1,3,5]:
 for ph,t in M.groupby('phase'):
  q=eligible(t,h)
  for typ in ['val','static','behavior','issuer']:
   sub=q[q[typ].notna()&q.next_age.le(h)];joint=sub[sub.val.notna()];err=(joint[typ]-joint.next_y).abs()*100;tr=(joint.y-joint.next_y).abs()*100;va=(joint.val-joint.next_y).abs()*100;K.append(dict(phase=ph,h=h,anchor=typ,pool=len(q),anchor_present=q[typ].notna().sum(),next_seen=q.next_age.le(h).sum(),anchor_next=len(sub),common_with_val=len(joint),anchor_med=err.median(),trade_med=tr.median(),val_med=va.median(),anchor_p90=err.quantile(.9),trade_p90=tr.quantile(.9),val_p90=va.quantile(.9),anchor_closer_trade=(err<tr-1e-8).sum(),anchor_closer_val=(err<va-1e-8).sum()))
  z=q[q.next_age.le(h)&q[['val','static','behavior']].notna().all(axis=1)];row=dict(phase=ph,h=h,n=len(z))
  for typ in ['val','y','static','behavior']:row[typ+'_med']=((z[typ]-z.next_y)*100).abs().median()
  C.append(row)
save(K,'VA02_coverage_common');save(C,'VA02_four_anchor_common');print('QUALITY',len(m),len(x),len(v),len(D));print(pd.DataFrame(S).query("scope=='pooled' and h==1")[['phase','pool','joint','trade_med','val_med','trade_p90','val_p90','gap_med','gap_abs_p90','trade_closer','val_closer','tie']].to_string(index=False));print('PEERS',len(P));print(pd.DataFrame(K).query("h==3 and anchor!='val'").to_string(index=False));print(pd.DataFrame(C).query('h==3').to_string(index=False))
# VA01 additional reference freshness: compare previous observed date's two anchors on target current observed date; no same-day estimate substituted.
D['prior_y']=D.groupby('code').y.shift();D['prior_val']=D.groupby('code').val.shift();D['prior_phase']=D.groupby('code').phase.shift();D['prior_e_trade']=(D.prior_y-D.y)*100;D['prior_e_val']=(D.prior_val-D.y)*100;D['age_band']=pd.cut(D.prior_age,[0,1,3,5,10,np.inf],labels=['1','2-3','4-5','6-10','>10']);F=[]
for (ph,age),q in D[D.date.ge('2026-10-08')&D.prior_val.notna()].groupby(['phase','age_band'],observed=True):
 t=q.prior_e_trade.abs();u=q.prior_e_val.abs();F.append(dict(target_phase=ph,age=age,n=len(q),trade_med=t.median(),val_med=u.median(),trade_p90=t.quantile(.9),val_p90=u.quantile(.9),trade_closer=(t<u-1e-8).sum(),val_closer=(u<t-1e-8).sum()))
save(F,'VA01_freshness');city=[]
for h in [1,3,5]:
 for ph,t in D[D.date.ge('2026-10-08')&D.lg.eq('是')].groupby('phase'):city.append(dict(phase=ph,h=h,**metrics(eligible(t,h),h)))
save(city,'VA01_city_sensitivity')
# Day-equal sensitivity and destination state: phase transition is observational, not a causal regime test.
T=[];Q=D[D.date.ge('2026-10-08')].copy();Q['next_phase']=Q.next_i.map({i:phase(d) for i,d in enumerate(dates)})
for h in [1,3,5]:
 for (ph,dest),t in Q.groupby(['phase','next_phase']):
  q=eligible(t,h);z=q[q.next_age.le(h)&q.val.notna()];T.append(dict(phase=ph,next_phase=dest,h=h,n=len(z),trade_med=z.e_trade.abs().median(),val_med=z.e_val.abs().median()))
save(T,'VA01_transition');
# Persistent dislocation: full eligible pool, compare first valid follow-up, do not substitute for no observation.
L=[]
for (ph,w),t in Q.groupby(['phase','wave']):
 for h in [1,3,5]:
  q=eligible(t,h);q=q[q.gap.gt(5+1e-8)];z=q[q.next_age.le(h)&q.next_val.notna()];L.append(dict(phase=ph,wave=w,h=h,pool=len(q),seen=len(z),unknown=len(q)-len(z),persistent_positive=(z.next_gap>5+1e-8).sum(),within5=(z.next_gap.abs()<=5+1e-8).sum(),negative_lt5=(z.next_gap< -5-1e-8).sum(),same_day_multirecord=(q.n>=2).sum(),next_trade_y_up=(z.next_y>z.y+1e-8).sum(),next_trade_y_down=(z.next_y<z.y-1e-8).sum()))
save(L,'VA05_persistence')
# Behavior diagnostics in a separate non-pricing tier. Same market/type/city-bond flag, >=3 prior common days and prior path criteria; compare static attributes separately. No numeric peer anchor for different attributes.
B=[]
for date,t in D[D.date.ge('2026-10-08')].groupby('date'):
 i=idx[date];hist={k:{d:y for d,y in H[k].items() if i-20<=d<i} for k in t.code};t=t[t.code.map(lambda k:len(hist[k])>=3)]
 for _,u in t.groupby(['market','type','lg'],dropna=True):
  for l,r in itertools.combinations(u.itertuples(),2):
   if l.stem and l.stem==r.stem:continue
   hl,hr=hist[l.code],hist[r.code];c=sorted(hl.keys()&hr.keys());
   if len(c)<3 or max(len(hl),len(hr))>2*min(len(hl),len(hr)):continue
   yl=np.array([hl[k] for k in c]);yr=np.array([hr[k] for k in c]);sp=(yl-yr)*100;off=np.median(sp);mad=np.median(abs(sp-off));dif=np.median(abs(np.diff(yl)-np.diff(yr)))*100
   if mad>3+1e-8 or dif>5+1e-8:continue
   static=(l.rating==r.rating and l.province==r.province and l.city==r.city and abs(l.d-r.d)<=.25 and l.industry==r.industry)
   B.append(dict(date=date,phase=phase(date),wave=wave(date),left=l.code,right=r.code,left_name=l.name,right_name=r.name,left_lg=l.lg,right_lg=r.lg,left_rating=l.rating,right_rating=r.rating,left_province=l.province,right_province=r.province,left_d=l.d,right_d=r.d,prior_common=len(c),prior_spread=off,prior_mad=mad,prior_change_diff=dif,current_spread=(l.y-r.y)*100,spread_shift=(l.y-r.y)*100-off,static_basic=static))
B=pd.DataFrame(B);save(B,'VA04_behavior_diagnostic');
if len(B):
 U=B.groupby(['phase','static_basic']).spread_shift.agg(n='size',median=lambda s:s.abs().median(),gt5=lambda s:(s.abs()>5+1e-8).sum()).reset_index();save(U,'VA04_behavior_diagnostic_summary');print('behavior diagnostic',len(B));print(U.to_string(index=False))
# Case-level rows from established case library, plus static/behavior conflict cases. No full cash flow values fabricated.
case_codes=set(case_config['case_codes']);case_codes.update(P.loc[P.spread_shift.abs().ge(5),'left']);case_codes.update(P.loc[P.spread_shift.abs().ge(5),'right']);case_codes.update(P.loc[P.behavior,'left']);case_codes.update(P.loc[P.behavior,'right']);M[M.code.isin(case_codes)].to_csv(o/'VA02_case_paths.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
# All references vs subsequent observations are descriptive. Data integrity assertions.
assert len(m)==validation['input_files'] and len(x)==validation['raw_rows'] and len(v)==validation['valid_rows'] and not D.duplicated(['code','date']).any();assert (D.next_age.dropna()>0).all();assert (M.behavior_n<=M.static_n).all();assert not M.duplicated(['code','date']).any();assert all(M.loc[M[typ].isna(),typ+'_n'].eq(0).all() for typ in ['static','behavior','issuer']);print('VALIDATION PASS')
# Fixed-member gap migration across pre/shock/repair: daily median by stage, not synchronous across bonds.
W=[('W1','2026-10-20','2026-10-27','2026-10-30','2026-11-02','2026-11-03','2026-11-06'),('W2','2026-11-03','2026-11-06','2026-11-16','2026-11-16','2026-11-17','2026-11-20'),('W3','2026-11-17','2026-11-20','2026-11-26','2026-11-27','2026-11-30','2026-12-04')];A=[];AS=[]
for w,b0,b1,s0,s1,r0,r1 in W:
 q=[]
 for lab,start,end in [('pre',b0,b1),('shock',s0,s1),('repair',r0,r1)]:
  z=D[D.date.between(start,end)&D.val.notna()];q.append(z.groupby('code')[['y','val','gap']].median().add_prefix(lab+'_'))
 j=q[0].join(q[1],how='left').join(q[2],how='left');mat=D[D.date.between(b0,b1)].sort_values('date').drop_duplicates('code',keep='last').set_index('code').maturity.reindex(j.index);mature=mat.le(pd.Timestamp(r1));mature_excluded=int(mature.sum());j=j[~mature];j['wave']=w;j['matched']=j[['shock_gap','repair_gap']].notna().all(axis=1);j['return_within5']=j.repair_gap.abs().le(5+1e-8);j['shock_positive5']=j.shock_gap.gt(5+1e-8);A.append(j.reset_index());k=j[j.matched];z=k[k.shock_positive5];AS.append(dict(wave=w,pre_pool=len(j),mature_excluded=mature_excluded,matched=len(k),matched_pre_gap=k.pre_gap.median(),matched_shock_gap=k.shock_gap.median(),matched_repair_gap=k.repair_gap.median(),shock_positive5=len(z),repair_within5=z.return_within5.sum(),repair_positive5=(z.repair_gap>5+1e-8).sum(),repair_negative5=(z.repair_gap< -5-1e-8).sum(),matched_pre_y=k.pre_y.median(),matched_repair_y=k.repair_y.median(),same_member_y_delta_bp=((k.repair_y-k.pre_y)*100).median()))
save(pd.concat(A,ignore_index=True),'VA05_fixed_cohort');save(AS,'VA05_fixed_cohort_summary');print('FIXED',pd.DataFrame(AS).to_string(index=False))
# Known-issuer and confirmed distinct-issuer cases. Retain one historical common day only as case-level weak evidence; do not insert into strict VA02.
known=case_config['known_cases'];L=[]
for name,l,r in known:
 j=D[D.code.eq(l)].set_index('date').join(D[D.code.eq(r)].set_index('date'),how='inner',lsuffix='_l',rsuffix='_r').sort_index()
 for day,z in j.iterrows():
  if day<'2026-10-08':continue
  h=j[(j.i_l<z.i_l)&(j.i_l>=z.i_l-20)];g=(h.y_l-h.y_r)*100;off=g.median();L.append(dict(case=name,date=day,phase=phase(day),left=l,right=r,left_y=z.y_l,right_y=z.y_r,left_val=z.val_l,right_val=z.val_r,left_TKN=z.TKN_l,right_TKN=z.TKN_r,left_GVN=z.GVN_l,right_GVN=z.GVN_r,prior_common=len(h),prior_gap=off,actual_gap=(z.y_l-z.y_r)*100,left_peer_ref=z.y_r+off/100,right_peer_ref=z.y_l-off/100,left_next_y=z.next_y_l,right_next_y=z.next_y_r,left_next_age=z.next_age_l,right_next_age=z.next_age_r,prior_common_dates=';'.join(h.index)))
save(L,'VA03_verified_case_comparison');D[D.code.isin(case_codes)][['code','name','date','phase','y','val','TKN','GVN','n','d','coupon','maturity','rating','next_y','next_age']].to_csv(o/'VA06_case_daily_evidence.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
# Current-day evidence not right-censored; distinguish reference coverage from subsequent comparison coverage.
U=[]
for ph,t in Q.groupby('phase'):
 U.append(dict(phase=ph,dates=t.date.nunique(),bond_days=len(t),valuation_present=t.val.notna().sum(),gap_median=t.gap.median(),gap_abs_p90=t.gap.abs().quantile(.9),gap_positive5=(t.gap>5+1e-8).sum(),gap_negative5=(t.gap< -5-1e-8).sum()))
save(U,'VA01_current_state');print('CURRENT',pd.DataFrame(U).to_string(index=False));print('FINAL PASS')
