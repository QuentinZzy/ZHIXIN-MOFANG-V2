"""Descriptive joint research. No forecast, no price imputation. Local confidential outputs."""
import argparse,hashlib,re,itertools
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--phase1-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);args=p.parse_args();o=args.out_dir;o.mkdir(parents=True,exist_ok=True)
def save(x,n):pd.DataFrame(x).to_csv(o/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
manifest=pd.read_csv(args.phase1_dir/'input_manifest.csv'); files=[]
for r in manifest.itertuples():
 f=list(args.data_dir.glob('*'+r.date+'.csv'));assert len(f)==1,r.date;assert hashlib.sha256(f[0].read_bytes()).hexdigest()==r.sha256,r.date; t=pd.read_csv(f[0],dtype=str).iloc[:,:22];assert len(t)==r.rows;files.append(t.assign(date=pd.Timestamp(r.date)))
a=pd.concat(files,ignore_index=True).rename(columns={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','省份':'province','地市':'city','区县':'district','所属交易市场':'market','债券类型':'type','是否城投':'lg','更新时间':'time','到期日':'maturity','票面利率(%)':'coupon','债项评级':'bond_rating'});a.maturity=pd.to_datetime(a.maturity,errors='coerce')
for c in ['y','v','d','coupon']:a[c]=pd.to_numeric(a[c],errors='coerce')
v=a[a.date.dt.dayofweek.lt(5)&a.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&a.y.gt(0)&a.d.gt(0)&(a.maturity.isna()|a.maturity.gt(a.date))].copy();v.loc[v.v.le(0),'v']=np.nan
D=v.groupby(['code','date']).agg(y=('y','median'),d=('d','median'),v=('v','median'),n=('y','size'),tkn=('side',lambda x:x.eq('TKN').sum()),gvn=('side',lambda x:x.eq('GVN').sum())).reset_index();dates=sorted(D.date.unique());W=[('W1','10-20','10-27','10-30','11-02','11-03','11-06'),('W2','11-03','11-06','11-16','11-16','11-17','11-20'),('W3','11-17','11-20','11-26','11-27','11-30','12-04')];W=[(w,*[pd.Timestamp('2026-'+x) for x in ts]) for w,*ts in W]
# B01/B02 same phase weights, compare full-cell and observed-cell baseline.
b=pd.read_csv(args.phase1_dir/'B01_matched_cells.csv');old=pd.read_csv(args.phase1_dir/'B02_risk_compensation.csv');B=[]
for key,t in b.groupby(['scenario','axis','wave','phase']):
 w=t.weight; r=dict(zip(['scenario','axis','wave','phase'],key));r.update(cells=len(t),weight=w.sum(),pre_full=np.average(t.extra_static_yield_bp,weights=w),pre_observed=np.average(t.paired_baseline_yield_gap_bp,weights=w),stage=np.average(t.observed_stage_yield_gap_bp,weights=w),extra_loss=np.average(t.extra_price_loss_bp,weights=w));r['composition_delta']=r['pre_observed']-r['pre_full'];r['observed_gap_change']=r['stage']-r['pre_observed'];B.append(r)
B=pd.DataFrame(B);chk=B.merge(old,on=['scenario','axis','wave','phase']);assert len(chk)==len(B);assert np.allclose(chk.pre_full,chk.extra_static_yield_bp,atol=2e-6);assert np.allclose(chk.pre_observed,chk.paired_baseline_yield_gap_bp,atol=2e-6);assert np.allclose(chk.stage,chk.observed_stage_yield_gap_bp,atol=2e-6);save(B,'J00_B_weight_reconciliation')
# C03 freeze first-day eligibility and preserve unknowns
C=[];detail=[]
for w,b0,b1,s0,s1,r0,r1 in W:
 base=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'));s=D[D.date.between(s0,s1)].groupby('code').y.max();q=base.join(s.rename('ys'),how='inner');q['loss']=q.d0*(q.ys-q.y0)*100;q=q[q.loss.ge(10)];last=v[v.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');q=q[~last.maturity.reindex(q.index).le(r1)];z=D[D.date.between(r0,r1)].merge(q,left_on='code',right_index=True);z['gain']=z.d0*(z.ys-z.y)*100;z['ratio']=z.gain/z.loss;first=z[z.date.eq(r0)].set_index('code');later=z[z.date.gt(r0)];end=z[z.date.eq(r1)].set_index('code');latest=later.sort_values('date').drop_duplicates('code',keep='last').set_index('code')
 for label,codes in [('lagging',first[first.ratio.lt(.5)].index),('early_half',first[first.ratio.ge(.5)].index),('first_unknown',q.index.difference(first.index))]:
  t=q.loc[codes].join(first[['gain','ratio']].add_suffix('_first')).join(latest[['gain','ratio','date']].add_suffix('_later')).join(end[['gain','ratio']].add_suffix('_end'));t['wave']=w;t['group']=label;t['change_later']=t.gain_later-t.gain_first;t['change_end']=t.gain_end-t.gain_first;detail.append(t.reset_index());C.append(dict(wave=w,group=label,cohort=len(q),n=len(t),later_seen=t.gain_later.count(),later_unknown=t.gain_later.isna().sum(),later_positive=t.change_later.gt(0).sum(),later_nonpositive=t.change_later.le(0).sum(),later_change_unknown=t.change_later.isna().sum(),end_seen=t.gain_end.count(),end_unknown=t.gain_end.isna().sum(),end_positive=t.change_end.gt(0).sum(),end_nonpositive=t.change_end.le(0).sum(),end_gain_median=t.change_end.median()))
save(C,'J00_C03_denominator');save(pd.concat(detail),'J00_C03_details')
# Freeze pre-shock attributes and day counts. Name stem is an UNVERIFIED issuer clue.
b0,b1=W[0][1:3];pre=D[D.date.between(b0,b1)];base=pre.groupby('code').agg(y0=('y','median'),d0=('d','median'),pre_days=('date','nunique'));last=v[v.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');base=base.join(last[['name','rating','province','city','district','market','type','lg','maturity','coupon','bond_rating']]);base=base[base.maturity.gt(W[-1][-1])&base.rating.isin(['AAA','AA+','AA'])];hist=sorted(a.loc[(a.date<=b1)&a.date.dt.dayofweek.lt(5),'date'].unique())[-20:];base['activity']=a[a.date.isin(hist)].groupby('code').date.nunique().reindex(base.index).fillna(0);base['ab']=pd.cut(base.activity,[-1,1,3,np.inf],labels=['0-1','2-3','4+']).astype(str)
# conservative name stem: remove leading vintage and numeric/standard series suffix. No assertion of identity.
def stem(s):
 s=re.sub(r'^\d{2,4}','',str(s));s=re.sub(r'(?:MTN|SCP|CP|PPN|GN|ABN)?\d{1,3}[A-Z]?$', '',s,flags=re.I);return s if len(s)>=2 and not s.isascii() else ''
base['stem']=base.name.map(stem);base['bond_rating']=base.bond_rating.fillna('unknown');base['district']=base.district.fillna('unknown');base['city']=base.city.fillna('unknown')
# Use daily contemporaneous observations for spreads; no asynchronous matching.
by={k:t.set_index('date').sort_index() for k,t in D.groupby('code')}; stages=[('pre',b0,b1)]+[(w+'_'+ph,l,r) for w,_,_,s0,s1,r0,r1 in W for ph,l,r in [('shock',s0,s1),('repair',r0,r1)]]
P=[];Q=[];R=[];elig=[]
for tier,ctrl in [('name_clue',['stem','rating','province','city','district','market','type','lg','bond_rating']),('peer',['rating','province','city','market','type','lg','bond_rating','ab'])]:
 for key,t in base.groupby(ctrl,dropna=True,observed=True):
  if tier=='name_clue' and not key[0]:continue
  choices=[]
  for x,y in itertools.combinations(t.index,2):
   l,h=base.loc[x],base.loc[y];dd=abs(h.d0-l.d0)
   if (tier=='name_clue' and dd>1) or (tier=='peer' and (dd>.35 or (l.stem and l.stem==h.stem))):continue
   if abs((h.maturity-l.maturity).days)>(370 if tier=='name_clue' else 180):continue
   if pd.isna(l.coupon) or pd.isna(h.coupon) or abs(l.coupon-h.coupon)>1:continue
   common=by[x].loc[b0:b1].index.intersection(by[y].loc[b0:b1].index)
   if not len(common):continue
   # orient by observed pre-day relative yield, not subsequent price
   spread=(by[y].loc[common,'y']-by[x].loc[common,'y'])*100
   if spread.median()<0:x,y=y,x;l,h=h,l;spread=-spread
   choices.append((dd,abs(l.coupon-h.coupon),-len(common),x,y,spread.median()))
  used=set()
  for _,__,___,x,y,g0 in sorted(choices):
   if x in used or y in used:continue
   used.update([x,y]);l,h=base.loc[x],base.loc[y];pid=f'{tier}:{x}:{y}';P.append(dict(pair=pid,tier=tier,low=x,high=y,low_name=l['name'],high_name=h['name'],stem_low=l.stem,stem_high=h.stem,rating=l.rating,province=l.province,city=l.city,district=l.district,market=l.market,type=l['type'],bond_rating=l.bond_rating,low_duration=l.d0,high_duration=h.d0,low_coupon=l.coupon,high_coupon=h.coupon,low_maturity=l.maturity,high_maturity=h.maturity,low_activity=l.activity,high_activity=h.activity,pre_gap=g0));
   j=by[x].join(by[y],lsuffix='_l',rsuffix='_h',how='inner');j['gap']=(j.y_h-j.y_l)*100;j['val_gap']=(j.v_h-j.v_l)*100
   bp=j.loc[b0:b1];yl=bp.y_l.median();yh=bp.y_h.median();
   for stage,sl,sr in stages:
    z=j.loc[sl:sr];ll=by[x].loc[sl:sr];hh=by[y].loc[sl:sr];rec=dict(pair=pid,tier=tier,stage=stage,common_days=len(z),low_days=len(ll),high_days=len(hh),gap=z.gap.median(),delta=z.gap.median()-g0,val_gap=z.val_gap.median(),low_y=z.y_l.median(),high_y=z.y_h.median(),low_loss=(l.d0*(z.y_l-yl)*100).median(),high_loss=(h.d0*(z.y_h-yh)*100).median(),high_tkn=z.tkn_h.sum(),high_gvn=z.gvn_h.sum(),low_tkn=z.tkn_l.sum(),low_gvn=z.gvn_l.sum());Q.append(rec)
    for dt,row in z.iterrows():R.append(dict(pair=pid,stage=stage,date=dt,gap=row.gap,delta=row.gap-g0,val_gap=row.val_gap,low_y=row.y_l,high_y=row.y_h,low_tkn=row.tkn_l,low_gvn=row.gvn_l,high_tkn=row.tkn_h,high_gvn=row.gvn_h))
P=pd.DataFrame(P);Q=pd.DataFrame(Q);R=pd.DataFrame(R);save(P,'J01_pair_base');save(Q,'J01_stage');save(R,'J01_daily');
# fixed denominator wave classification. 5BP sensitivity descriptive; require both shock and repair.
S=[];cases=[]
for (tier,w),t in Q[Q.stage!='pre'].assign(wave=lambda x:x.stage.str[:2]).groupby(['tier','wave']):
 q=t.pivot(index='pair',columns='stage',values='delta');s=q[w+'_shock'];r=q[w+'_repair'];joint=s.notna()&r.notna();
 for th in [3,5,10]:
  widened=s.ge(th);repaired=widened&joint&(r-s).le(-th);worse=widened&joint&(r-s).ge(th);persistent=widened&joint&r.ge(th)&~repaired&~worse;other=widened&joint&~repaired&~worse&~persistent
  S.append(dict(tier=tier,wave=w,threshold=th,pool=len(q),shock_seen=s.count(),repair_seen=r.count(),both=joint.sum(),widened=widened.sum(),widened_repair_unknown=(widened&~joint).sum(),repaired=repaired.sum(),worse=worse.sum(),persistent=persistent.sum(),other=other.sum(),late_widening=(joint&s.lt(th)&r.ge(th)).sum(),shock_narrowed=s.le(-th).sum()))
 if True:
  for pid in q.index:
   sv=s[pid];rv=r[pid];label='shock_unknown' if pd.isna(sv) else 'repair_unknown' if pd.isna(rv) else 'widen_repair' if sv>=5 and rv-sv<=-5 else 'widen_worse' if sv>=5 and rv-sv>=5 else 'widen_persist' if sv>=5 and rv>=5 else 'late_widen' if sv<5 and rv>=5 else 'other';cases.append(dict(pair=pid,tier=tier,wave=w,shock_delta=sv,repair_delta=rv,category=label))
save(S,'J01_migration_summary');save(cases,'J01_case_categories');print('INPUT',len(manifest),len(a),len(v),'baseline',len(base));print(pd.DataFrame(C).to_string(index=False));print(P.groupby('tier').size());print(pd.DataFrame(S).query('threshold==5').to_string(index=False));c=pd.DataFrame(cases).merge(P,on=['pair','tier']);print(c[c.category.isin(['widen_repair','widen_worse','widen_persist','late_widen'])][['tier','wave','category','low_name','high_name','low','high','pre_gap','shock_delta','repair_delta','low_duration','high_duration','type']].to_string(index=False))
# Sensitivity: one adjacent observed market date within each stage, one-to-one matching, no look beyond stage.
# Same-day data take precedence, then nearest chronological unmatched pair. This is a weaker anchor, not a synchronous quote.
K=[];KD=[];dateidx={d:i for i,d in enumerate(dates)}
for p0 in P.itertuples():
 x,y=p0.low,p0.high;l,h=base.loc[x],base.loc[y];bp=by[x].join(by[y],lsuffix='_l',rsuffix='_h',how='inner').loc[b0:b1];yl=bp.y_l.median();yh=bp.y_h.median()
 for stage,sl,sr in stages:
  ll=by[x].loc[sl:sr];hh=by[y].loc[sl:sr];c=[]
  for dl in ll.index:
   for dh in hh.index:
    dist=abs(dateidx[dl]-dateidx[dh]);
    if dist<=1:c.append((dist,max(dl,dh),dl,dh))
  usedl=set();usedh=set();z=[]
  for dist,_,dl,dh in sorted(c):
   if dl in usedl or dh in usedh:continue
   usedl.add(dl);usedh.add(dh);u=ll.loc[dl];t=hh.loc[dh];row=dict(pair=p0.pair,tier=p0.tier,stage=stage,low_date=dl,high_date=dh,lag=dist,gap=(t.y-u.y)*100,val_gap=(t.v-u.v)*100,low_y=u.y,high_y=t.y,low_loss=l.d0*(u.y-yl)*100,high_loss=h.d0*(t.y-yh)*100,low_tkn=u.tkn,low_gvn=u.gvn,high_tkn=t.tkn,high_gvn=t.gvn);z.append(row);KD.append(row)
  df=pd.DataFrame(z);rec=dict(pair=p0.pair,tier=p0.tier,stage=stage,n=len(z),sync=sum(x['lag']==0 for x in z),near=sum(x['lag']==1 for x in z),low_days=len(ll),high_days=len(hh));
  for col in ['gap','val_gap','low_y','high_y','low_loss','high_loss']:rec[col]=df[col].median() if len(df) else np.nan
  rec['delta']=rec['gap']-p0.pre_gap;K.append(rec)
K=pd.DataFrame(K);save(K,'J02_near_date_stages');save(KD,'J02_near_date_details');S2=[];C2=[]
for (tier,w),t in K[K.stage!='pre'].assign(wave=lambda x:x.stage.str[:2]).groupby(['tier','wave']):
 q=t.pivot(index='pair',columns='stage',values='delta');s=q[w+'_shock'];r=q[w+'_repair'];joint=s.notna()&r.notna();g=t.pivot(index='pair',columns='stage',values='gap');
 for th in [3,5,10]:
  wide=s.ge(th);repaired=wide&joint&(r-s).le(-th);worse=wide&joint&(r-s).ge(th);persist=wide&joint&r.ge(th)&~repaired&~worse;other=wide&joint&~repaired&~worse&~persist
  S2.append(dict(tier=tier,wave=w,threshold=th,pool=len(q),shock_seen=s.count(),repair_seen=r.count(),both=joint.sum(),widened=wide.sum(),widened_repair_unknown=(wide&~joint).sum(),repaired=repaired.sum(),worse=worse.sum(),persistent=persist.sum(),other=other.sum(),late_widening=(joint&s.lt(th)&r.ge(th)).sum(),shock_narrowed=s.le(-th).sum(),shock_inversion=g[w+'_shock'].lt(-th).sum(),repair_inversion=g[w+'_repair'].lt(-th).sum()))
 for pid in q.index:
  sv=s[pid];rv=r[pid];label='shock_unknown' if pd.isna(sv) else 'repair_unknown' if pd.isna(rv) else 'widen_repair' if sv>=5 and rv-sv<=-5 else 'widen_worse' if sv>=5 and rv-sv>=5 else 'widen_persist' if sv>=5 and rv>=5 else 'late_widen' if sv<5 and rv>=5 else 'other';C2.append(dict(pair=pid,tier=tier,wave=w,shock_delta=sv,repair_delta=rv,category=label,shock_gap=g.loc[pid,w+'_shock'],repair_gap=g.loc[pid,w+'_repair']))
save(S2,'J02_migration_summary');save(C2,'J02_case_categories');print('NEAR DATE',pd.DataFrame(S2).query('threshold==5').to_string(index=False));c=pd.DataFrame(C2).merge(P,on=['pair','tier']);print(c[(c.category.isin(['widen_repair','widen_worse','widen_persist','late_widen']))|c.shock_gap.lt(-5)|c.repair_gap.lt(-5)][['tier','wave','category','low_name','high_name','low','high','pre_gap','shock_delta','repair_delta','shock_gap','repair_gap','low_duration','high_duration','type']].to_string(index=False));
# Actual fixed cohort path: positive gain then negative (relative to shock low), or repeated below-low observations.
paths=[];flags=[]
for w,b0,b1,s0,s1,r0,r1 in W:
 b=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'));s=D[D.date.between(s0,s1)].groupby('code').y.max();q=b.join(s.rename('ys'),how='inner');q['loss']=q.d0*(q.ys-q.y0)*100;q=q[q.loss.ge(10)];last=v[v.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');q=q[~last.maturity.reindex(q.index).le(r1)];z=D[D.date.between(r0,r1)].merge(q,left_on='code',right_index=True);z['gain']=z.d0*(z.ys-z.y)*100;z['wave']=w;paths.append(z)
 for code,t in z.groupby('code'):
  t=t.sort_values('date');g=t.gain.to_numpy();flags.append(dict(wave=w,code=code,name=last.loc[code,'name'],initial_loss=t.loss.iloc[0],n=len(t),first_gain=g[0],last_gain=g[-1],max_gain=max(g),min_gain=min(g),positive_then_new_low=any(g[i]>0 and g[j]<0 for i in range(len(g)) for j in range(i+1,len(g))),repeated_new_low=sum(g<0)>=2,peak_then_down=any(g[i+1]>g[i] and g[i+2]<g[i+1] for i in range(len(g)-2))))
F=pd.DataFrame(flags);save(F,'J03_cohort_path_flags');save(pd.concat(paths),'J03_cohort_daily_paths');print('PATHS',F.groupby('wave')[['positive_then_new_low','repeated_new_low','peak_then_down']].sum().to_string());print(F[F.positive_then_new_low|F.repeated_new_low|F.peak_then_down].to_string(index=False))
