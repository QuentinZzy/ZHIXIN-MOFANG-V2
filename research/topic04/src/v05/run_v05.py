"""V0.5 risk compensation, liquidity economics and value-anchor cases; descriptive research only."""
import argparse,hashlib,re,itertools,json
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--v02',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--case-config',type=Path,required=True);args=p.parse_args();case_config=json.loads(args.case_config.read_text(encoding='utf-8'));o=args.out_dir;o.mkdir(parents=True,exist_ok=True)
def save(x,n):pd.DataFrame(x).to_csv(o/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
manifest=pd.read_csv(args.v02/'input_manifest.csv');rows=[]
for r in manifest.itertuples():
 f=list(args.data_dir.glob('*'+r.date+'.csv'));assert len(f)==1 and hashlib.sha256(f[0].read_bytes()).hexdigest()==r.sha256;z=pd.read_csv(f[0],dtype=str).iloc[:,:22];assert len(z)==r.rows;rows.append(z.assign(date=pd.Timestamp(r.date)))
a=pd.concat(rows,ignore_index=True).rename(columns={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','省份':'province','地市':'city','区县':'district','所属交易市场':'market','债券类型':'type','是否城投':'lg','更新时间':'time','到期日':'maturity','票面利率(%)':'coupon','债项评级':'bond_rating','经纪商':'broker','行业':'industry','成交-中债(BP)':'bp'})
a.maturity=pd.to_datetime(a.maturity,errors='coerce')
for c in ['y','v','d','coupon','bp']:a[c]=pd.to_numeric(a[c],errors='coerce')
v=a[a.date.dt.dayofweek.lt(5)&a.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&a.y.gt(0)&a.d.gt(0)&(a.maturity.gt(a.date))].copy();v.loc[v.v.le(0),'v']=np.nan
D=v.groupby(['code','date']).agg(y=('y','median'),d=('d','median'),v=('v','median'),n=('y','size')).reset_index();D=D.merge(v[v.side.isin(['GVN','TKN'])].groupby(['code','date','side']).y.median().unstack().reset_index(),on=['code','date'],how='left');by={k:t.set_index('date').sort_index() for k,t in D.groupby('code')};W=[('W1','10-20','10-27','10-30','11-02','11-03','11-06'),('W2','11-03','11-06','11-16','11-16','11-17','11-20'),('W3','11-17','11-20','11-26','11-27','11-30','12-04')];W=[(w,*[pd.Timestamp('2026-'+x) for x in ts]) for w,*ts in W];b0,b1=W[0][1:3];stages=[('pre',b0,b1)]+[(w+'_'+ph,l,r) for w,_,_,s0,s1,r0,r1 in W for ph,l,r in [('shock',s0,s1),('repair',r0,r1)]]
base=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'));last=v[v.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');base=base.join(last[['name','rating','province','city','district','market','type','lg','maturity','coupon','bond_rating','industry']]);base=base[base.maturity.gt(W[-1][-1])&base.rating.isin(['AAA','AA+','AA'])];hist=sorted(a.loc[(a.date<=b1)&a.date.dt.dayofweek.lt(5),'date'].unique())[-20:];base['activity']=a[a.date.isin(hist)].groupby('code').date.nunique().reindex(base.index).fillna(0);base['ab']=pd.cut(base.activity,[-1,1,3,np.inf],labels=['0-1','2-3','4+']).astype(str)
def stem(s):
 s=re.sub(r'[（(][^）)]*[）)]$','',str(s));s=re.sub(r'^\d{2,4}','',s);s=re.sub(r'(?:MTN|SCP|CP|PPN|GN|ABN)?\d{1,3}[A-Z]?$','',s,flags=re.I);return s if len(s)>=2 and not s.isascii() else ''
base=base[base.coupon.notna()];base['stem']=base.name.map(stem);base[['bond_rating','city','district']]=base[['bond_rating','city','district']].fillna('unknown')
# Fixed ex ante matching, no future outcomes in selection.
common=['market','type','lg','industry','bond_rating'];configs={'duration':common+['rating','province','city','ab'],'credit':common+['province','city','ab'],'region':common+['rating','ab'],'liquidity':common+['rating','province','city']};P=[]
pre={k:set(t.loc[b0:b1].index) for k,t in by.items()}
for axis,ctrl in configs.items():
 for _,t in base.groupby(ctrl,dropna=True,observed=True):
  for x,z in itertools.combinations(t.to_dict('index').items(),2):
   i,l=x;j,h=z
   if axis=='duration':
    if l['d0']>h['d0']:i,j,l,h=j,i,h,l
    if not .5<=h['d0']-l['d0']<=2 or abs((h['maturity']-l['maturity']).days)>900:continue
   elif axis=='credit':
    if {l['rating'],h['rating']}!={'AAA','AA+'}:continue
    if h['rating']=='AAA':i,j,l,h=j,i,h,l
   elif axis=='region':
    if pd.isna(l['province']) or pd.isna(h['province']) or l['province']==h['province']:continue
    if l['y0']>h['y0']:i,j,l,h=j,i,h,l
   else:
    if l['activity']<h['activity']:i,j,l,h=j,i,h,l
    if l['activity']<4 or h['activity']>1:continue
   dd=abs(h['d0']-l['d0']);same=bool(l['stem'] and l['stem']==h['stem'])
   if axis!='duration' and (dd>.25 or abs((h['maturity']-l['maturity']).days)>180):continue
   if abs(h['coupon']-l['coupon'])>1 or (same and axis in ['region','credit']):continue
   P.append(dict(axis=axis,low=i,high=j,low_name=l['name'],high_name=h['name'],low_y0=l['y0'],high_y0=h['y0'],low_d=l['d0'],high_d=h['d0'],low_act=l['activity'],high_act=h['activity'],low_region=l['province'],high_region=h['province'],low_rating=l['rating'],high_rating=h['rating'],same_stem=same,pre_gap=(h['y0']-l['y0'])*100,pre_common=len(pre[i]&pre[j]),duration_diff=dd))
P=pd.DataFrame(P);P['pair_id']=P.axis+':'+P.low+':'+P.high;P['target']=pd.cut(P.pre_gap.round(8),[-np.inf,0,5,15,25,np.inf],labels=['negative','0-5','5-15','15-25','25+'],right=False).astype(str);P['selected']=False
def disjoint(t):
 used=set();keep=[]
 for k,r in t.iterrows():
  if r.low in used or r.high in used:continue
  keep.append(k);used.update([r.low,r.high])
 return keep
for (axis,band),t in P[P.target.isin(['5-15','15-25'])].groupby(['axis','target']):
 t=t.assign(target_distance=(t.pre_gap-(10 if band=='5-15' else 20)).abs()).sort_values(['same_stem','pre_common','target_distance','duration_diff','pair_id'],ascending=[False,False,True,True,True]);P.loc[disjoint(t),'selected']=True
save(P,'B05_pair_pool');print('BASE',len(manifest),len(a),len(v),len(base));print(P.groupby(['axis','target']).agg(pairs=('pair_id','size'),selected=('selected','sum'),pre_common=('pre_common',lambda x:x.gt(0).sum())).to_string(),flush=True)
rows=[]
for r in P[P.selected].itertuples():
 l,h=by[r.low],by[r.high];j=l.join(h,lsuffix='_l',rsuffix='_h',how='inner')
 for w,_,_,s0,s1,r0,r1 in W:
  row=dict(axis=r.axis,target=r.target,pair_id=r.pair_id,low=r.low,high=r.high,wave=w,pre_gap=r.pre_gap,pre_common=r.pre_common,low_y0=r.low_y0,high_y0=r.high_y0,low_d=r.low_d,high_d=r.high_d)
  for ph,st,en in [('shock',s0,s1),('repair',r0,r1)]:
   x,y=l.loc[st:en],h.loc[st:en];z=j.loc[st:en];yl,yh=x.y.median(),y.y.median();row.update({ph+'_low_seen':len(x)>0,ph+'_high_seen':len(y)>0,ph+'_common_days':len(z),ph+'_low_y':yl,ph+'_high_y':yh,ph+'_gap':(yh-yl)*100,ph+'_extra_loss':(yh-r.high_y0)*100*r.high_d-(yl-r.low_y0)*100*r.low_d,ph+'_common_gap':((z.y_h-z.y_l)*100).median(),ph+'_common_val_gap':((z.v_h-z.v_l)*100).median(),ph+'_common_tkn_gap':((z.TKN_h-z.TKN_l)*100).median(),ph+'_common_gvn_gap':((z.GVN_h-z.GVN_l)*100).median(),ph+'_high_last':y.index[-1] if len(y) else pd.NaT,ph+'_low_last':x.index[-1] if len(x) else pd.NaT})
  rows.append(row)
F=pd.DataFrame(rows);save(F,'B05_pair_wave');S=[]
for (axis,band,w),t in F.groupby(['axis','target','wave']):
 m=t.dropna(subset=['shock_gap','repair_gap']);q=dict(axis=axis,target=band,wave=w,pool=len(t),shock_both=t.shock_gap.count(),repair_both=t.repair_gap.count(),both_stages=len(m),unknown=len(t)-len(m),same_day_both=((t.shock_common_days>0)&(t.repair_common_days>0)).sum())
 for c in ['pre_gap','shock_gap','repair_gap','shock_extra_loss','repair_extra_loss']:q[c+'_median']=m[c].median()
 S.append(q)
S=pd.DataFrame(S);save(S,'B05_summary');print('WAVE',S.to_string(index=False),flush=True)
# Liquidity comparison includes zero/negative premium. Same observed covariates, not necessarily same true credit quality.
L=P[P.axis.eq('liquidity')].assign(abs_gap=lambda x:x.pre_gap.abs()).sort_values(['same_stem','duration_diff','abs_gap','pair_id'],ascending=[False,True,True,True]);L=L.loc[disjoint(L)];save(L,'B06_liquidity_pair_pool');g=v[v.side.eq('GVN')&v.v.notna()&((v.y-v.v)*100-v.bp).abs().le(.011)].groupby(['code','date']).agg(y=('y','median'),val=('v','median')).reset_index();gby={k:t.set_index('date').sort_index() for k,t in g.groupby('code')};ref=v[v.v.notna()&((v.y-v.v)*100-v.bp).abs().le(.011)].groupby(['code','date']).agg(val=('v','median'),d=('d','median')).reset_index();refby={k:t.set_index('date').sort_index() for k,t in ref.groupby('code')};E=[];dates=list(pd.to_datetime(sorted(a.loc[a.date.dt.dayofweek.lt(5),'date'].unique())))
for w,start in [('W1','2026-10-30'),('W2','2026-11-12'),('W3','2026-11-25')]:
 start=pd.Timestamp(start);past=[d for d in dates if d<start];ds=[d for d in dates if d>=start][:5];assert len(ds)==5
 for r in L.itertuples():
  for leg,code in [('active',r.low),('inactive',r.high)]:
   t=refby.get(code,pd.DataFrame());t=t.loc[:past[-1]] if len(t) else t;known=len(t)>0 and t.index[-1] in past[-5:];u=gby.get(code,pd.DataFrame());u=u.loc[ds[0]:ds[-1]] if len(u) else u;row=dict(wave=w,pair_id=r.pair_id,leg=leg,code=code,pre_gap=r.pre_gap,ref_fresh=known,ref_date=t.index[-1] if len(t) else pd.NaT,gvn_any=len(u)>0,first_loss=np.nan,first_day=np.nan,first2=False,wait5=False,qualifying_day=np.nan)
   if known and len(u):
    d0=t.d.iloc[-1];loss=np.maximum(d0*(u.y-t.val.iloc[-1])*100,d0*(u.y-u.val)*100);di=np.array([ds.index(x)+1 for x in u.index]);row.update(first_day=di[0],first_loss=loss.iloc[0],first2=bool(di[0]<=2 and loss.iloc[0]<=20+1e-8),wait5=bool((loss<=20+1e-8).any()),qualifying_day=int(di[np.flatnonzero(loss<=20+1e-8)[0]]) if (loss<=20+1e-8).any() else np.nan)
   E.append(row)
E=pd.DataFrame(E);save(E,'B06_liquidity_evidence');T=[]
for w,t in E.groupby('wave'):
 fresh=t.groupby('pair_id').ref_fresh.all();u=t[t.pair_id.isin(fresh[fresh].index)]
 for leg,q in t.groupby('leg'):
  z=u[u.leg.eq(leg)];T.append(dict(wave=w,leg=leg,pool=len(q),fresh=q.ref_fresh.sum(),any_gvn=q.gvn_any.sum(),both_fresh_pool=len(z),both_fresh_gvn=z.gvn_any.sum(),first2=z.first2.sum(),wait5=z.wait5.sum(),unknown_no_gvn=(~z.gvn_any).sum(),observed_first_loss_median=z.first_loss.median()))
T=pd.DataFrame(T);save(T,'B06_liquidity_summary');print('LIQ',len(L),'premium positive',L.pre_gap.gt(1e-8).sum(),'median',L.pre_gap.median());print(T.to_string(index=False));save([dict(annual_extra_net_carry_bp=b,months=m,increment_bp=b*m/12) for b in [5,10,20,25] for m in [1,3,6,12]],'B07_carry_scenarios');assert (S.pool==S.both_stages+S.unknown).all();assert (T.wait5>=T.first2).all();print('VALIDATION PASS')
# Sensitivity: enumerate all previously eligible pairs without greedy selection, retaining shared-leg dependence. No matching rule relaxed.
A=[];C=[];Q=P[P.target.isin(['5-15','15-25'])];st_dates={w:(s0,s1,r0,r1) for w,_,_,s0,s1,r0,r1 in W}
for w,(s0,s1,r0,r1) in st_dates.items():
 sy=D[D.date.between(s0,s1)].groupby('code').y.median();ry=D[D.date.between(r0,r1)].groupby('code').y.median();t=Q.copy();t['s_l']=t.low.map(sy);t['s_h']=t.high.map(sy);t['r_l']=t.low.map(ry);t['r_h']=t.high.map(ry);t['shock_both']=t[['s_l','s_h']].notna().all(axis=1);t['repair_both']=t[['r_l','r_h']].notna().all(axis=1);t['both']=t.shock_both&t.repair_both;t['same_day_all']=False
 for k,r in t[t.both].iterrows():
  j=by[r.low].join(by[r.high],lsuffix='_l',rsuffix='_h',how='inner');parts=[j.loc[b0:b1],j.loc[s0:s1],j.loc[r0:r1]];t.loc[k,'same_day_all']=all(len(x)>0 for x in parts)
  for ph,z in zip(['pre','shock','repair'],parts):
   for dt,u in z.iterrows():C.append(dict(wave=w,pair_id=r.pair_id,axis=r.axis,target=r.target,selected=r.selected,phase=ph,date=dt,low_y=u.y_l,high_y=u.y_h,low_val=u.v_l,high_val=u.v_h,low_tkn=u.TKN_l,high_tkn=u.TKN_h,low_gvn=u.GVN_l,high_gvn=u.GVN_h))
 for (ax,band),z in t.groupby(['axis','target']):A.append(dict(wave=w,axis=ax,target=band,all_pairs=len(z),shock_both=z.shock_both.sum(),repair_both=z.repair_both.sum(),both_stages=z.both.sum(),same_day_all=z.same_day_all.sum()))
save(A,'B05_all_pair_sensitivity');save(C,'AC01_common_day_case_evidence');print('ALL PAIR SENSITIVITY',pd.DataFrame(A).to_string(index=False))
# Same-date baseline for liquidity matched pairs, independent of later presence. Positive, zero and negative all retained.
K=[]
for r in L.itertuples():
 j=by[r.low].join(by[r.high],lsuffix='_l',rsuffix='_h',how='inner').loc[b0:b1];K.append(dict(pair_id=r.pair_id,common_days=len(j),pre_gap=r.pre_gap,same_day_gap=((j.y_h-j.y_l)*100).median() if len(j) else np.nan,same_day_val_gap=((j.v_h-j.v_l)*100).median() if len(j) else np.nan,same_day_tkn_gap=((j.TKN_h-j.TKN_l)*100).median() if len(j) else np.nan,same_day_gvn_gap=((j.GVN_h-j.GVN_l)*100).median() if len(j) else np.nan))
save(K,'B06_liquidity_same_day');print('LIQ common day',pd.DataFrame(K).same_day_gap.describe().to_string())
# Correct first-day definition sensitivity: first raw GVN day, which may have invalid prices. No later day substituted as first.
raw_g=a[a.side.eq('GVN')].groupby('code').date.apply(lambda x: sorted(set(x))).to_dict();E['raw_first_day']=np.nan;E['raw_first_valid']=False;E['first2_strict_raw']=False
for k,r in E.iterrows():
 start=pd.Timestamp({'W1':'2026-10-30','W2':'2026-11-12','W3':'2026-11-25'}[r.wave]);ds=[d for d in dates if d>=start][:5];raw=[x for x in raw_g.get(r.code,[]) if x in ds];rawday=ds.index(raw[0])+1 if raw else np.nan;E.loc[k,'raw_first_day']=rawday;E.loc[k,'raw_first_valid']=bool(pd.notna(rawday) and rawday==r.first_day);E.loc[k,'first2_strict_raw']=bool(r.first2 and pd.notna(rawday) and rawday==r.first_day)
save(E,'B06_liquidity_evidence');print('first raw differences',int((E.first2!=E.first2_strict_raw).sum()))
# Case paths for the three fully observed phase pairs and the liquidity counterexample. All daily observed values retained, no interpolation.
codes=set(F.dropna(subset=['shock_gap','repair_gap']).low)|set(F.dropna(subset=['shock_gap','repair_gap']).high)|set(case_config['extra_case_codes'])
case=D[D.code.isin(codes)&D.date.between(b0,W[-1][-1])].merge(base[['name','rating','province','d0','y0','activity']],left_on='code',right_index=True,how='left');save(case,'AC02_case_daily_paths')
# Verify non-overlap within each frozen comparison and full denominators.
for _,t in P[P.selected].groupby(['axis','target']):assert len(set(t.low)|set(t.high))==2*len(t)
assert len(set(L.low)|set(L.high))==2*len(L);assert len(E)==len(L)*6;assert not E.duplicated(['pair_id','leg','wave']).any();assert (E.first2_strict_raw<=E.first2).all()
print('FINAL VALIDATION PASS')
