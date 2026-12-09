"""V0.4 descriptive follow-up, no forecasts. Run against V0.2/V0.3 frozen outputs."""
import argparse,hashlib,re,itertools
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--v02',type=Path,required=True);p.add_argument('--v03',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);args=p.parse_args();o=args.out_dir;o.mkdir(parents=True,exist_ok=True)
def save(x,n):pd.DataFrame(x).to_csv(o/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
manifest=pd.read_csv(args.v02/'input_manifest.csv');rows=[]
for r in manifest.itertuples():
 f=list(args.data_dir.glob('*'+r.date+'.csv'));assert len(f)==1 and hashlib.sha256(f[0].read_bytes()).hexdigest()==r.sha256;z=pd.read_csv(f[0],dtype=str).iloc[:,:22];assert len(z)==r.rows;rows.append(z.assign(date=pd.Timestamp(r.date)))
a=pd.concat(rows,ignore_index=True).rename(columns={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','省份':'province','地市':'city','区县':'district','所属交易市场':'market','债券类型':'type','是否城投':'lg','更新时间':'time','到期日':'maturity','票面利率(%)':'coupon','债项评级':'bond_rating','经纪商':'broker'})
a.maturity=pd.to_datetime(a.maturity,errors='coerce')
for c in ['y','v','d','coupon']:a[c]=pd.to_numeric(a[c],errors='coerce')
v=a[a.date.dt.dayofweek.lt(5)&a.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&a.y.gt(0)&a.d.gt(0)&(a.maturity.isna()|a.maturity.gt(a.date))].copy();v.loc[v.v.le(0),'v']=np.nan
D=v.groupby(['code','date']).agg(y=('y','median'),d=('d','median'),v=('v','median'),n=('y','size')).reset_index();D=D.merge(v[v.side.isin(['GVN','TKN'])].groupby(['code','date','side']).y.median().unstack().reset_index(),on=['code','date'],how='left');by={k:t.set_index('date').sort_index() for k,t in D.groupby('code')};W=[('W1','10-20','10-27','10-30','11-02','11-03','11-06'),('W2','11-03','11-06','11-16','11-16','11-17','11-20'),('W3','11-17','11-20','11-26','11-27','11-30','12-04')];W=[(w,*[pd.Timestamp('2026-'+x) for x in ts]) for w,*ts in W];b0,b1=W[0][1:3];stages=[('pre',b0,b1)]+[(w+'_'+ph,l,r) for w,_,_,s0,s1,r0,r1 in W for ph,l,r in [('shock',s0,s1),('repair',r0,r1)]]
base=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'));last=v[v.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');base=base.join(last[['name','rating','province','city','district','market','type','lg','maturity','coupon','bond_rating']]);base=base[base.maturity.gt(W[-1][-1])&base.rating.isin(['AAA','AA+','AA'])];hist=sorted(a.loc[(a.date<=b1)&a.date.dt.dayofweek.lt(5),'date'].unique())[-20:];base['activity']=a[a.date.isin(hist)].groupby('code').date.nunique().reindex(base.index).fillna(0);base['ab']=pd.cut(base.activity,[-1,1,3,np.inf],labels=['0-1','2-3','4+']).astype(str)
def stem(s):
 s=re.sub(r'[（(][^）)]*[）)]$','',str(s));s=re.sub(r'^\d{2,4}','',s);s=re.sub(r'(?:MTN|SCP|CP|PPN|GN|ABN)?\d{1,3}[A-Z]?$','',s,flags=re.I);return s if len(s)>=2 and not s.isascii() else ''
base['stem']=base.name.map(stem);base[['bond_rating','city','district']]=base[['bond_rating','city','district']].fillna('unknown')
old=pd.read_csv(args.v03/'J01_pair_base.csv');old['normalized_low']=old.low.map(base.stem);old['normalized_high']=old.high.map(base.stem);old['same_normalized']=old.normalized_low.eq(old.normalized_high)&old.normalized_low.ne('');save(old[old.tier.eq('peer')&old.same_normalized],'J05_peer_label_corrections')
# All eligible pairs rather than greedy disjoint pairs, to check lost evidence. Pairs are dependent and not a count of independent experiments.
P=[];Q=[]
for tier,ctrl in [('name_clue',['stem','rating','province','city','district','market','type','lg','bond_rating']),('peer',['rating','province','city','market','type','lg','bond_rating','ab'])]:
 for key,t in base.groupby(ctrl,dropna=True,observed=True):
  if tier=='name_clue' and not key[0]:continue
  for x,y in itertools.combinations(t.index,2):
   l,h=base.loc[x],base.loc[y];dd=abs(h.d0-l.d0)
   if dd>(1 if tier=='name_clue' else .35)+1e-10 or (tier=='peer' and l.stem and l.stem==h.stem):continue
   if abs((h.maturity-l.maturity).days)>(370 if tier=='name_clue' else 180):continue
   if pd.isna(l.coupon) or pd.isna(h.coupon) or abs(l.coupon-h.coupon)>1:continue
   j=by[x].join(by[y],lsuffix='_l',rsuffix='_h',how='inner');pre=j.loc[b0:b1]
   if pre.empty:continue
   if (pre.y_h-pre.y_l).median() < 0:x,y=y,x;l,h=h,l;j=by[x].join(by[y],lsuffix='_l',rsuffix='_h',how='inner');pre=j.loc[b0:b1]
   g0=((pre.y_h-pre.y_l)*100).median();pid=f'{tier}:{x}:{y}';P.append(dict(pair=pid,tier=tier,low=x,high=y,low_name=l['name'],high_name=h['name'],low_d=l.d0,high_d=h.d0,low_activity=l.activity,high_activity=h.activity,pre_n=len(pre),pre_gap=g0,pre_gvn_gap=((pre.GVN_h-pre.GVN_l)*100).median(),pre_tkn_gap=((pre.TKN_h-pre.TKN_l)*100).median(),pre_val_gap=((pre.v_h-pre.v_l)*100).median(),pre_low_y=pre.y_l.median(),pre_high_y=pre.y_h.median()))
   for stage,sl,sr in stages:
    for dt,r in j.loc[sl:sr].iterrows():
     gap=(r.y_h-r.y_l)*100;Q.append(dict(pair=pid,tier=tier,stage=stage,date=dt,gap=gap,delta=gap-g0,val_gap=(r.v_h-r.v_l)*100,gvn_gap=(r.GVN_h-r.GVN_l)*100,tkn_gap=(r.TKN_h-r.TKN_l)*100,low_y=r.y_l,high_y=r.y_h,low_gvn=r.GVN_l,high_gvn=r.GVN_h,low_tkn=r.TKN_l,high_tkn=r.TKN_h))
P=pd.DataFrame(P);Q=pd.DataFrame(Q);save(P,'J05_all_pairs');save(Q,'J05_same_day_direction');S=[];F=[]
for tier,b in P.groupby('tier'):
 for w,_,_,s0,s1,r0,r1 in W:
  s=Q[(Q.tier.eq(tier))&Q.stage.eq(w+'_shock')].sort_values('date').drop_duplicates('pair',keep='last').set_index('pair');r=Q[(Q.tier.eq(tier))&Q.stage.eq(w+'_repair')].sort_values('date').drop_duplicates('pair',keep='last').set_index('pair');c=b.set_index('pair').join(s[['date','gap','delta','val_gap','gvn_gap','tkn_gap','low_y','high_y','low_gvn','high_gvn','low_tkn','high_tkn']].add_suffix('_s')).join(r[['date','gap','delta','val_gap','gvn_gap','tkn_gap','low_y','high_y','low_gvn','high_gvn']].add_suffix('_r'));c['wide']=c.delta_s.abs().ge(5-1e-8);c['side_support_s']=c.gvn_gap_s.notna()|c.tkn_gap_s.notna();c['side_support_r']=c.gvn_gap_r.notna()|c.tkn_gap_r.notna();c['anchor_excess_s']=c.gap_s-c.val_gap_s;c['direction']=np.sign(c.delta_s);c['gap_reversal']=c.direction*(c.gap_s-c.gap_r);c['cheap_s']=np.where(c.direction>0,c.high_y_s,c.low_y_s);c['cheap_r']=np.where(c.direction>0,c.high_y_r,c.low_y_r);c['cheap_gain_bp']=(c.cheap_s-c.cheap_r)*100*np.where(c.direction>0,c.high_d,c.low_d);c['other_y_change_bp']=np.where(c.direction>0,c.low_y_r-c.low_y_s,c.high_y_r-c.high_y_s)*100;c['cheap_gvn_r']=np.where(c.direction>0,c.high_gvn_r,c.low_gvn_r);c['cheap_exit_gain_bp']=(c.cheap_s-c.cheap_gvn_r)*100*np.where(c.direction>0,c.high_d,c.low_d);c['wave']=w;F.append(c.reset_index());h=c[c.wide];S.append(dict(tier=tier,wave=w,pool=len(c),unique_bonds=len(set(b.low)|set(b.high)),shock_seen=c.gap_s.count(),repair_seen=c.gap_r.count(),both=(c.gap_s.notna()&c.gap_r.notna()).sum(),wide=len(h),wide_side_support=h.side_support_s.sum(),wide_repair_seen=h.gap_r.count(),wide_repair_unknown=h.gap_r.isna().sum(),reversal5=h.gap_reversal.ge(5-1e-8).sum(),reversal5_cheap_gain=((h.gap_reversal.ge(5-1e-8))&(h.cheap_gain_bp.gt(1e-8))).sum(),reversal5_cheap_no_gain=((h.gap_reversal.ge(5-1e-8))&(h.cheap_gain_bp.le(1e-8))).sum(),wide_exit_gvn=h.cheap_gvn_r.notna().sum()))
F=pd.concat(F,ignore_index=True);save(F,'J05_pair_wave_paths');save(S,'J05_coverage')
# Fixed first-day lagging cohort: actual TKN entry / later GVN evidence with full denominator, no choosing ex-post best exit price as realized.
C=pd.read_csv(args.v03/'J00_C03_details.csv');C=C[C.group.eq('lagging')];X=[]
for r in C.itertuples():
 w,b0,b1,s0,s1,r0,r1=next(z for z in W if z[0]==r.wave);z=by[r.code].loc[r0:r1];entry=z.loc[r0];future=z.loc[z.index>r0];g=future[future.GVN.notna()];entry_y=entry.TKN;valid_entry=pd.notna(entry_y);row=dict(wave=r.wave,code=r.code,first_date=r0,first_y=entry.y,first_tkn_y=entry_y,entry_tkn_seen=valid_entry,later_any=len(future)>0,later_gvn=len(g)>0,first_gvn_date=g.index[0] if len(g) else pd.NaT,first_gvn_y=g.GVN.iloc[0] if len(g) else np.nan,first_exit_gain=r.d0*(entry_y-g.GVN.iloc[0])*100 if len(g) and valid_entry else np.nan,any_positive_gvn=bool((r.d0*(entry_y-g.GVN)*100>1e-8).any()) if valid_entry else False,any_ge10=bool((r.d0*(entry_y-g.GVN)*100>=10-1e-8).any()) if valid_entry else False);X.append(row)
X=pd.DataFrame(X);save(X,'J06_lagging_directional_evidence');s=X.groupby('wave').agg(pool=('code','size'),tkn_entry=('entry_tkn_seen','sum'),later_any=('later_any','sum'),later_gvn=('later_gvn','sum'),paired_tkn_gvn=('first_exit_gain','count'),first_positive=('first_exit_gain',lambda x:x.gt(1e-8).sum()),first_nonpositive=('first_exit_gain',lambda x:x.le(1e-8).sum()),any_positive=('any_positive_gvn','sum'),any_ge10=('any_ge10','sum')).reset_index();save(s,'J06_lagging_summary')
# Compare within same frozen B cell across shock and repair; same eligible group, but visible member composition can differ. No implied paired bond path.
B=pd.read_csv(args.v02/'B01_matched_cells.csv');B['gap_change']=B.observed_stage_yield_gap_bp-B.paired_baseline_yield_gap_bp;keys=['scenario','axis','wave','cell','low','high'];L=B[B.phase.eq('shock')].merge(B[B.phase.eq('repair')],on=keys,suffixes=('_s','_r'));L['gap_change_difference']=L.gap_change_r-L.gap_change_s;L['loss_difference']=L.extra_price_loss_bp_r-L.extra_price_loss_bp_s;save(L,'J07_same_cell_shock_repair');Z=L.groupby(['scenario','axis']).agg(cell_wave_n=('cell','size'),shock_gap_wider=('gap_change_s',lambda x:x.gt(0).sum()),repair_gap_wider=('gap_change_r',lambda x:x.gt(0).sum()),gap_change_diminishes=('gap_change_difference',lambda x:x.lt(0).sum()),extra_loss_diminishes=('loss_difference',lambda x:x.lt(0).sum())).reset_index();save(Z,'J07_same_cell_summary')
print('input',len(manifest),len(a),len(v),len(base));print('corrections',old[old.tier.eq('peer')&old.same_normalized][['low_name','high_name']].to_string(index=False));print(pd.DataFrame(S).to_string(index=False));print('WIDE BOTH',F[F.wide&F.gap_r.notna()][['wave','tier','low_name','high_name','pre_gap','gap_s','gap_r','gvn_gap_s','tkn_gap_s','gap_reversal','cheap_gain_bp','other_y_change_bp','cheap_exit_gain_bp']].to_string(index=False));print('EXIT',s.to_string(index=False));print('B',Z.to_string(index=False));print('B example',L[['scenario','axis','wave','cell','low','high','gap_change_s','gap_change_r','extra_price_loss_bp_s','extra_price_loss_bp_r']].to_string(index=False))
# Stronger B robustness: require identical bond members at pre/shock/repair within each wave; region fixed by pre yields.
base['db']=pd.cut(base.d0,[0,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']);base['activity_bin']=pd.cut(base.activity,[-1,1,3,np.inf],labels=['0-1','2-3','4+']);configs=[('duration',['rating','province','market','lg','type','activity_bin'],'db','<=1','1-3'),('rating_proxy',['db','province','market','lg','type','activity_bin'],'rating','AAA','AA+'),('liquidity_proxy',['rating','db','province','market','lg','type'],'activity_bin','4+','0-1'),('regional_yield_proxy',['rating','db','market','lg','type','activity_bin'],'province',None,None)];BR=[];BS=[]
for sc in ['strict','relaxed']:
 for axis,ctrl,group,lo,hi in configs:
  if sc=='relaxed':ctrl=[c for c in ctrl if c not in ['type','activity_bin'] and not (c=='province' and axis!='regional_yield_proxy')]
  cells=[]
  for key,t in base.groupby(ctrl,observed=True,dropna=True):
   if axis=='regional_yield_proxy':
    counts=t.groupby(group).y0.agg(['size','median']);counts=counts[counts['size'].ge(5)].sort_values('median');
    if len(counts)<2:continue
    low,high=counts.index[0],counts.index[-1]
   else:low,high=lo,hi
   l=t[t[group].eq(low)];h=t[t[group].eq(high)]
   if min(len(l),len(h))>=5:cells.append((key,low,high,l,h))
  for w,_,_,s0,s1,r0,r1 in W:
   sy=D[D.date.between(s0,s1)].groupby('code').y.median();ry=D[D.date.between(r0,r1)].groupby('code').y.median();Z=[]
   for key,low,high,l,h in cells:
    l=l.assign(ys=sy.reindex(l.index),yr=ry.reindex(l.index)).dropna(subset=['ys','yr']);h=h.assign(ys=sy.reindex(h.index),yr=ry.reindex(h.index)).dropna(subset=['ys','yr']);n=min(len(l),len(h));
    if n<1:continue
    q=dict(scenario=sc,axis=axis,wave=w,cell='|'.join(map(str,key)),low=str(low),high=str(high),n_low=len(l),n_high=len(h),weight=n,pre_gap=(h.y0.median()-l.y0.median())*100)
    for ph,col in [('shock','ys'),('repair','yr')]:q[ph+'_gap']=(h[col].median()-l[col].median())*100;q[ph+'_extra_loss']=(h.d0*(h[col]-h.y0)*100).median()-(l.d0*(l[col]-l.y0)*100).median()
    Z.append(q);BR.append(q)
   for min_n in [1,3]:
    u=pd.DataFrame([q for q in Z if q['weight']>=min_n]);r=dict(scenario=sc,axis=axis,wave=w,min_each=min_n,eligible_cells=len(cells),supported_cells=len(u));
    if len(u):
     r['weight']=u.weight.sum();r['n_low']=u.n_low.sum();r['n_high']=u.n_high.sum();
     for k in ['pre_gap','shock_gap','repair_gap','shock_extra_loss','repair_extra_loss']:r[k]=np.average(u[k],weights=u.weight)
    BS.append(r)
save(BR,'J08_fixed_member_cells');save(BS,'J08_fixed_member_summary');print('FIXED MEMBER',pd.DataFrame(BS).query("scenario=='relaxed' and min_each==3").to_string(index=False));print('REGION',pd.DataFrame(BS).query("axis=='regional_yield_proxy'").to_string(index=False))
