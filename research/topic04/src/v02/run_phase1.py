"""Topic04 V0.2 phase 1 descriptive research, no prediction. Input frozen CSVs."""
import argparse, re, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True,type=Path);p.add_argument('--out-dir',required=True,type=Path);args=p.parse_args();o=args.out_dir;o.mkdir(parents=True,exist_ok=True)
files=sorted(args.data_dir.glob('*.csv')); items=[]; manifest=[]; seen={}
for f in files:
    m=re.search(r'2026-\d\d-\d\d',f.name)
    if not m:continue
    date=m[0];sha=hashlib.sha256(f.read_bytes()).hexdigest()
    if date in seen:
        if sha!=seen[date]:raise ValueError('Conflicting date '+date)
        continue
    seen[date]=sha
    a=pd.read_csv(f,dtype=str);manifest.append(dict(date=date,rows=len(a),sha256=sha));items.append(a.iloc[:,:22].assign(date=pd.Timestamp(date)))
a=pd.concat(items,ignore_index=True);a=a.rename(columns={'债券代码':'code','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','省份':'province','所属交易市场':'market','债券类型':'type','是否城投':'lg','更新时间':'time','到期日':'maturity'});a['maturity']=pd.to_datetime(a.maturity,errors='coerce')
for col in ['y','v','d']:a[col]=pd.to_numeric(a[col],errors='coerce')
raw_n=len(a);valid=a[a.date.dt.dayofweek.lt(5)&a.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&a.y.gt(0)&a.d.gt(0)].copy(); valid=valid[valid.maturity.isna()|valid.maturity.gt(valid.date)]
# daily medians, paired valuation and trade from same eligible observations
D=valid.groupby(['code','date']).agg(y=('y','median'),d=('d','median')).reset_index();V=valid[valid.v.gt(0)].groupby(['code','date']).agg(y=('y','median'),v=('v','median')).reset_index();V['gap']=(V.y-V.v)*100
W=[('W1','10-20','10-27','10-30','11-02','11-03','11-06'),('W2','11-03','11-06','11-16','11-16','11-17','11-20'),('W3','11-17','11-20','11-26','11-27','11-30','12-04')]
W=[(w,*[pd.Timestamp('2026-'+x) for x in dates]) for w,*dates in W]
def save(x,name):pd.DataFrame(x).to_csv(o/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
save(manifest,'input_manifest');save([dict(files=len(manifest),raw=raw_n,valid=len(valid),valid_with_valuation=int(valid.v.gt(0).sum()),unique_codes=a.code.nunique())],'data_quality')
# A: from last shock day to first repair day, freeze positive gap subsets, paired change identity.
A=[];AA=[]
for w,b0,b1,s0,s1,r0,r1 in W:
    x=V[V.date.eq(s1)].set_index('code');z=V[V.date.eq(r0)].set_index('code');u=x.join(z,lsuffix='_s',rsuffix='_r',how='inner');u['trade_contrib']=(u.y_s-u.y_r)*100;u['valuation_contrib']=(u.v_r-u.v_s)*100;u['closure']=u.gap_s-u.gap_r;assert np.allclose(u.closure,u.trade_contrib+u.valuation_contrib)
    for threshold in [0,5,10]:
        elig=x[x.gap.gt(threshold)];t=u[u.gap_s.gt(threshold)];closing=t[t.closure.gt(0)];n=len(closing)
        A.append(dict(wave=w,gap_threshold_bp=threshold,shock_pool=len(elig),matched=len(t),closing=n,closing_trade_only=int(((closing.trade_contrib>0)&(closing.valuation_contrib<=0)).sum()),closing_valuation_only=int(((closing.trade_contrib<=0)&(closing.valuation_contrib>0)).sum()),closing_both=int(((closing.trade_contrib>0)&(closing.valuation_contrib>0)).sum()),closing_valuation_dominates=int((closing.valuation_contrib>closing.trade_contrib).sum()),mean_trade_bp=closing.trade_contrib.mean(),mean_valuation_bp=closing.valuation_contrib.mean(),mean_closure_bp=closing.closure.mean(),mean_matched_initial_gap=t.gap_s.mean()))
    # same bond same dates: reference errors on next observed trade, not fair value
    for name,threshold in [('all',None),('positive_gap_gt5',5)]:
        t=u if threshold is None else u[u.gap_s.gt(threshold)]
        e1=(t.y_r-t.y_s).abs()*100;e2=(t.y_r-t.v_s).abs()*100
        AA.append(dict(wave=w,subset=name,n=len(t),prior_trade_abs_error_median=e1.median(),prior_valuation_abs_error_median=e2.median(),trade_closer=int((e1<e2-1e-8).sum()),valuation_closer=int((e2<e1-1e-8).sum()),tie=int((abs(e1-e2)<=1e-8).sum())))
save(A,'A01_gap_closure');save(AA,'A02_next_trade_reference')
# C: fixed damaged cohort with valid baseline and shock, no post-selection on repair availability.
C=[];CS=[];CD=[]
for w,b0,b1,s0,s1,r0,r1 in W:
    b=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'))
    s=D[D.date.between(s0,s1)].groupby('code').agg(ys=('y','max'));q=b.join(s,how='inner');q['loss']=q.d0*(q.ys-q.y0)*100
    q=q[q.loss.ge(10)]; last=valid[valid.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');q=q.join(last[['rating','province','lg','market']]);q['dur']=pd.cut(q.d0,[0,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']);histdates=sorted(a.loc[(a.date<=b1)&a.date.dt.dayofweek.lt(5),'date'].unique())[-20:];act=a[a.date.isin(histdates)].groupby('code').date.nunique();q['activity']=pd.cut(act.reindex(q.index).fillna(0),[-1,1,3,np.inf],labels=['0-1','2-3','4+'])
    # exclude known matured by end of repair to separate disappearance and maturity; report counts
    mature=last.maturity.reindex(q.index).le(r1);n_mature=int(mature.sum());q=q[~mature]
    z=D[D.date.between(r0,r1)].merge(q[['y0','d0','ys','loss']],left_on='code',right_index=True);z['gain']=z.d0*(z.ys-z.y)*100;z['ratio']=z.gain/z.loss;z['resid']=z.d0*(z.y-z.y0)*100
    for day in sorted(D.loc[D.date.between(r0,r1),'date'].unique()):
        t=z[z.date.eq(day)];h=z[z.date.le(day)];CD.append(dict(wave=w,date=str(pd.Timestamp(day).date()),pool=len(q),seen=len(t),positive=int(t.gain.gt(0).sum()),half=int(t.ratio.ge(.5).sum()),full=int(t.ratio.ge(1).sum()),ever_seen=h.code.nunique(),ever_half=h[h.ratio.ge(.5)].code.nunique(),ever_full=h[h.ratio.ge(1)].code.nunique(),median_gain=t.gain.median(),median_remaining=t.resid.median()))
    # last observed repair date vs peak evidence; no last observation carried into a time-series index
    end=z.sort_values('date').drop_duplicates('code',keep='last').set_index('code');g=q.join(end[['gain','ratio','resid']]);ever=z.groupby('code').ratio.max();g['ever_ratio']=ever
    for dim in ['all','rating','dur','activity']:
        groups=[('all',g)] if dim=='all' else g.groupby(dim,observed=True,dropna=False)
        for key,t in groups:
            m=t[t.ratio.notna()];C.append(dict(wave=w,dimension=dim,group=key,pool=len(t),seen=len(m),unknown=len(t)-len(m),median_initial_loss=t.loss.median(),median_last_observed_gain=m.gain.median(),median_remaining_loss=m.resid.median(),last_half=int(m.ratio.ge(.5).sum()),last_full=int(m.ratio.ge(1).sum()),ever_half=int(t.ever_ratio.ge(.5).sum()),ever_full=int(t.ever_ratio.ge(1).sum()),no_positive_last=int(m.gain.le(0).sum()),new_low_last=int(m.gain.lt(0).sum()),ever_half_lost=int((t.ever_ratio.ge(.5)&t.ratio.lt(.5)).sum()),mature_excluded=n_mature if dim=='all' else np.nan))
    # fixed same-date, same cohort last day vs earlier day for lagging repair. only observed both days.
    for start,enddate in [(r0,r1)]:
        u=z[z.date.eq(start)].set_index('code');v=z[z.date.eq(enddate)].set_index('code');both=u.join(v,lsuffix='_1',rsuffix='_2',how='inner');
        for label,t in [('lagging',both[both.ratio_1.lt(.5)]),('early_half',both[both.ratio_1.ge(.5)])]:
            CS.append(dict(wave=w,first=str(start.date()),last=str(enddate.date()),group=label,matched=len(t),later_gain_median=(t.gain_2-t.gain_1).median(),later_positive=int((t.gain_2>t.gain_1).sum()),last_half=int(t.ratio_2.ge(.5).sum()),last_full=int(t.ratio_2.ge(1).sum())))
save(C,'C01_repair_cohorts');save(CD,'C02_daily_repair');save(CS,'C03_lagging_repair_pairs')
# B: static yields and price risk across pre-defined baseline groups. Not causal or exact carry.
b0,b1=W[0][1:3];base=D[D.date.between(b0,b1)].groupby('code').agg(y0=('y','median'),d0=('d','median'));last=valid[valid.date.between(b0,b1)].sort_values(['date','time']).drop_duplicates('code',keep='last').set_index('code');base=base.join(last[['rating','province','market','type','lg','maturity']]);base=base[~base.maturity.le(W[-1][-1])];base=base[base.rating.isin(['AAA','AA+','AA'])];base['db']=pd.cut(base.d0,[0,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']);histdates=sorted(a.loc[(a.date<=b1)&a.date.dt.dayofweek.lt(5),'date'].unique())[-20:];act=a[a.date.isin(histdates)].groupby('code').date.nunique();base['activity']=pd.cut(act.reindex(base.index).fillna(0),[-1,1,3,np.inf],labels=['0-1','2-3','4+'])
# region comparison uses pre-period province relative yield in each matched cell, not 'credit quality' classification.
B=[];BS=[]
configs=[('duration',['rating','province','market','lg','type','activity'],'db','<=1','1-3'),('rating_proxy',['db','province','market','lg','type','activity'],'rating','AAA','AA+'),('liquidity_proxy',['rating','db','province','market','lg','type'],'activity','4+','0-1'),('regional_yield_proxy',['rating','db','market','lg','type','activity'],'province',None,None)]
for scenario in ['strict','relaxed']:
 for axis,ctrl,group,lo,hi in configs:
    if scenario=='relaxed':
        ctrl=[c for c in ctrl if c not in ['type','activity']]
        if axis in ['duration','rating_proxy','liquidity_proxy']:
            ctrl=[c for c in ctrl if c!='province']
    cells=[]
    for key,t in base.groupby(ctrl,observed=True,dropna=True):
        if axis=='regional_yield_proxy':
            counts=t.groupby(group).y0.agg(['size','median']);counts=counts[counts['size'].ge(5)].sort_values('median');
            if len(counts)<2:continue
            low,high=counts.index[0],counts.index[-1]
        else:low,high=lo,hi
        l=t[t[group].eq(low)];h=t[t[group].eq(high)]
        if min(len(l),len(h))<5:continue
        cells.append((key,low,high,l,h))
    for w,_,_,s0,s1,r0,r1 in W:
        for phase,l0,r1x in [('shock',s0,s1),('repair',r0,r1)]:
            cur=D[D.date.between(l0,r1x)].groupby('code').y.median();rows=[]
            for key,low,high,l,h in cells:
                l=l.assign(yt=cur.reindex(l.index));h=h.assign(yt=cur.reindex(h.index));lm=l[l.yt.notna()];hm=h[h.yt.notna()];
                if min(len(lm),len(hm))<3:continue
                lx=(lm.d0*(lm.yt-lm.y0)*100).median();hx=(hm.d0*(hm.yt-hm.y0)*100).median();extra=(h.y0.median()-l.y0.median())*100;weight=min(len(lm),len(hm));row=dict(scenario=scenario,axis=axis,wave=w,phase=phase,cell='|'.join(map(str,key)),low=str(low),high=str(high),n_low=len(l),n_high=len(h),observed_low=len(lm),observed_high=len(hm),weight=weight,extra_static_yield_bp=extra,extra_price_loss_bp=hx-lx,paired_baseline_yield_gap_bp=(hm.y0.median()-lm.y0.median())*100,observed_stage_yield_gap_bp=(hm.yt.median()-lm.yt.median())*100,low_loss_bp=lx,high_loss_bp=hx);rows.append(row);B.append(row)
            t=pd.DataFrame(rows)
            if len(t):BS.append(dict(scenario=scenario,axis=axis,wave=w,phase=phase,eligible_cells=len(cells),supported_cells=len(t),n_low=int(t.observed_low.sum()),n_high=int(t.observed_high.sum()),weight=int(t.weight.sum()),extra_static_yield_bp=np.average(t.extra_static_yield_bp,weights=t.weight),extra_price_loss_bp=np.average(t.extra_price_loss_bp,weights=t.weight),paired_baseline_yield_gap_bp=np.average(t.paired_baseline_yield_gap_bp,weights=t.weight),observed_stage_yield_gap_bp=np.average(t.observed_stage_yield_gap_bp,weights=t.weight),positive_extra_yield_cells=int(t.extra_static_yield_bp.gt(0).sum()),positive_extra_loss_cells=int(t.extra_price_loss_bp.gt(0).sum())))
            else:BS.append(dict(scenario=scenario,axis=axis,wave=w,phase=phase,eligible_cells=len(cells),supported_cells=0,n_low=0,n_high=0,weight=0))
save(B,'B01_matched_cells');save(BS,'B02_risk_compensation');print('DATA',len(manifest),raw_n,len(valid));print(pd.DataFrame(A).query('gap_threshold_bp==5').to_string(index=False));print(pd.DataFrame(AA).to_string(index=False));print(pd.DataFrame(C).query("dimension=='all'").to_string(index=False));print(pd.DataFrame(CS).to_string(index=False));print(pd.DataFrame(BS).to_string(index=False))
