"""Sequential EOD research replay, not a trading backtest. All per-bond outputs private."""
import argparse, numpy as np,pandas as pd
from pathlib import Path
from core import load,ref,write,ATTR
W=[('W1','2026-10-20','2026-10-27','2026-10-30','2026-11-02','2026-11-06'),('W2','2026-11-03','2026-11-06','2026-11-16','2026-11-16','2026-11-20'),('W3','2026-11-17','2026-11-20','2026-11-26','2026-11-27','2026-12-04')]
W=[(w,*map(pd.Timestamp,x)) for w,*x in W]

def run(data,out,manifest=None,asof=None,mode='replay',watch=None,prior_candidates=None,baseline_start=None,baseline_end=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    D,B,daily,ix,inputs,counts=load(data,manifest);days=sorted(ix);cut=pd.Timestamp(asof) if asof else days[-1];assert cut in ix
    # Cut all observations, including any manually supplied holdings; no future dates used.
    D=D[D.date.le(cut)].copy();days=[d for d in days if d<=cut];B={c:x[x.index<=cut] for c,x in B.items() if x.index.min()<=cut};daily={d:x for d,x in daily.items() if d<=cut}
    D=D.sort_values(['code','date']);g=D.groupby('code');D['prior_y']=g.y.shift();D['prior_d']=g.d.shift();D['prior_i']=g.i.shift();D['prior_date']=g.date.shift();D['age']=D.i-D.prior_i;D['recent_loss']=((D.y-D.prior_y)*D.prior_d*100).where(D.age.le(3));D['A']=D.gap.ge(5-1e-8);D['B']=D.recent_loss.ge(10-1e-8);D['N']=D.recent_loss.gt(1e-8)&D.gap.le(1e-8)
    D['earlier_loss']=(g.y.shift()-g.y.shift(2))*D.prior_d*100;D['earlier_age']=g.i.shift()-g.i.shift(2)
    for side in ['gvn','tkn']:
        prev=g[side].ffill().groupby(D.code).shift();pi=D.i.where(D[side].notna()).groupby(D.code).ffill().groupby(D.code).shift();D[side+'_age']=D.i-pi;D[side+'_loss']=(D[side]-prev)*D.prior_d*100;D[side+'_stable']=D[side].notna()&D[side+'_age'].le(3)&D[side+'_loss'].le(2+1e-8)
    D['prior_gap']=g.gap.shift();D['prior_paired_y']=g.paired_y.shift();D['valuation_trap']=D.gap.lt(D.prior_gap-1e-8)&D.paired_y.gt(D.prior_paired_y+1e-8)&D.age.le(3)
    # Price references from prior <=10 data days only; no peer substitution.
    pools={}
    for w,b0,b1,s,e,r in W:
        if b1>=cut:continue
        h=D[D.date.between(b0,b1)];p=h.groupby('code').agg(y0=('y','median'),d0=('d','median'));p=p.join(h.sort_values('date').drop_duplicates('code',keep='last').set_index('code').maturity.rename('base_maturity'));pools[w]=p[~p.base_maturity.le(s)]
    if baseline_start or baseline_end:
        assert mode=='daily' and baseline_start and baseline_end;bs,be=pd.Timestamp(baseline_start),pd.Timestamp(baseline_end);assert bs<=be<cut;h=D[D.date.between(bs,be)];assert not h.empty;fixed=h.groupby('code').agg(y0=('y','median'),d0=('d','median'));fixed=fixed.join(h.sort_values('date').drop_duplicates('code',keep='last').set_index('code').maturity.rename('base_maturity'));pools['daily']=fixed[~fixed.base_maturity.le(cut)]
    candidates=[];market=[];track=[];swaps=[];selected=[];active={};seen_cat=set();seen_codes=set();known=set()
    if prior_candidates:
        pc=pd.read_csv(prior_candidates,dtype={'code':str},parse_dates=['date']);assert pc.date.lt(cut).all();seen_codes.update(pc.code);known.update(pc.code)
    if watch:
        wl=pd.read_csv(watch,dtype={'code':str},parse_dates=['entry_date']);assert not wl.code.duplicated().any();assert wl.entry_date.le(cut).all();assert wl.plan_days.gt(0).all()
        for x in wl.itertuples():
            assert x.code in B and x.entry_date in B[x.code].index,'entry observation missing: '+x.code
            z=B[x.code].loc[x.entry_date];h,(_,mid,hi)=ref(B[x.code],z,x.entry_date,ix);active[x.code]=(x.entry_date,z,mid,hi,h.index.max() if pd.notna(hi) else None,x.entry_date+pd.Timedelta(days=int(x.plan_days)))
    def category(z):
        return 'A_and_B' if z.A and z.B else 'B_nonpositive_valuation' if z.B and z.N else 'B_only' if z.B else 'A_only' if z.A else 'N_only' if z.N else 'C_only'
    def calc(z,day,entry_y=None,rem=30):
        h,(lo,mid,hi)=ref(B[z.code],z,day,ix);T=z.d*(z.y-hi)*100;C=75*rem/365-5;ok=pd.notna(z.maturity) and z.maturity>day+pd.Timedelta(days=rem);cap=min(T+C-10,-10*z.d+C+50,-10*z.d+50) if pd.notna(T) and ok else np.nan;cap25=min(T+C-10,-25*z.d+C+50,-25*z.d+50) if pd.notna(T) and ok else np.nan
        return dict(ref_n=len(h),ref_first=h.index.min() if len(h) else pd.NaT,ref_last=h.index.max() if len(h) else pd.NaT,ref_low=lo,ref_neutral=mid,ref_high=hi,conservative_space_bp=T,entry_cap_bp=cap,entry_y_min=z.y-cap/(100*z.d),entry_y_min_extreme=z.y-cap25/(100*z.d),entry_cap_extreme_bp=cap25,at_observation_feasible=bool(pd.notna(cap) and cap>=0),maturity_ok=ok)
    process_days=[d for d in days if (d>=W[0][3] if mode=='replay' else d==cut)]
    for day in process_days:
        phase=next(((w,'pressure' if day<=e else 'repair') for w,b0,b1,s,e,r in W if s<=day<=r),('gap','monitor')) if mode=='replay' else ('daily','unclassified')
        w,ph=phase; today=D[D.date.eq(day)].copy();changed=today[today.age.le(3)];a=changed.recent_loss
        if w in pools:
            pp=pools[w].reindex(today.code);prior_fixed=(today.prior_y.to_numpy()-pp.y0.to_numpy())*pp.d0.to_numpy()*100;prior_fixed=np.where(pp.base_maturity.le(day),np.nan,prior_fixed)
        else:prior_fixed=np.full(len(today),np.nan)
        one=today[today.age.eq(1)];upshare=(one.recent_loss.lt(-1e-8).sum()/len(one)) if len(one) else np.nan
        today['C']=today.age.le(3)&((prior_fixed>=10-1e-8)|(today.earlier_loss.ge(10-1e-8)&today.earlier_age.le(3)))&(today.gvn_stable|today.tkn_stable)&(len(one)>=30 and upshare>.5);now=today.set_index('code')
        fixed=now.join(pools[w],how='inner') if w in pools else pd.DataFrame();fixed=fixed[~fixed.base_maturity.le(day)] if len(fixed) else fixed;loss=(fixed.y-fixed.y0)*fixed.d0*100 if len(fixed) else pd.Series(dtype=float)
        # Fixed pool comparison descriptive; exclude matured based on current day observation validity.
        market.append(dict(date=day,wave=w,phase=ph,valid_bonds=len(today),prior3=len(changed),up_y=int((a>1e-8).sum()),down_y=int((a< -1e-8).sum()),median_recent_loss_bp=a.median(),fixed_pool_seen=len(fixed),fixed_pool_loss_median_bp=loss.median(),A=int(today.A.sum()),B=int(today.B.sum()),N=int(today.N.sum()),C=int(today.C.sum()),same_day_market_up_share=upshare,valuation_catchup=int(today.valuation_trap.sum())))
        cand=today[today.A|today.B|today.N|today.C].sort_values('code'); dayrows=[]
        for z in cand.itertuples(index=False):
            # Series from raw current daily record for reference comparisons.
            s=now.loc[z.code].copy();s['code']=z.code;q=calc(s,day);cat=category(z);isnew=z.code not in seen_codes
            row=dict(date=day,wave=w,phase=ph,code=z.code,name=z.name,category=cat,flag_A=z.A,flag_B=z.B,flag_N=z.N,flag_C=z.C,gvn_stable=z.gvn_stable,tkn_stable=z.tkn_stable,gvn_age=z.gvn_age,gvn_loss=z.gvn_loss,first_discovery=isnew,y=z.y,d=z.d,prior_date=z.prior_date,prior_y=z.prior_y,prior_age=z.age,loss_bp=z.recent_loss,valuation_gap=z.gap,valuation_catchup=z.valuation_trap,tkn=z.tkn,gvn=z.gvn,**q,credit='unknown',bid='unknown',ofr='unknown',funding='unknown',actual_trade='unknown');dayrows.append(row);seen_codes.add(z.code);known.add(z.code)
            if mode=='replay' and w!='gap' and (w,cat) not in seen_cat and z.code not in active and isnew:
                # Only first lexical code per category per wave at first observed opportunity; not a ranked opportunity.
                seen_cat.add((w,cat));h,(_,mid,hi)=ref(B[z.code],s,day,ix);active[z.code]=(day,s,mid,hi,h.index.max() if pd.notna(hi) else None,day+pd.Timedelta(days=30));selected.append(dict(date=day,wave=w,category=cat,code=z.code,name=z.name,entry_y=z.y,entry_d=z.d,plan_days=30,entry_reference_high=hi,entry_cap_bp=q['entry_cap_bp'],hypothetical_only=True))
        candidates+=dayrows
        for code,(start,z0,mid0,hi0,lastref,end) in sorted(active.items()):
            if not start<=day<=end:continue
            rem=(end-day).days;b=B[code];hist=b[b.index<=day];last=hist.index.max();r=dict(date=day,wave=w,phase=ph,code=code,name=z0['name'],entry_date=start,remaining_days=rem,last_price_date=last,price_age=ix[day]-ix[last],observed=day in b.index,actual_trade='unknown',credit='unknown',funding='unknown',bid='unknown',ofr='unknown')
            if day not in b.index:
                track.append(dict(r,diagnostic='no_new_price_requote'));continue
            z=b.loc[day].copy();z['code']=code;h,(_,mid,hi)=ref(b,z,day,ix);fresh=bool(lastref is not None and ix[day]-ix[lastref]<=10 and all(pd.notna(z[c]) and z[c]!='' and z[c]==z0[c] for c in ATTR));g0=z0.d*(z0.y-z.y)*100;old=z0.d*(z.y-hi0)*100;roll=z.d*(z.y-hi)*100;cash=25*rem/365-2.5;carry=100*rem/365;hold=old+carry-2.5 if fresh else np.nan;stress=min(z0.d*(z.y-z0.y-.1)*100,-10*z.d);extreme=min(z0.d*(z.y-z0.y-.25)*100,-25*z.d);maturity_ok=bool(pd.notna(z.maturity) and z.maturity>end)
            diag='research_continuation_only'
            if rem<=0 or not maturity_ok:diag='plan_end_or_maturity_review'
            elif not fresh:diag='reference_revalidate'
            elif stress< -50 or extreme< -50:diag='risk_budget_review'
            elif old<=0:diag='space_exhausted_exit_quote_review'
            elif hold<=cash:diag='cash_comparison_review'
            q=calc(z,day,rem=rem);track.append(dict(r,y=z.y,d=z.d,gvn=z.gvn,tkn=z.tkn,historical_gain_bp=g0,old_ref_fresh=fresh,old_space_bp=old,rolling_space_bp=roll,rolling_neutral_space_bp=z.d*(z.y-mid)*100,remaining_carry_bp=carry,hold_bp=hold if maturity_ok else np.nan,cash_bp=cash,stress_mtm_bp=stress,extreme_mtm_bp=extreme,space_exhausted=bool(fresh and old<=0),risk_review=bool(stress< -50 or extreme< -50),diagnostic=diag,**q))
            if rem<=0 or not maturity_ok or pd.isna(z.gvn):continue
            holdg=z0.d*(z.gvn-hi0)*100+carry-2.5 if fresh else np.nan;hs=min(z0.d*(z.gvn-z0.y-.1)*100,-10*z.d)+carry-2.5;he=min(z0.d*(z.gvn-z0.y-.25)*100,-25*z.d)+carry-2.5
            # Compare only the small, previously discovered tracked cohort, not a ranking over future-selected bonds.
            for altcode in sorted(set(active)-{code}):
                if active[altcode][0]>day or day not in B[altcode].index:continue
                alt=B[altcode].loc[day];_,(_,_,ahi)=ref(B[altcode],alt,day,ix)
                if pd.isna(alt.tkn) or pd.isna(ahi) or pd.isna(alt.maturity) or alt.maturity<=end:continue
                sw=alt.d*(alt.tkn-ahi)*100+carry-7.5;ss=-10*alt.d+carry-7.5;se=-25*alt.d+carry-7.5
                swaps.append(dict(date=day,code=code,alternative=altcode,remaining_days=rem,held_gvn=z.gvn,alternative_tkn=alt.tkn,hold_bp=holdg,cash_bp=cash,switch_bp=sw,hold_stress_bp=hs,hold_extreme_bp=he,switch_stress_bp=ss,switch_extreme_bp=se,intersection=bool(pd.notna(holdg) and sw-10>max(holdg,cash) and ss>=hs and se>=he and -25*alt.d>=-50),actual_bid='unknown',actual_ofr='unknown',credit='unknown',actual_trade='unknown'))
    for name,x in [('market_daily',market),('private_candidates',candidates),('private_selection',selected),('private_tracking',track),('private_switch',swaps),('input_audit',inputs[inputs.date.le(cut.strftime('%Y-%m-%d'))])]:
        write(x,out/(name+'.csv'))
    print('daily',len(market),'candidates',len(candidates),'selected',len(selected),'track',len(track),'swaps',len(swaps))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--manifest');p.add_argument('--as-of');p.add_argument('--mode',choices=['replay','daily'],default='daily');p.add_argument('--watchlist');p.add_argument('--prior-candidates');p.add_argument('--baseline-start');p.add_argument('--baseline-end');a=p.parse_args();run(a.data,a.out,a.manifest,a.as_of,a.mode,a.watchlist,a.prior_candidates,a.baseline_start,a.baseline_end)
