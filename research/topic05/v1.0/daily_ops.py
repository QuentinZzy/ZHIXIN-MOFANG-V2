"""Daily research workbench. No trades, rankings, automatic market stages or approval.
All outputs private. Frozen replay/core are unchanged; this is an EOD operational layer.
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from core import load, ref, write, COL

STAGES=['常态','压力积累','压力释放','有效承接','持续修复','修复转弱','待判断']
UNKNOWN='unknown'

def read_optional(path, required):
    if not path: return pd.DataFrame(columns=required)
    r=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig');
    if not set(required)<=set(r.columns): raise ValueError(f'{path}: missing {set(required)-set(r.columns)}')
    return r

def dated(path,cols,day,unique=None):
    r=read_optional(path,['date']+cols)
    if len(r) and not r.date.eq(day).all(): raise ValueError('Manual review must be dated current EOD: '+str(path))
    if unique and r[unique].duplicated().any(): raise ValueError('Duplicate manual review: '+str(path))
    if not unique and len(r)>1: raise ValueError('Expected one manual record: '+str(path))
    return r

def textval(row,k,default=UNKNOWN):
    s=str(row.get(k,'')).strip();return s if s and s.lower() not in ['nan','none'] else default

def funding(path,day):
    # Balances are gross confirmed resources BEFORE reserves/commitments/other occupation.
    cols=['gross_available_cash','confirmed_undrawn_financing','liquidity_reserve','cash_margin_reserve','committed_unpaid','other_occupation','expected_unsettled_receipts','currency','evidence','nonoverlap_confirmed','settlement_and_term_confirmed','reviewer']
    r=dated(path,cols,day); row=r.iloc[0].to_dict() if len(r) else {}; out={k:textval(row,k) for k in cols};out['date']=day;out['uncommitted_funds']=np.nan;out['funding_status']='unknown';out['reason']='资金未核实；预计回款不计入'
    keys=cols[:7]; vals={}
    for k in keys:
        if out[k]==UNKNOWN:continue
        try: v=float(out[k]);assert math.isfinite(v) and v>=0
        except (ValueError,AssertionError):raise ValueError('Invalid nonnegative funding field: '+k)
        vals[k]=v
    if all(k in vals for k in keys[:6]) and all(out[k]!=UNKNOWN for k in ['currency','evidence','reviewer']) and out['nonoverlap_confirmed']=='yes' and out['settlement_and_term_confirmed']=='yes':
        available=vals[keys[0]]+vals[keys[1]]-sum(vals[k] for k in keys[2:6]);out['uncommitted_funds']=available;out['funding_status']='positive_research_budget' if available>0 else 'no_uncommitted_funds';out['reason']='未承诺资金为确认资源减各独立占用；预计回款完全不计；正值不代表个券资金已批准'
    return out

def market_review(path,day):
    cols=['stage','previous_stage','support','counterevidence','change','research_action','reviewer','evidence_source']; r=dated(path,cols,day);row=r.iloc[0].to_dict() if len(r) else {};out={k:textval(row,k) for k in cols};out['date']=day
    if out['stage']==UNKNOWN:out['stage']='待判断'
    if out['stage'] not in STAGES or out['previous_stage'] not in STAGES+[UNKNOWN]:raise ValueError('Unknown Topic01 stage')
    if out['stage']!='待判断' and any(out[k]==UNKNOWN for k in cols[1:]):raise ValueError('Stage requires previous stage, supporting/contrary evidence, change, action, reviewer and source')
    out['stage_source']='human_review' if out['stage']!='待判断' else 'unclassified_no_human_review';return out

def valid_current_rows(data,day):
    matches=sorted(Path(data).glob('*'+day.strftime('%Y-%m-%d')+'*.csv'))
    if not matches:raise ValueError('Missing daily input '+str(day))
    raw=pd.read_csv(matches[0],dtype=str,keep_default_na=False).rename(columns=COL)
    m=pd.to_datetime(raw.maturity,errors='coerce')
    return raw[raw.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&pd.to_numeric(raw.y,errors='coerce').gt(0)&pd.to_numeric(raw.d,errors='coerce').gt(0)&(m.isna()|m.gt(day))].copy()

def market_indicators(data,D,ix,day,v):
    # Exactly same valid-price filter as core; count recorded rows, not amounts.
    cur=D[D.date.eq(day)].set_index('code');previous=[d for d in ix if d<day];prev=D[D.date.eq(max(previous))].set_index('code') if previous else cur.iloc[0:0];out={}
    for side in ['gvn','tkn']:
        same=cur[[side,'d']].join(prev[[side,'d']],rsuffix='_prev',how='inner').dropna();gain=(same[side+'_prev']-same[side])*same.d_prev*100
        out[side+'_matched_prev_day']=len(same);out[side+'_median_gain_price_bp']=gain.median();out[side+'_up_share']=float((gain>1e-8).mean()) if len(same) else np.nan
    out['valid_trade_rows']=len(v)
    previous_v=valid_current_rows(data,max(previous)) if previous else v.iloc[0:0]
    for side in ['GVN','TKN']:
        out[side.lower()+'_valid_rows']=int(v.side.eq(side).sum());out[side.lower()+'_previous_valid_rows']=int(previous_v.side.eq(side).sum()) if previous else np.nan
    denom=out['gvn_valid_rows']+out['tkn_valid_rows'];out['gvn_share_of_two_directions']=out['gvn_valid_rows']/denom if denom else np.nan;out['valuation_paired_bonds']=int(cur.gap.notna().sum());out['valuation_tail_ge10_yield_bp']=int(cur.gap.ge(10-1e-8).sum());out['previous_valuation_paired_bonds']=int(prev.gap.notna().sum());out['previous_valuation_tail_ge10_yield_bp']=int(prev.gap.ge(10-1e-8).sum());return out

def prior_state(path,day,previous_day):
    r=read_optional(path,['date','code']);state={}; snapshot='first_discovery_date' in r.columns
    if len(r):
        parsed=pd.to_datetime(r.date,errors='raise');assert parsed.lt(pd.Timestamp(day)).all(),'Prior records must precede observation date'
        if snapshot:
            if r.code.duplicated().any() or r.date.nunique()!=1:raise ValueError('Prior snapshot must have one row per code and one date')
            if previous_day is None or r.date.iloc[0]!=previous_day:raise ValueError('State gap: process each effective data day in sequence, or explicitly bootstrap a historical date/code ledger')
            for z in r.to_dict('records'):
                for k in ['first_discovery_date','last_anomaly_date']:
                    if not z.get(k) or pd.Timestamp(z[k])>pd.Timestamp(z['date']):raise ValueError('Invalid prior date: '+k)
                if pd.Timestamp(z['first_discovery_date'])>pd.Timestamp(z['last_anomaly_date']):raise ValueError('Invalid lifecycle chronology')
                if z.get('lifecycle_status') not in ['active','closed']:raise ValueError('Invalid lifecycle status')
                for k,v in z.items():
                    if (k=='last_manual_date' or k.endswith('_failure_date')) and v and pd.Timestamp(v)>pd.Timestamp(z['date']):raise ValueError('Future review evidence: '+k)
                state[z['code']]=z
        else:
            for c,g in r.groupby('code'):
                state[c]=dict(first_discovery_date=g.date.min(),last_anomaly_date=g.date.max(),lifecycle_status='active',last_manual_date='',last_manual_reason='',last_manual_reviewer='')
    return state,('snapshot' if snapshot else 'historical_ledger' if len(r) else 'initial_run')

def run(data,out,asof=None,prior=None,market=None,funds=None,reviews=None):
    out=Path(out);D,B,_,ix,_,_=load(data);day=pd.Timestamp(asof) if asof else max(ix);assert day in ix;ds=day.strftime('%Y-%m-%d');days=sorted(d for d in ix if d<=day);prev=days[-2].strftime('%Y-%m-%d') if len(days)>1 else None;state,bootstrap=prior_state(prior,ds,prev)
    D=D[D.date.le(day)].copy();valid_rows=valid_current_rows(data,day);last_raw=valid_rows.sort_values('time',kind='stable').drop_duplicates('code',keep='last').set_index('code').to_dict('index');cand=pd.read_csv(out/'private_candidates.csv',dtype={'code':str}) if (out/'private_candidates.csv').stat().st_size>5 else pd.DataFrame(columns=['code','date']);assert cand.empty or pd.to_datetime(cand.date).eq(day).all();assert not cand.code.duplicated().any();codes=set(cand.code);cm=cand.set_index('code').to_dict('index');
    f=funding(funds,ds);mr=market_review(market,ds);m=pd.read_csv(out/'market_daily.csv').iloc[0].to_dict();m.update(market_indicators(data,D,ix,day,valid_rows));m.update(mr);m['review_note']='历史回放阶段不作为当日判断；方向笔数非资金流、尾部为当日配对债券数';write([m],out/'market_review.csv');write([f],out/'funding_review.csv')
    reviewcols=['code','action','credit','terms','liquidity','risk','funding','reason','reviewer','evidence'];rv=dated(reviews,reviewcols,ds,'code');rm=rv.set_index('code').to_dict('index');allowed=set(state)|codes
    if not set(rm)<=allowed:raise ValueError('Manual review code outside discovered pool')
    rows=[]
    for code in sorted(allowed):
        old=state.get(code,{});new=code not in state;hit=code in codes;closed=old.get('lifecycle_status')=='closed';man=rm.get(code,{});act=textval(man,'action','keep');
        if act not in ['keep','close','reopen']:raise ValueError('Invalid action')
        if man and any(textval(man,k)==UNKNOWN for k in ['reason','reviewer','evidence']):raise ValueError('Manual review requires reason, reviewer and evidence')
        if act=='close':closed=True
        if act=='reopen':closed=False
        fields={k:textval(man,k) for k in ['credit','terms','liquidity','risk','funding']}
        # An old approval expires; a documented rejection stays unresolved until explicit pass.
        inherited_fail=[]
        for k in fields:
            if fields[k]==UNKNOWN and old.get(k)=='fail':fields[k]='fail';inherited_fail.append(k)
        if any(v not in ['pass','fail',UNKNOWN] for v in fields.values()):raise ValueError('Manual check must be pass/fail/unknown')
        first=old.get('first_discovery_date',ds);last_hit=ds if hit else old['last_anomaly_date'];b=B.get(code);hist=b[b.index<=day] if b is not None else pd.DataFrame();observed=bool(len(hist) and day in hist.index);latest=hist.iloc[-1] if len(hist) else None;last=hist.index[-1] if len(hist) else None
        r=dict(date=ds,code=code,name=latest['name'] if latest is not None else '',first_discovery_date=first,last_anomaly_date=last_hit,lifecycle_status='closed' if closed else 'active',new_discovery=new,anomaly_today=hit,category_today=cm[code].get('category') if hit else '',observed_today=observed,last_price_date=last,price_age_data_days=ix[day]-ix[last] if last is not None else np.nan,last_observed_y_pct=latest.y if latest is not None else np.nan,current_y_pct=np.nan,current_duration=np.nan,current_valuation_pct=np.nan,current_gap_yield_bp=np.nan,current_tkn_pct=np.nan,current_gvn_pct=np.nan,latest_record_update_time='',latest_record_side='',latest_record_y_pct=np.nan,reference_status='unknown_no_new_price',change_from_prior_price_bp=np.nan,ref_n=np.nan,ref_first='',ref_last='',ref_low_pct=np.nan,ref_neutral_pct=np.nan,ref_high_pct=np.nan,conservative_space_bp=np.nan,entry_cap_bp=np.nan,entry_y_min_pct=np.nan,entry_cap_extreme_bp=np.nan,entry_y_min_extreme_pct=np.nan,valuation_catchup=np.nan,review_status='unknown',**fields,market_stage=mr['stage'],funding_snapshot_status=f['funding_status'],bid=UNKNOWN,ofr=UNKNOWN,actual_trade=UNKNOWN,last_manual_date=ds if man else old.get('last_manual_date',''),last_manual_reason=man.get('reason',old.get('last_manual_reason','')),last_manual_reviewer=man.get('reviewer',old.get('last_manual_reviewer','')),last_manual_evidence=man.get('evidence',old.get('last_manual_evidence','')))
        if observed:
            z=hist.loc[day];h,(lo,mid,hi)=ref(hist,z,day,ix);prevh=hist[hist.index<day];p=prevh.iloc[-1] if len(prevh) else None;space=z.d*(z.y-hi)*100;C=75*30/365-5;maturity_ok=pd.notna(z.maturity) and z.maturity>day+pd.Timedelta(days=30);cap=lambda s:min(space+C-10,-s*z.d+C+50,-s*z.d+50) if pd.notna(space) and maturity_ok else np.nan
            r.update(latest_record_update_time=last_raw[code]['time'],latest_record_side=last_raw[code]['side'],latest_record_y_pct=float(last_raw[code]['y']),reference_status='diagnostic_available' if pd.notna(hi) else 'insufficient_or_attribute_mismatch',current_y_pct=z.y,current_duration=z.d,current_valuation_pct=z.valuation,current_gap_yield_bp=z.gap,current_tkn_pct=z.tkn,current_gvn_pct=z.gvn,change_from_prior_price_bp=(p.y-z.y)*p.d*100 if p is not None else np.nan,ref_n=len(h),ref_first=h.index.min() if len(h) else '',ref_last=h.index.max() if len(h) else '',ref_low_pct=lo,ref_neutral_pct=mid,ref_high_pct=hi,conservative_space_bp=space,entry_cap_bp=cap(10),entry_y_min_pct=z.y-cap(10)/(100*z.d),entry_cap_extreme_bp=cap(25),entry_y_min_extreme_pct=z.y-cap(25)/(100*z.d),valuation_catchup=bool(p is not None and ix[day]-ix[prevh.index[-1]]<=3 and z.gap<p.gap-1e-8 and z.paired_y>p.paired_y+1e-8))
        # Separate price evidence routing from approval/work queue. No automatic close or rank.
        if closed: evidence='人工关闭；保留历史' ; queue='已关闭（人工）'
        elif not observed: evidence='无新价；旧价不可执行';queue='继续观察'
        elif not hit: evidence='当日不再满足异常诊断；重评原机会而非自动退出';queue='重新评价'
        elif r['valuation_catchup']: evidence='估值偏离收窄且实际成交恶化';queue='重新评价'
        elif pd.isna(r['entry_cap_bp']): evidence='参考或期限不足，询价上界未知';queue='继续观察'
        elif r['entry_cap_extreme_bp']<0: evidence='严压力下观察价不满足示例条件；需更低报价并重新核锚';queue='条件性询价'
        else: evidence='保守参照及两种示例压力算术条件可比较；实际报价未知';queue='优先核价'
        r['price_evidence_route']=queue
        r['inherited_unresolved_failures']=','.join(inherited_fail)
        for k in fields:
            r[k+'_failure_date']=old.get(k+'_failure_date',old.get('last_manual_date','')) if k in inherited_fail else ds if fields[k]=='fail' else ''
            r[k+'_failure_evidence']=old.get(k+'_failure_evidence',old.get('last_manual_evidence','')) if k in inherited_fail else man.get('evidence','') if fields[k]=='fail' else ''
        hard_fail=[k for k,v in fields.items() if v=='fail']
        if not closed:
            if hard_fail or f['funding_status']=='no_uncommitted_funds':queue='暂时排除';evidence+='；硬约束否决：'+(','.join(hard_fail) or '未承诺资金≤0')
            elif fields['credit']!= 'pass' or fields['terms']!='pass':
                if observed and hit:queue='信用核查优先'
                evidence+='；信用/条款未通过核查'
            elif f['funding_status']!='positive_research_budget' or any(fields[k]!='pass' for k in ['funding','liquidity','risk']): evidence+='；资金/流动性/风险未确认，禁止认定可执行'
        r['review_status']=queue;r['reason']=evidence;r['execution_status']='not_confirmed';r['manual_order']='';rows.append(r)
    df=pd.DataFrame(rows) if rows else pd.DataFrame(columns=['date','code','first_discovery_date','last_anomaly_date','lifecycle_status','new_discovery','anomaly_today','observed_today','review_status']);write(df,out/'candidate_state.csv');work=df[df.lifecycle_status.eq('active')].copy();write(work,out/'research_worklist.csv');
    if len(df):summary=df.groupby(['lifecycle_status','review_status'],dropna=False).size().reset_index(name='n')
    else:summary=pd.DataFrame(columns=['lifecycle_status','review_status','n'])
    write(summary,out/'worklist_summary.csv');write([dict(date=ds,bootstrap=bootstrap,prior_count=len(state),current_anomalies=len(codes),total=len(df),new_discoveries=int(df.new_discovery.sum()) if len(df) else 0,prior_retained=len(state),no_new_price=int((~df.observed_today).sum()) if len(df) else 0,observed_no_anomaly=int((df.observed_today&~df.anomaly_today).sum()) if len(df) else 0,closed=int(df.lifecycle_status.eq('closed').sum()) if len(df) else 0,actual_executions_confirmed=0)],out/'lifecycle_summary.csv');print('daily ops:',ds,bootstrap,len(df),'tracked')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--as-of');p.add_argument('--prior-candidates');p.add_argument('--market-review');p.add_argument('--funding-review');p.add_argument('--candidate-review');a=p.parse_args();run(a.data,a.out,a.as_of,a.prior_candidates,a.market_review,a.funding_review,a.candidate_review)
