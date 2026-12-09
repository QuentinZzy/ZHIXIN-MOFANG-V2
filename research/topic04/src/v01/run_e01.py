"""T04 E01: descriptive duration-premium comparison; no trading/prediction."""
import argparse, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd

WINDOWS = {'S1':('2026-10-30','2026-11-02'),'R1':('2026-11-03','2026-11-06'),
           'S2':('2026-11-16','2026-11-16'),'R2':('2026-11-17','2026-11-20'),
           'S3':('2026-11-26','2026-11-27'),'R3':('2026-11-30','2026-12-04')}
COLS={'债券代码':'code','主体评级':'rating','省份':'province','所属交易市场':'market','债券类型':'type','剩余期限':'tenor','成交价':'y','估值修正久期（中债）':'dur','到期日':'maturity','方向':'side','更新时间':'time'}
BASE=('2026-10-20','2026-10-27')

def load(src):
    files={}; rows=[]; manifest=[]
    for f in sorted(Path(src).glob('*.csv')):
        m=re.search(r'\d{4}-\d{2}-\d{2}',f.name)
        if not m or not ('2026-09-01' <= m[0] <= '2026-12-04'): continue
        day=m[0]; digest=hashlib.sha256(f.read_bytes()).hexdigest()
        if day in files:
            if files[day]!=digest: raise ValueError('Conflicting date: '+day)
            continue
        files[day]=digest
        x=pd.read_csv(f,dtype=str)
        missing=set(COLS)-set(x.columns)
        if missing: raise ValueError(f'{day}: missing {sorted(missing)}')
        x=x[list(COLS)].rename(columns=COLS);x['date']=day
        rows.append(x);manifest.append({'date':day,'sha256':digest,'records':len(x)})
    if not rows: raise ValueError('No dated input files in study range')
    return pd.concat(rows,ignore_index=True),pd.DataFrame(manifest)

def prepare(a):
    a=a.copy();a['date']=pd.to_datetime(a.date);a=a[a.date.dt.dayofweek<5].copy()
    a=a[a.code.notna() & a.code.str.strip().ne('')].copy()
    a['y']=pd.to_numeric(a.y,errors='coerce');a['dur']=pd.to_numeric(a.dur,errors='coerce')
    a['maturity']=pd.to_datetime(a.maturity,errors='coerce')
    v=a[a.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&a.y.gt(0)&a.dur.gt(0)&np.isfinite(a.y)&np.isfinite(a.dur)].copy()
    return a,v

def select(a,w): return a[a.date.between(*map(pd.Timestamp,w))]

def cohort(v):
    z=select(v,BASE)
    meta=z.sort_values(['date','time'],kind='stable').drop_duplicates('code',keep='last').set_index('code')[['rating','province','market','type','maturity']]
    daily=z.groupby(['code','date'])[['y','dur']].median()
    b=meta.join(daily.groupby('code').median().rename(columns={'y':'y0','dur':'d0'}))
    # Frozen full-cycle universe: require known maturity after study end.
    b=b[b.maturity.gt(pd.Timestamp('2026-12-04'))].copy()
    b['bucket']=pd.cut(b.d0,[0,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5'])
    return b

def compare(a,v,b,min_n=5):
    dims=['rating','province','market','type'];out=[];strata=[];cohort_rows=[]
    for stage,w in WINDOWS.items():
        z=select(v,w);raw=select(a,w)
        daily=z.groupby(['code','date']).y.median()
        q=b.join(daily.groupby('code').median().rename('y1'))
        q['dy_bp']=(q.y1-q.y0)*100;q['loss_bp']=q.d0*q.dy_bp
        q['seen']=q.index.isin(raw.code);q['gvn']=q.index.isin(z[z.side.eq('GVN')].code)
        for name,t in q.groupby('bucket',observed=True):
            m=t[t.loss_bp.notna()];cohort_rows.append(dict(stage=stage,bucket=name,n=len(t),raw_seen=int(t.seen.sum()),valid_seen=len(m),gvn_seen=int(t.gvn.sum()),yield0_median_pct=t.y0.median(),matched_loss_median_bp=m.loss_bp.median(),matched_dy_median_bp=m.dy_bp.median()))
        # Match baseline risk attributes, NOT yield: the yield difference is the outcome of interest.
        # Rating/region/type/market are coarse proxies, not verified identical credit quality.
        for keys,t in q.dropna(subset=dims).groupby(dims,observed=True):
            for short,long in [('<=1','1-3'),('1-3','3-5'),('3-5','>5')]:
                s=t[t.bucket.eq(short)];l=t[t.bucket.eq(long)]
                if min(len(s),len(l))<min_n: continue
                sm=s[s.loss_bp.notna()];lm=l[l.loss_bp.notna()]
                row=dict(stage=stage,short=short,long=long,**dict(zip(dims,keys)),n_short=len(s),n_long=len(l),seen_short=len(sm),seen_long=len(lm),baseline_premium_bp=(l.y0.median()-s.y0.median())*100,coverage_short=len(sm)/len(s),coverage_long=len(lm)/len(l),matched_premium_bp=(lm.y0.median()-sm.y0.median())*100,extra_loss_bp=lm.loss_bp.median()-sm.loss_bp.median(),extra_dy_bp=lm.dy_bp.median()-sm.dy_bp.median(),weight=min(len(sm),len(lm)))
                row['supported']=row['weight']>=min_n;strata.append(row)
    d=pd.DataFrame(strata)
    if not d.empty:
        for keys,t in d.groupby(['stage','short','long']):
            m=t[t.supported].copy();r=dict(zip(['stage','short','long'],keys));r.update(eligible_strata=len(t),supported_strata=len(m),baseline_short=int(t.n_short.sum()),baseline_long=int(t.n_long.sum()),matched_short=int(m.seen_short.sum()),matched_long=int(m.seen_long.sum()))
            for col in ['matched_premium_bp','extra_loss_bp','extra_dy_bp']:
                r[col]=np.average(m[col],weights=m.weight) if len(m) else np.nan
            out.append(r)
    return pd.DataFrame(cohort_rows),d,pd.DataFrame(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',required=True,type=Path);p.add_argument('--out-dir',required=True,type=Path);p.add_argument('--min-n',default=5,type=int);args=p.parse_args()
    if args.min_n<1: p.error('min-n must be positive')
    if args.out_dir.resolve().is_relative_to(args.data_dir.resolve()):p.error('Output must be outside input directory')
    a,manifest=load(args.data_dir);a,v=prepare(a)
    for name,w in {'BASE':BASE,**WINDOWS}.items():
        if select(a,w).empty:raise ValueError('Missing window '+name)
    b=cohort(v)
    if b.empty:raise ValueError('No eligible baseline bonds')
    results=compare(a,v,b,args.min_n);args.out_dir.mkdir(parents=True,exist_ok=True)
    for name,df in zip(['E01_cohort','E01_strata','E01_comparison'],results):df.to_csv(args.out_dir/(name+'.csv'),index=False,encoding='utf-8-sig')
    manifest.to_csv(args.out_dir/'E01_input_manifest.csv',index=False)
    print(f'Baseline n={len(b)}; raw rows={len(a)}; valid rows={len(v)}; observed data only')
if __name__=='__main__':main()
