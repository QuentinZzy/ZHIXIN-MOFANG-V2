import pandas as pd,numpy as np,matplotlib.pyplot as plt
from pathlib import Path
def finish(out,cache,public):
 if Path(__file__).resolve().parents[3] in (out.resolve(), *out.resolve().parents):
     raise ValueError('Private output must be outside the checkout')
 a=pd.read_pickle(out/'paths.pkl'); end=dict(W1='2026-11-06',W2='2026-11-20',W3='2026-12-04')
 g=a[(a.curve=='gov')&(a['mode']=='fixed')&(a.t<=a.wave.map(end))].copy()
 fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
 comp=[];cases=[]
 def case(tag,frame):
    if len(frame):
        row=frame.sort_values(['t','code']).iloc[0].copy()
        cases.append(dict(row,case=tag))
 for ax,(w,u) in zip(axs,g.groupby('wave')):
    n=u.t.nunique();ok=u.dropna(subset=['spread'])
    balanced=ok.groupby('code').size();balanced=set(balanced[balanced==n].index)
    for t,v in u.groupby('t'):
        f=v.dropna(subset=['spread'])
        comp.append([w,t,len(v),len(f),len(balanced),f.dy.mean(),f[f.code.isin(balanced)].dy.mean()])
    daily=ok.groupby('h')[['dy','benchmark']].mean()
    for col,color,label in [('dy','#116e83','Traded credit yield'),('benchmark','#c55c21','Matched Treasury')]:
        ax.plot([0,*daily.index],[0,*daily[col]],'o-',color=color,label=label)
    ax.axhline(0,color='grey',lw=.6);ax.set_title(w+' | anchor '+u.s.iloc[0][5:]);ax.set_xlabel('Observed data days');ax.grid(alpha=.2)
 axs[0].set_ylabel('Mean cumulative change (yield bp)');axs[0].legend(fontsize=8)
 fig.suptitle('Recovery from the last stress day | same bonds at both endpoints')
 fig.tight_layout();fig.savefig(public/'recovery.png',dpi=160);plt.close(fig)
 pd.DataFrame(comp,columns='wave day pool matched balanced_n observed_dy balanced_dy'.split()).to_csv(public/'composition.csv',index=False)
 a=a.query('mode=="rolling" and curve=="gov"').dropna(subset=['spread']).copy()
 case('sync',a[(a.benchmark<-.5)&(a.dy<-.5)&(a.spread<-.5)])
 case('wider',a[(a.benchmark<-.5)&(a.dy<-.5)&(a.spread>.5)])
 case('resilient',a[(a.benchmark>.5)&(a.dy.abs()<=.5)])
 seq=g.dropna(subset=['spread']).sort_values(['wave','code','h'])
 seq['prevdy']=seq.groupby(['wave','code']).dy.shift()
 seq['prevb']=seq.groupby(['wave','code']).benchmark.shift()
 case('repeated_lag',seq[(seq.prevb<-.5)&(seq.benchmark<-.5)&(seq.prevdy>=-.5)&(seq.dy>=-.5)])
 case('lag_then_fall',seq[(seq.prevb<-.5)&(seq.prevdy>=-.5)&(seq.dy>seq.prevdy+.5)])
 peer=pd.read_csv(cache.parent/'R00B_05_06/pairs.csv')
 diff=a.merge(peer[peer.primary&(peer.extra.abs()>5)],left_on=['code','s','t'],right_on=['code','day','td'])
 case('issuer_divergence',diff)
 vs=pd.concat([pd.DataFrame(__import__('json').loads((cache/(tag+'.json')).read_text(encoding='utf8'))) for tag in ['prev20','vdprior','vd12']]).set_index(['security_id','valuation_date']).valuation_yield
 a['dv']=100*(vs.reindex(pd.MultiIndex.from_frame(a[['code','t']])).values-vs.reindex(pd.MultiIndex.from_frame(a[['code','s']])).values)
 case('valuation_first',a[(a.dv<-.5)&(a.dy>=-.5)])
 case('trade_first',a[(a.dy<-.5)&(a.dv>=-.5)])
 result=pd.DataFrame(cases)
 for i,row in result.iterrows():
    code=row.code
    peers=a[a.s.eq(row.s)&a.t.eq(row.t)&a.market.eq(row.market)&a.kind.eq(row.kind)&a.rating.eq(row.rating)&a.dur.sub(row.dur).abs().le(.5)&a.code.ne(code)]
    result.loc[i,'peer_count']=len(peers);result.loc[i,'peer_dy']=peers.dy.median()
    issuer=a[a.s.eq(row.s)&a.t.eq(row.t)&a.issuer.ne('')&a.issuer.eq((row.issuer if pd.notna(row.issuer) else row.get('issuer_x','')))&a.code.ne(code)]
    result.loc[i,'issuer_count']=len(issuer);result.loc[i,'issuer_dy']=issuer.dy.median()
    future=a[a.code.eq(code)&a.t.gt(row.t)].sort_values('t')
    if len(future):result.loc[i,'next_seen_pair_end']=future.iloc[0].t;result.loc[i,'later_vs_t']=100*(future.iloc[0].yt-row.yt)
 result.to_csv(out/'private_cases.csv',index=False)
 cols=['case','dy','benchmark','spread','peer_count','peer_dy','issuer_count','issuer_dy','later_vs_t']
 print(result[cols].round(2).to_string(index=False))
 for fn in ['decomposition','groups','classes']:
    pd.read_csv(out/(fn+'.csv')).round(7).to_csv(public/(fn+'.csv'),index=False)
if __name__=='__main__':
 import sys
 finish(*map(Path,sys.argv[1:4]))
