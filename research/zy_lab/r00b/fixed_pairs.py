"""Fixed two-date comparisons. Static identity joins are retrospective only."""
import pandas as pd
import numpy as np
from coverage_study import panel
from offline_inputs import write


def compare(d, m, dest):
    x = panel(d).join(m, on="code")
    x["lag"] = x.groupby("code").ix.diff()
    # All observed start days. The nearest previous observation is the primary schedule.
    t = x[["code","ix","y","lag"]].rename(columns={"ix":"end","y":"yt"})
    a = x.drop(columns="lag").merge(t,on="code")
    a = a[(a.end>a.ix)&(a.end<=a.ix+20)].copy()
    a["age"] = a.end-a.ix
    a["primary"] = a.age.eq(a.lag)
    a["band"] = pd.cut(a.age,[0,1,3,5,10,20],labels=["1","2-3","4-5","6-10","11-20"])
    a["dx"] = (a.yt-a.y)*100
    a["key"] = a.index
    a["td"] = a.end.map(x.set_index("ix").day.groupby(level=0).first())
    # Determine ranking at s before checking t.
    f = x[x.issuer.ne("")][["code","issuer","ix","market","kind","option_profile","perpetual",
                            "grade","credit","guarantee_verified","payment","dur"]]
    b = f.merge(f,on=["issuer","ix"],suffixes=("","_j"))
    b = b[b.code!=b.code_j].copy()
    b["diff"] = (b.dur-b.dur_j).abs()
    flag = pd.Series(True,index=b.index)
    for field in ["market","kind","option_profile","perpetual"]:
        flag = flag & b[field].ne("") & b[field].eq(b[field+"_j"])
        b["same_"+field] = flag
    for w in [0.25,0.5,1]:
        b["width"+str(w)] = flag & b["diff"].le(w+1e-10)
    b["legal"] = (b["width0.5"] & b.grade.eq("A") &
                  b.grade_j.eq("A") & b.credit.eq(b.credit_j))
    b["strict"] = b.legal & b.payment.ne("") & b.payment.eq(b.payment_j) & (
        b.guarantee_verified.ne("") & b.guarantee_verified.eq(b.guarantee_verified_j))
    rank = b[b["width0.5"]].sort_values(["diff","code_j"]).drop_duplicates(["code","ix"])
    b["first"] = b.index.isin(rank.index)
    cols = ["same_market","same_kind","same_option_profile","same_perpetual",
            "width0.25","width0.5","width1","legal","strict","first"]
    # Compare separate endpoint availability before requiring reference identity.
    sizes = f.groupby(["issuer","ix"]).size()
    for col,day in [("left","ix"),("right","end")]:
        a[col] = sizes.reindex(pd.MultiIndex.from_arrays([a.issuer,a[day]])).fillna(0).values-1
    p = a[["key","code","ix","end","dx","td","day","issuer","grade","band","primary"]].merge(
        b[["code","ix","code_j","grade_j","diff"]+cols],on=["code","ix"])
    p = p.merge(a[["code","ix","end","dx"]].rename(columns={"code":"code_j","dx":"dj"}),
                on=["code_j","ix","end"])
    p["extra"] = p.dx-p.dj
    p["fixed"] = True
    summaries = []
    for mode,u in [("last",a[a.primary]),("all",a)]:
        for band,g in [("total",u),*u.groupby("band",observed=True)]:
            sub = p[p.key.isin(g.key)]
            for label in ["targets","both","fixed",*cols]:
                r = sub
                if label=="targets":
                    h=g
                elif label=="both":
                    h=g[(g.left>0)&(g.right>0)]
                else:
                    r=sub[sub[label]]
                    h=g[g.key.isin(r.key)]
                n = len(h)
                cnt = h[h.issuer.ne("")].issuer.value_counts()
                refs = r.code_j.value_counts() if label not in ("targets","both") else pd.Series(dtype=int)
                days = len(h.drop_duplicates(["code","end"]))
                summaries.append([mode,band,label,n,days,h.code.nunique(),len(cnt),len(refs),
                    refs.sum(),refs.max(),refs.sum()/len(refs) if len(refs) else None,
                    cnt.head(1).sum(),cnt.head(5).sum(),days/len(x),n/len(g),
                    days/len(g.drop_duplicates(["code","end"]))])
    report = pd.DataFrame(summaries,columns="mode band layer events unique_days codes issuers refs links max_reuse mean_reuse top1 top5 fraction_panel fraction_events fraction_targets".split())
    write(report,dest,"layers")
    q = p[p["width0.5"]].copy()
    q["diff_bucket"] = np.where(q["diff"]<=.2500000001,"tight","wide")
    j = q.groupby("key").dj.agg(["median","size"])
    j["nearest"] = q[q["first"]].set_index("key").dj
    z = a.join(j,how="inner")
    z["relative"] = z.dx-z["median"]
    z["nearest_extra"] = z.dx-z.nearest
    z["legal_pair"] = z.key.isin(q[q.legal].key)
    write(q,dest,"pairs")
    write(z,dest,"targets")
    return x,a,report,q,z

def stats(h,q):
    rows=[]
    def add(name,t,col="relative"):
        v=t[col].dropna()
        if len(v):
            rows.append([name,len(v),v.mean(),v.abs().mean(),v.abs().median(),
                         *v.quantile([.1,.25,.5,.75,.9]),(v.abs()>=10-1e-8).sum()])
    counts=h.groupby("issuer").size().sort_values(ascending=False,kind="stable")
    add("target",h)
    for field in ["code","issuer"]:
        t=h.groupby(field).relative
        add(field,t.mean().to_frame())
        add(field+"_abs_first",t.agg(lambda x:x.abs().mean()).to_frame())
    for n in [1,5]:
        add("exclude"+str(n),h[~h.issuer.isin(counts.index[:n])])
    for f in ["grade","band"]:
        for name,t in h.groupby(f,observed=True):
            add(str(name),t)
    add("legal_targets",h[h.legal_pair])
    add("legal_pairs",q[q.legal],"extra")
    add("nearest_frozen",h,"nearest_extra")
    add("median_common",h[h.nearest_extra.notna()])
    add("all_pairs",q,"extra")
    for label,t in q.groupby("diff_bucket"):
        add(label,t,"extra")
    return pd.DataFrame(rows,columns="weight n mean mean_abs median_abs p10 p25 p50 p75 p90 abs_ge10".split())


def frozen(d, sept, dest):
    # Only the September snapshot, no later names, terms or ratings.
    y=panel(d)
    y=y[y.day.gt("2026-09-21")].join(sept[["issuer","perpetual"]],on="code")
    y=y.dropna(subset=["issuer","perpetual"])
    y=y[y.perpetual.isin(["是","否"]) & y.issuer.ne("")]
    y["s"]=y.groupby("code").ix.shift()
    y["ys"]=y.groupby("code").y.shift()
    start=y.drop(columns="s").rename(columns={"ix":"s"}).loc[:,["code","s","issuer","market","kind","perpetual","dur"]]
    b=start.merge(start,on=["s","issuer","market","kind","perpetual"],suffixes=("","_j"))
    b["dd"]=(b.dur-b.dur_j).abs()
    b=b[(b.code!=b.code_j)&b.dd.le(.5000000001)&b.kind.ne("")]
    b=b.sort_values(["dd","code_j"]).drop_duplicates(["code","s"])
    t=y[y.ix.sub(y.s).between(1,20)][["code","s","ix","ys","y"]].merge(b,on=["code","s"])
    t=t.merge(y[["code","ix","y"]].rename(columns={"code":"code_j","y":"jt"}),on=["code_j","ix"])
    t=t.merge(y[["code","ix","y"]].rename(columns={"code":"code_j","ix":"s","y":"js"}),on=["code_j","s"])
    t["extra"]=100*(t.y-t.ys-t.jt+t.js)
    write(t,dest,"frozen_sept")
    return t
