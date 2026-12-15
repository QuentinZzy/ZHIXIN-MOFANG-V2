"""Deterministic local sample design. Does not issue requests."""
import hashlib

import numpy as np
import pandas as pd

from offline_inputs import write, unique


def select(df, folder, sources):
    cutoff = "2026-09-24"
    early = df[df.day.le(cutoff) & df.y.gt(0) & df.dur.gt(0) & df.maturity.gt(cutoff)].copy()
    early = early.sort_values(["day", "line"])
    x = early.drop_duplicates("code", keep="last").set_index("code").copy()
    x["active"] = early.groupby("code").day.nunique()
    x["activity"] = pd.cut(x.active, [0, 1, 3, 100], labels=["1", "2-3", "4+"])
    x["duration"] = pd.cut(x.dur, [0, 1, 3, 5, np.inf], labels=["0-1", "1-3", "3-5", ">5"])
    x["tenor"] = pd.cut((x.maturity - pd.Timestamp(cutoff)).dt.days / 365.25,
                        [0, 1, 3, 5, np.inf], labels=["0-1", "1-3", "3-5", ">5"])
    x["structure"] = np.select([x.plain, x["剩余期限"].str.contains("N")],
                                ["simple", "N"], default="split")
    # A dated, retrospective name proxy only. No post-cutoff identity backfill.
    x["name"] = sources[sources.snapshot_label.eq("0918")].groupby("code").name.agg(unique)
    x["hash"] = [hashlib.sha256(("LAB01-0924-" + k).encode()).hexdigest() for k in x.index]
    x = x.sort_values("hash")
    chosen = []
    for market, quota in [("银行间", 90), ("上海", 70), ("深圳", 40)]:
        market_pool = x[x.market == market]
        selected = []
        # Same-market pairs first, no tuning against later price outcomes.
        groups = market_pool[market_pool.name.fillna("").ne("")].groupby("name", sort=False)
        for _, g in groups:
            if len(g) >= 2 and len(selected) < quota // 2:
                selected.extend(g.index[:2])
        for structure, amount in [("N", quota//10), ("split", quota//5), ("simple", quota//2)]:
            n = (x.loc[selected, "structure"] == structure).sum()
            pool = market_pool[market_pool.structure.eq(structure) & ~market_pool.index.isin(selected)]
            selected.extend(pool.index[:max(0, min(quota-len(selected), amount-n))])
        # Fill shortfalls by favoring sparse cells in each dimension.
        while len(selected) < quota:
            pool = market_pool[~market_pool.index.isin(selected)]
            score = pd.Series(0., index=pool.index)
            for col in ["rating", "activity", "duration", "region", "tenor"]:
                freq = x.loc[selected, col].value_counts()
                score += 1 / (1 + pool[col].astype(object).map(freq).fillna(0))
            selected.append(score.idxmax())
        chosen.extend(selected)
    result = x.loc[chosen, ["market", "structure", "rating", "duration", "tenor", "region",
                            "activity", "active", "name", "day", "hash"]].copy()
    if not result.index.is_unique or len(result) != 200:
        raise ValueError("Invalid sample")
    result = result.sort_values("hash")
    result["batch"] = np.arange(len(result)) // 50 + 1
    write(result.reset_index(), folder, "sample200")
    return result
