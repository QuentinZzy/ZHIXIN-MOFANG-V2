"""Count unique target bond-days, not pairs. No interpolation or price predictions."""
import numpy as np
import pandas as pd

from offline_inputs import write, unique


def panel(df, expanded=False):
    valid = df.y.gt(0) & df.dur.gt(0)
    if not expanded:
        valid &= df.plain
    valid &= df.maturity.isna() | df.maturity.gt(pd.to_datetime(df.day))
    return df[valid].groupby(["code", "day"], as_index=False).agg(
        ix=("ix", "first"), market=("market", "first"), kind=("kind", "first"),
        region=("region", "first"), dur=("dur", "median"), y=("y", "median"))


def study(df, mapping, folder, expanded=False):
    if set(df.code) != set(mapping.index):
        raise ValueError("Mapping universe differs")
    x = panel(df, expanded).join(mapping, on="code")
    if expanded:
        # Presence only: never splice yields from different exercise conventions.
        basis = df.assign(basis=np.select([df.plain, df["剩余期限"].str.contains("N")],
                                          ["plain", "N"], default="split"))
        key = basis.groupby(["code", "day"]).basis.agg(unique)
        x = x.join(key, on=["code", "day"])
    known = x[x.issuer.ne("")]
    # Build pairs by integer position; target and comparator each appear just once per day.
    pair = known[["issuer"]].reset_index().merge(known[["issuer"]].reset_index(), on="issuer")
    i, j = pair.index_x.to_numpy(), pair.index_y.to_numpy()
    del pair
    idx, code = x.ix.to_numpy(), x.code.to_numpy()
    age = idx[i] - idx[j]
    keep = (code[i] != code[j]) & (age >= 0) & (age < 20)
    i, j, age = i[keep], j[keep], age[keep]

    def same(col):
        values = x[col].to_numpy()
        return (values[i] != "") & (values[i] == values[j])

    base = np.ones(len(i), dtype=bool)
    market = same("market")
    kind = market & same("kind")
    terms = kind & same("option_profile") & same("perpetual")
    if expanded:
        terms &= same("basis")
    named = terms & same("guarantee")
    strict = terms & same("guarantee_verified") & same("payment")
    order = terms & same("payment")
    distance = np.abs(x.dur.to_numpy()[i] - x.dur.to_numpy()[j])
    layers = dict(issuer=base, market=market, kind=kind, profile=terms,
                  named_guarantor=named, order=order, confirmed_order_guarantee=strict)
    for label, mask in [("strict", strict), ("named", named), ("profile", terms), ("kind", kind)]:
        for width in (0.25, 0.5, 1):
            layers[f"{label}_{width}"] = mask & (distance <= width + 1e-10)
    a = x.grade.to_numpy() == "A"
    layers["A_only"] = a[i] & a[j] & same("credit")
    layers["A_kind_0.5"] = layers["A_only"] & layers["kind_0.5"]
    layers["A_profile_0.5"] = layers["A_only"] & layers["profile_0.5"]
    ab = x.grade.isin(["A", "B"]).to_numpy()
    layers["AB"] = ab[i] & ab[j]
    layers["AB_profile_0.5"] = layers["AB"] & layers["profile_0.5"]
    rows = []
    nearest = x[["code", "day", "issuer", "grade", "region"]].copy()
    for label, mask in layers.items():
        gap = np.full(len(x), 99)
        np.minimum.at(gap, i[mask], age[mask])
        nearest["age_" + label] = np.where(gap < 20, gap, np.nan)
        previous = 0
        for window in [1, 3, 5, 10, 20]:
            hit = gap < window
            complete = idx >= window - 1
            rows.append([label, window, hit.sum(), hit.sum() - previous,
                         x.loc[hit, "code"].nunique(), x.loc[hit, "issuer"].nunique(),
                         complete.sum(), (hit & complete).sum()])
            previous = hit.sum()
    summary = pd.DataFrame(rows, columns=["layer", "days", "hits", "new", "codes", "issuers",
                                          "full_window", "hits_full_window"])
    parent = {"market": "issuer", "kind": "market", "profile": "kind",
              "named_guarantor": "profile", "order": "profile",
              "confirmed_order_guarantee": "named_guarantor", "A_profile_0.5": "A_only",
              "A_kind_0.5": "A_only", "AB_profile_0.5": "AB"}
    for label, root in [("named", "named_guarantor"), ("strict", "confirmed_order_guarantee"),
                        ("kind", "kind"), ("profile", "profile")]:
        for w in ("0.25", "0.5", "1"):
            parent[label + "_" + w] = root
    lookup = summary.set_index(["layer", "days"]).hits
    summary["base"] = summary.layer.map(parent).fillna("universe")
    summary["total"] = len(x)
    summary["rate_pct"] = (summary.hits / len(x) * 100).round(4)
    summary["delta_pp"] = [round(100 * (r.hits - lookup.get((r.base, r.days), len(x))) /
                                len(x), 4) for r in summary.itertuples()]
    write(summary, folder, "coverage")
    write(nearest, folder, "nearest_peer_age")
    visible = mapping[mapping.issuer.ne("")].reset_index()
    stats = visible.groupby("issuer").agg(codes=("code", "size"), A=("grade", lambda v: (v == "A").sum()))
    stats = stats.join(known.groupby("issuer").agg(
        active=("code", "nunique"), days=("day", "nunique"), bond_days=("day", "size"),
        markets=("market", "nunique")))
    stats["region"] = known.groupby("issuer").region.agg(unique)
    stats["multi_days"] = known.groupby(["issuer", "day"]).size().ge(2).groupby(level=0).sum()
    stats["same_market"] = known.groupby(["issuer", "market"]).code.nunique().ge(2).groupby(level=0).any()
    by_code = known.groupby(["issuer", "code"]).dur.median()
    stats["duration_range"] = by_code.groupby(level=0).max() - by_code.groupby(level=0).min()
    for label in ["issuer", "profile", "profile_0.5", "confirmed_order_guarantee"]:
        stats["sync_" + label] = nearest[nearest["age_" + label] == 0].groupby("issuer").size().reindex(
            stats.index, fill_value=0)
    stats = stats.sort_values("sync_issuer", ascending=False, kind="stable")
    stats[["active", "days", "bond_days", "multi_days", "markets"]] = stats[
        ["active", "days", "bond_days", "multi_days", "markets"]].fillna(0).astype(int)
    write(stats.reset_index(), folder, "issuer_structure")
    return x, nearest, stats, summary
