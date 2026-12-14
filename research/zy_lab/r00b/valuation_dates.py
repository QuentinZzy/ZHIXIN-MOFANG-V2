"""Calendar-aware diagnostics. Returned dates do not prove publication time."""
from collections import defaultdict
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from offline_inputs import read, write


def number(x):
    try:
        v = Decimal(str(x))
        return v if v.is_finite() and v > 0 else None
    except InvalidOperation:
        return None


def classify(raw, expected, history, types, tol, conflict=False):
    if conflict:
        return "conflict"
    if raw is None:
        return "original_missing"
    if not types:
        return "basis_unknown"
    candidates = [(d, t, history.get((d, t))) for d in expected for t in types]
    hits = [(d, t) for d, t, v in candidates if v is not None and abs(raw - v) * 100 <= tol]
    if len({d for d, _ in hits}) > 1:
        return "multiple"
    if len(expected) != 3 or any(v is None for _, _, v in candidates):
        return "independent_missing"
    if len(hits) > 1 or (len(types) > 1 and not hits):
        return "basis_unknown"
    if not hits:
        return "none"
    return ["today", "prior", "earlier"][expected.index(hits[0][0])]


def dates(df, cache, folder, schedule):
    series = defaultdict(dict)
    for tag in ["prev20", "vdprior", "vd12", "ov", "vd1", "repeat", "lastfri"]:
        for r in read(cache / (tag + ".json")):
            if r["valuation_source"] != "中债":
                raise ValueError("Mixed source")
            key = r["valuation_date"], r["valuation_type"]
            y = number(r["valuation_yield"])
            history = series[r["security_id"]]
            if key in history and history[key] != y:
                raise ValueError("Conflicting vintage")
            history[key] = y

    calendar = pd.read_csv(schedule).set_index("obs_date")
    t = df.groupby(["code", "day"], as_index=False).agg(
        original=("original", "first"), variants=("original", "nunique"),
        plain=("plain", "first"), bases=("plain", "nunique"), rows=("line", "size"),
        y=("y", lambda s: s[s > 0].median() if (s > 0).any() else np.nan))
    t = t.sort_values(["code", "day"])
    t["previous_trade"] = t.groupby(["code", "plain"]).y.shift()
    t["previous_trade_day"] = t.groupby(["code", "plain"]).day.shift()
    t["valuation_original"] = t.original
    t["valuation_asof"] = np.nan
    t["valuation_eod"] = np.nan
    t["result"] = np.where(t.variants.gt(1) | t.bases.gt(1), "conflict",
                           np.where(t.original.map(number).isna(), "original_missing", "independent_missing"))
    indices = t.index[t.code.isin(series)]
    log = []
    for ix in indices:
        r = t.loc[ix]
        raw = number(r.original)
        types = ["到期"] if r.plain else ["到期", "行权"]
        h = series[r.code]
        # Predecessor schedule is a check against holes, not an official valuation calendar.
        col = "interbank_scheduled_open" if r.code.endswith(".IB") else "exchange_scheduled_open"
        prev = calendar.index[calendar[col] & (calendar.index < r.day)].tolist()[::-1]
        test = [r.day] + prev[:2]
        conflicts = r.variants != 1 or r.bases != 1
        for eps in ("0.000001", "0.005", "0.011"):
            tol = Decimal(eps)
            status = classify(raw, test, h, types, tol, conflicts)
            hits = [(day, basis) for (day, basis), v in h.items() if day <= r.day and
                    basis in types and v is not None and raw is not None and abs(raw-v)*100 <= tol]
            log.append([r.code, r.day, r.plain, r.rows, eps, status, len(hits),
                        ",".join(day + "/" + b for day, b in sorted(hits))])
            if eps != "0.000001":
                continue
            t.loc[ix, "result"] = status
            if r.plain and (r.day, "到期") in h:
                t.loc[ix, "valuation_eod"] = float(h[r.day, "到期"])
            if status not in ("today", "prior", "earlier") or len(hits) != 1:
                continue
            hit_day, basis = hits[0]
            eod = h[r.day, basis]
            t.loc[ix, "valuation_eod"] = float(eod)
            t.loc[ix, "candidate_date"] = hit_day
            if pd.isna(r.y):
                continue
            y = Decimal(str(r.y))
            g, shift, rest = (y - raw)*100, (eod - raw)*100, (y - eod)*100
            t.loc[ix, ["gap_bp", "adjustment_bp", "residual_bp", "error_bp"]] = [
                float(z) for z in [g, shift, rest, g - shift - rest]]
            if pd.notna(r.previous_trade):
                t.loc[ix, "trade_change_bp"] = 100 * (r.y - r.previous_trade)
    tests = pd.DataFrame(log, columns=["code", "day", "plain", "rows", "eps", "status",
                                       "hits_all_cached", "matching_dates"])
    write(t, folder, "valuation_dates")
    write(tests, folder, "tolerance")
    detail = df[["code", "day", "line", "original", "y"]].merge(
        t[["code", "day", "result", "candidate_date", "valuation_asof", "valuation_eod"]],
        on=["code", "day"], validate="many_to_one")
    good = detail.candidate_date.notna() & detail.y.gt(0)
    v = pd.to_numeric(detail.original, errors="coerce")
    detail["gap"] = ((detail.y-v)*100).where(good)
    detail["adjustment"] = ((detail.valuation_eod-v)*100).where(good)
    detail["residual"] = ((detail.y-detail.valuation_eod)*100).where(good)
    write(detail, folder, "valuation_records")
    return t, tests, detail


def secondary(t, folder, schedule):
    # Cross-section files have provisional dates. Never fill primary gaps from these.
    sources = pd.read_csv(folder / "sources.csv", dtype=str, keep_default_na=False)
    calendar = pd.read_csv(schedule)
    common = calendar[calendar.exchange_scheduled_open & calendar.interbank_scheduled_open].obs_date.tolist()
    rows = []
    for source, g in sources.groupby("source"):
        if not source.startswith("database") or "-" in source and "副本" not in source:
            continue
        label = g.snapshot_label.iloc[0]
        day = "2026-" + label[:2] + "-" + label[2:]
        if day not in common:
            continue
        g = g.assign(value=pd.to_numeric(g.valuation, errors="coerce"))
        same = g.groupby("code").value.nunique()
        ref = g[g.code.isin(same[same == 1].index) & g.value.gt(0)].drop_duplicates("code").set_index("code").value
        for lag, dt in enumerate(common[common.index(day):common.index(day)+3]):
            panel = t[(t.day == dt) & t.plain & (t.variants == 1)]
            a = pd.to_numeric(panel.original, errors="coerce")
            b = panel.code.map(ref)
            gap = ((a-b)*100).abs().dropna()
            rows.append([day, dt, lag, len(gap), (gap <= 1e-6).sum(), (gap <= .005000001).sum()])
    table = pd.DataFrame(rows, columns=["reference", "day", "lag", "n", "strict", "rounded"])
    write(table, folder, "snapshot_check")
    return table
