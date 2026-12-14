"""Offline R00B input checks and private evidence tables. Requires pandas and numpy."""
import csv
import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(df, folder, name):
    path = (folder / (name + ".csv")).resolve()
    if Path(__file__).resolve().parents[3] in path.parents:
        raise ValueError("Private outputs must stay outside the checkout")
    df.to_csv(path, index=False, encoding="utf-8-sig")


def trades(archive, cache):
    manifest = pd.read_csv(cache / "daily_sha256.csv").set_index("date")
    frames = {}
    with ZipFile(archive) as z:
        for entry in z.infolist():
            if not entry.filename.lower().endswith(".csv"):
                continue
            day, = re.findall(r"\d{4}-\d\d-\d\d", entry.filename)
            if day in frames or hashlib.sha256(z.read(entry)).hexdigest() != manifest.at[day, "sha256"]:
                raise ValueError("Input version mismatch")
            with z.open(entry) as f:
                data = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=range(22))
            if len(data) != manifest.at[day, "rows"]:
                raise ValueError("Row count mismatch")
            frames[day] = data.assign(day=day, line=np.arange(len(data)) + 2)
    if set(frames) != set(manifest.index):
        raise ValueError("Date mismatch")
    df = pd.concat([frames[d] for d in sorted(frames)], ignore_index=True)
    df = df.rename(columns={"债券代码": "code", "所属交易市场": "market", "债券类型": "kind",
                            "主体评级": "rating", "省份": "region", "中债估值": "original"})
    df["plain"] = df["剩余期限"].str.fullmatch(r"\d+(?:\.\d+)?[YD]")
    df["y"] = pd.to_numeric(df["成交价"], errors="coerce")
    df["dur"] = pd.to_numeric(df["估值修正久期（中债）"], errors="coerce")
    df["maturity"] = pd.to_datetime(df["到期日"], errors="coerce", format="mixed")
    df["ix"] = pd.factorize(df.day, sort=True)[0]
    return df


def norm(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def valid_id(code):
    alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    if len(code) != 18 or not all(c in alphabet for c in code):
        return False
    s = sum(alphabet.index(c) * pow(3, i, 31) for i, c in enumerate(code[:17]))
    return (s + alphabet.index(code[-1])) % 31 == 0


def unique(series):
    vals = set(series) - {"", "-", "--", "未知", "0"}
    return next(iter(vals)) if len(vals) == 1 else ""


def mapping(folder, cache, database):
    src = pd.read_csv(folder / "sources.csv", dtype=str, keep_default_na=False)
    old = pd.read_csv(cache / "issuer_map_review.csv", dtype=str, keep_default_na=False)
    old = old.set_index("债券代码")["状态"]
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        bonds = {k: (json.loads(v), t) for k, v, t in db.execute(
            "select bond_code,payload,checked_at from bond_master")}
        firms = {k: json.loads(v) for k, v in db.execute("select issuer_id,payload from issuer_master")}
    evidence = []
    for code, (v, t) in bonds.items():
        evidence.append(dict(code=code, source="DM", family="DM", snapshot_label=t,
                             name=v["发行人全称"], credit=v["原始统一社会信用代码"] or ""))
    src = pd.concat([src, pd.DataFrame(evidence)], ignore_index=True).fillna("")
    src["standard"] = src.name.map(norm)
    write(src, folder, "source_evidence")
    term = src.term.str.strip()
    src["option_profile"] = np.select(
        [term.str.contains(r"\+"), term.str.fullmatch(r"\d+(\.\d+)?")],
        ["split", "simple"], default="")
    src["perpetual"] = src.perpetual.where(src.perpetual.isin(["是", "否"]), "")
    src["guarantee"] = src.guarantee.map(norm)
    groups = src.groupby("code")
    m = groups[["credit", "standard", "perpetual", "guarantee", "option_profile"]].agg(unique)
    m["families"] = groups.family.nunique()
    m["files"] = groups.source.nunique()
    m["names"] = groups.standard.nunique()
    m = m.reindex(old.index).fillna("").rename_axis("code")
    m["old"] = old
    verified = set()
    for k, (v, _) in bonds.items():
        cid = v["原始统一社会信用代码"] or ""
        if (valid_id(cid) and v["债券代码"] == k and cid == v["发行人唯一ID"] and cid in firms
                and firms[cid]["发行人唯一ID"] == cid
                and norm(v["发行人全称"]) == norm(firms[cid]["发行人全称"])):
            verified.add(k)
    m["link_ok"] = m.index.isin(verified)
    conflicts = pd.to_numeric(m.names, errors="coerce").gt(1)
    m["grade"] = np.select([conflicts, m.link_ok, m.standard.eq(""), m.families.eq(1)],
                           ["D", "A", "E", "C"], default="B")
    m["reason"] = np.select([conflicts, m.grade.eq("E"), m.grade.eq("C")],
                            ["标准化全称不一致，待核更名或口径差", "完整代码未连接", "仅一个来源系列"], default="")
    m["issuer"] = m.standard.where(m.grade.isin(["A", "B", "C"]), "")
    # No automatic propagation of IDs from an A bond to another code.
    m["payment"] = ""
    m["guarantee_verified"] = ""
    basic = [*read(cache / "dbasic.json"), *read(cache / "obasic.json")]
    if (folder / "extra_basic.json").exists():
        basic += read(folder / "extra_basic.json")
    for r in basic:
        c = r["security_id"]
        if c in m.index:
            m.loc[c, "payment"] = r.get("payment_order") or ""
            if r.get("guarantor_name"):
                m.loc[c, "guarantee_verified"] = norm(r["guarantor_name"])
    write(m.reset_index(), folder, "issuer_grades")
    review = m[m.old.isin(["conflict", "unmatched"]) | m.grade.isin(["D", "E"])]
    write(review.reset_index().merge(src, how="left", on="code", suffixes=("", "_source")),
          folder, "exceptions")
    return m
