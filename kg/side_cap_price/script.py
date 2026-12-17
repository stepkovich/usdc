"""ПОТОЛОК СТОРОНЫ: СКОЛЬКО СТОИТ (предрегистрация 17.12, слово владельца «считай»).

Не «победить базу», а ЗАМЕРИТЬ ЦЕНУ: сколько заработка срезает ограничение
«не больше N позиций в одну сторону» против полного стола, и что спасает в
худшие дни. Та же боевая симуляция, что во вспышке-тормоз: 8 кварталов
walk-forward, 10 слотов, мейкер-вход с наполнением, стоп −15%, издержки
2+5+5бп, cooldown 10 баров. Руча отличается только потолком на сторону:

  no_cap — как сейчас (без ограничения);
  cap7   — не больше 7 лонгов И 7 шортов одновременно;
  cap5   — не больше 5 лонгов И 5 шортов;
  cap3   — не больше 3 лонгов И 3 шортов.

ПОКАЗАТЕЛИ ПО КАЖДОЙ РУКЕ:
  sum_pct      — суммарный % за всю историю (на 18 млн строк);
  worst_day    — худший день по деньгам (чем меньше падает, тем лучше);
  pos_days     — доля торговых дней в плюс;
  sizzledays   — дни, где рука в минусе ХУЖЕ чем no_cap на >20% (сколько
                 потолка «сгорел» на хороших днях);
  savedays     — дни, где рука в минусе ЛУЧШЕ чем no_cap на >20% (сколько
                 потолок спас от пролива).

ДЕРЕВО: если cap5 отрезает от суммы ≤5% И |worst_day| не хуже no_cap —
«дешёвый», в бой (5/5). cap3 при той же защите, но срезая больше —
«дорогой». Это наблюдение, не жёсткий вердикт: решения принимает владелец.
"""
import glob, json, time, zipfile, io, zlib, datetime, heapq
import numpy as np, pandas as pd, lightgbm as lgb

t0 = time.time()
H = 10
GATE = 0.65
COOLDOWN_MS = 10 * 1800_000
SLIP, TAKER_FEE, MAKER_FEE = 0.0005, 0.0005, 0.0002
SLOTS = 10
PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=5,
              subsample=0.8, colsample_bytree=0.8, random_state=42,
              n_jobs=4, verbosity=-1, class_weight="balanced")

zips = glob.glob("/kaggle/input/**/panel.zip", recursive=True)
if not zips:
    json.dump({"error": "panel.zip not found"},
              open("/kaggle/working/report.json", "w"), indent=1)
    raise SystemExit(0)
zf = zipfile.ZipFile(zips[0])
members = [n for n in zf.namelist() if n.endswith("_30m.csv")]
print("монет:", len(members), flush=True)
btc_pre = pd.read_csv(io.BytesIO(zf.read("BTCUSDT_30m.csv")),
                      usecols=["open_time", "close"])
btc_pre["open_time"] = btc_pre["open_time"].astype(np.int64)
btc_pre.index = pd.to_datetime(btc_pre["open_time"], unit="ms")
btc = btc_pre["close"].astype("float32")

def make_feats(df, btc_close, sym):
    close = df["close"]; high, low = df["high"], df["low"]
    rets = close.pct_change()
    X = pd.DataFrame(index=df.index)
    for h in (1, 4, 10, 20):
        X[f"ret_{h}"] = close.pct_change(h).astype("float32")
    tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    X["atr_pct"] = (tr.rolling(14).mean() / close).astype("float32")
    X["std_20"] = rets.rolling(20).std().astype("float32")
    X["vol_ratio"] = (df["volume"] / df["volume"].rolling(20).mean()
                      .replace(0, np.nan)).astype("float32")
    tb = df["taker_buy_base"] / df["volume"].replace(0, np.nan)
    X["taker_buy"] = tb.rolling(20, min_periods=10).mean().astype("float32")
    rng = (high - low).replace(0, np.nan)
    X["clv"] = ((close - low) / rng - 0.5).rolling(20, min_periods=10) \
        .mean().astype("float32")
    sma = close.rolling(200, min_periods=50).mean()
    std = close.rolling(200, min_periods=50).std()
    X["zscore"] = ((close - sma) / std).replace([np.inf, -np.inf], np.nan) \
        .astype("float32")
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    X["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))) \
        .astype("float32")
    X["skew"] = rets.rolling(20, min_periods=10).skew().astype("float32")
    sma50, sma20 = close.rolling(50).mean(), close.rolling(20).mean()
    X["sma_cross"] = ((close > sma50).astype("float32")
                      - (close > sma20).astype("float32"))
    if sym != "BTCUSDT" and btc_close is not None:
        b = btc_close.reindex(df.index).ffill()
        X["btc_ret_10"] = b.pct_change(10).astype("float32")
        X["btc_ret_20"] = b.pct_change(20).astype("float32")
        bret = b.pct_change()
        X["btc_corr"] = rets.rolling(50, min_periods=20).corr(bret) \
            .astype("float32")
        X["rel_ret_20"] = (rets.rolling(20).sum()
                           - bret.rolling(20).sum()).astype("float32")
        X["rel_ret_60"] = (rets.rolling(60).sum()
                           - bret.rolling(60).sum()).astype("float32")
        cov = rets.rolling(480).cov(bret); var = bret.rolling(480).var()
        X["beta_20"] = (cov / var.replace(0, np.nan)).astype("float32")
        X["corr_20"] = rets.rolling(480, min_periods=100).corr(bret) \
            .astype("float32")
    X["h4_momentum"] = close.pct_change(48).astype("float32")
    X["hour"] = df.index.hour.astype("float32")
    X["dow"] = df.index.dayofweek.astype("float32")
    X["sym_id"] = np.uint16(zlib.crc32(sym.encode()) & 0xFFFF)
    return X, tr

frames = []
for i, name in enumerate(members, 1):
    sym = name.replace("_30m.csv", "")
    df = pd.read_csv(io.BytesIO(zf.read(name)),
                     usecols=["open_time", "high", "low", "close",
                              "volume", "quote_volume", "taker_buy_base"])
    for c in df.columns:
        if c != "open_time":
            df[c] = df[c].astype("float32")
    df["open_time"] = df["open_time"].astype(np.int64)
    df.index = pd.to_datetime(df["open_time"], unit="ms")
    X, tr = make_feats(df, btc, sym)
    close = df["close"].values
    atr = (tr.rolling(14).mean() / close).values.astype("float64")
    fut = np.full(len(df), np.nan, dtype="float32")
    fut[:-H] = close[H:]
    fwd = (fut / close - 1).astype("float64")
    thr = 0.5 * np.nan_to_num(atr, nan=np.nan)
    y = np.where(np.isnan(fwd) | np.isnan(thr), np.nan,
                 np.where(fwd > thr, 1.0,
                          np.where(fwd < -thr, 0.0, np.nan)))
    X["y"] = y.astype("float32")
    X["close"] = close
    X["low"] = df["low"].values
    X["high"] = df["high"].values
    X["ot"] = df["open_time"].values.astype(np.int64)
    X["sym_id"] = X["sym_id"].astype("uint16")
    X = X.replace([np.inf, -np.inf], np.nan)
    frames.append(X.dropna(subset=["y"]))
    if i % 150 == 0:
        print(f"{i}/{len(members)} | {time.time()-t0:.0f}с", flush=True)

data = pd.concat(frames, ignore_index=True)
del frames
q = pd.PeriodIndex(pd.to_datetime(data["ot"], unit="ms"), freq="Q")
data["quarter"] = q.astype(str)
quarters = sorted(data["quarter"].unique())
idx = np.linspace(0, len(quarters) - 1, 8).round().astype(int)
test_q = [quarters[i] for i in idx]
FEATS = ["ret_1", "ret_4", "ret_10", "ret_20", "h4_momentum",
         "atr_pct", "std_20", "skew", "vol_ratio", "taker_buy", "clv",
         "zscore", "rsi", "sma_cross", "btc_ret_10", "btc_ret_20",
         "btc_corr", "rel_ret_20", "rel_ret_60", "beta_20", "corr_20",
         "hour", "dow", "sym_id"]
print(f"строк {len(data)}, тест {test_q} | {time.time()-t0:.0f}с",
      flush=True)

def events_for_fold(d):
    ev = []
    pools = {int(fi): gg.sort_values("ot") for fi, gg in d.groupby("sym_id")}
    for side in (1, -1):
        sel = d[(d["p"] > GATE) if side == 1 else (d["p"] < 1 - GATE)] \
            .sort_values(["sym_id", "ot"])
        last = {}
        for row in sel.itertuples():
            if row.ot - last.get(row.sym_id, -10**18) < COOLDOWN_MS:
                continue
            last[row.sym_id] = row.ot
            pool = pools.get(int(row.sym_id))
            if pool is None:
                continue
            ots = pool["ot"].values
            j = int(np.searchsorted(ots, row.ot))
            if j >= len(ots) or ots[j] != row.ot or j + H >= len(pool) \
                    or j + 1 >= len(pool):
                continue
            exit_close = pool["close"].values[j + H]
            if np.isnan(exit_close):
                continue
            c = row.close
            seg_lo = pool["low"].values[j + 1: j + 1 + H]
            seg_hi = pool["high"].values[j + 1: j + 1 + H]
            filled = (seg_lo[0] <= c) if side == 1 else (seg_hi[0] >= c)
            if side == 1:
                hit_idx = np.where(seg_lo <= c * 0.85)[0]
            else:
                hit_idx = np.where(seg_hi >= c * 1.15)[0]
            if len(hit_idx):
                k = int(hit_idx[0])
                exit_px = c * 0.85 * (1 - SLIP) if side == 1 \
                    else c * 1.15 * (1 + SLIP)
                exit_ms = int(ots[j + 1 + k])
            else:
                k = H
                exit_px = exit_close * (1 - side * SLIP)
                exit_ms = int(ots[j + H])
            pnl = (exit_px / c - 1 - MAKER_FEE - TAKER_FEE - SLIP) \
                if side == 1 else \
                ((c - exit_px) / c - MAKER_FEE - TAKER_FEE - SLIP)
            day = str(datetime.datetime.fromtimestamp(
                row.ot / 1000, datetime.timezone.utc).date())
            ev.append((int(row.ot), day, side, float(pnl), exit_ms,
                       bool(filled)))
    ev.sort(key=lambda x: x[0])
    return ev

def sim2(ev, cap):
    open_exit = []            # (exit_ms, side)
    day_pnl = {}
    long_now = 0
    short_now = 0
    total = 0.0
    n = 0
    for ot, day, side, pnl, exit_ms, filled in ev:
        while open_exit and open_exit[0][0] <= ot:
            _, eside = heapq.heappop(open_exit)
            if eside == 1:
                long_now -= 1
            else:
                short_now -= 1
        if not filled:
            continue
        if len(open_exit) >= SLOTS:
            continue
        if cap > 0:
            if side == 1 and long_now >= cap:
                continue
            if side == -1 and short_now >= cap:
                continue
        heapq.heappush(open_exit, (exit_ms, side))
        if side == 1:
            long_now += 1
        else:
            short_now += 1
        total += pnl
        n += 1
        day_pnl[day] = day_pnl.get(day, 0.0) + pnl
    return {"n": n, "total": total, "day_pnl": day_pnl}

ARMS = {"no_cap": 0, "cap7": 7, "cap5": 5, "cap3": 3}
acc = {a: {"n": 0, "total": 0.0, "day_pnl": {}} for a in ARMS}
for kk, qq in enumerate(test_q):
    trd = data[data["quarter"] < qq]
    ted = data[data["quarter"] == qq]
    if len(ted) < 5000 or len(trd) < 200_000:
        continue
    m = lgb.LGBMClassifier(**PARAMS)
    m.fit(trd[FEATS], trd["y"], categorical_feature=["sym_id"])
    d = ted.assign(p=m.predict_proba(ted[FEATS])[:, 1])
    ev = events_for_fold(d)
    for a, cap in ARMS.items():
        r = sim2(ev, cap)
        s = acc[a]
        s["n"] += r["n"]
        s["total"] += r["total"]
        for dday, p in r["day_pnl"].items():
            s["day_pnl"][dday] = s["day_pnl"].get(dday, 0.0) + p
    print(f"фолд {qq}: no_cap n={acc['no_cap']['n']} "
          f"sum={acc['no_cap']['total']*100:.1f}% | {time.time()-t0:.0f}с",
          flush=True)

report = {"note": "цена потолка стороны (наблюдение), решение — владельца",
          "arms": {}}
nc_days = acc["no_cap"]["day_pnl"]
for a in ARMS:
    s = acc[a]
    days = s["day_pnl"]
    worst = min(days.values()) if days else 0.0
    npos = sum(1 for v in days.values() if v > 0)
    tot_days = len(days)
    # дни, где рука хуже no_cap на >20% (сгорел хороший день)
    sizzled = 0
    saved = 0
    for dday, v in days.items():
        ref = nc_days.get(dday, 0.0)
        if ref > 0 and v < ref * 0.8:
            sizzled += 1
        if ref < 0 and v > ref * 0.8:
            saved += 1
    report["arms"][a] = {
        "n": s["n"],
        "sum_pct": round(s["total"] * 100, 1),
        "worst_day_pct": round(worst * 100, 1),
        "pos_days": npos,
        "total_days": tot_days,
        "worse_days": sizzled,
        "better_days": saved}
nc = report["arms"]["no_cap"]
for a in ("cap7", "cap5", "cap3"):
    r = report["arms"][a]
    r["delta_vs_nocap_pct"] = round(r["sum_pct"] - nc["sum_pct"], 1)
json.dump(report, open("/kaggle/working/report.json", "w"), indent=1,
          ensure_ascii=False)
print("=== ЦЕНА ПОТОЛКА ===", flush=True)
for a in ARMS:
    r = report["arms"][a]
    delta = (f"Δ от no_cap: {r.get('delta_vs_nocap_pct', 0.0):+.1f}%"
             if a != "no_cap" else " (опорная)")
    print(f"{a:<8} n={r['n']:6d} сумма={r['sum_pct']:9.1f}% "
          f"худ.день={r['worst_day_pct']:8.1f}% "
          f"плюс-дней {r['pos_days']}/{r['total_days']}  {delta}",
          flush=True)
print("SIDE-CAP-DONE", flush=True)
