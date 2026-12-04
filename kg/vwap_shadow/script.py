"""ТЕНЬ VWAP: ДВЕ МОДЕЛИ НА СВЕЖИХ ДНЯХ (предрегистрация 04.12, «го подтверждение»).

ВОПРОС: подтвердится ли преимущество признака vwap_dev на днях, которые
НИ ОДНА из моделей не видела никогда (1-3 декабря, конец окна —
переменная окружения SHADOW_END).

МЕТОД: обе руки обучаются ФИНАЛЬНЫМИ моделями на всём до 00:00 UTC
1 декабря (как боевая Буря учится 1-го числа), затем гуляют по барам
1 декабря..SHADOW_END: gate 0.65/0.35, cooldown 10 баров, мейкер-наполнение,
стоп −15%, издержки 2+5+5бп — боевая модель исхода, пулы свечей полные.

ВОРОТА ПОДТВЕРЖДЕНИЯ (до прогона):
  CONFIRMED     — n(vdev) >= 80 И avg(vdev) − avg(base) >= +0.03 пп
  REFUTED       — n(vdev) >= 80 И разница <= −0.03 пп
  INCONCLUSIVE  — иначе (мало дней/мало сделок); окончательное слово —
                  за повторами тени к 15–20 декабря.
Смена боя (движок+модель+мета+судья разом) — только при CONFIRMED и
только словом владельца; при INCONCLUSIVE на финальной точке — статус-кво.
Ничего не деплоится на этом прогоне.
"""
import glob, json, time, zipfile, io, zlib, os, sys, datetime
import numpy as np, pandas as pd, lightgbm as lgb

t0 = time.time()
def _blackbox(*exc):  # падение -> текст в report.json, иначе логи не достать
    try:
        import traceback
        json.dump({"error": "".join(traceback.format_exception(*exc))},
                  open("/kaggle/working/report.json", "w"), indent=1)
    except Exception:
        pass
    os._exit(0)
sys.excepthook = _blackbox
H = 10
GATE = 0.65
COOLDOWN_MS = 10 * 1800_000
SLIP, TAKER_FEE, MAKER_FEE = 0.0005, 0.0005, 0.0002
PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=5,
              subsample=0.8, colsample_bytree=0.8, random_state=42,
              n_jobs=4, verbosity=-1, class_weight="balanced")
def MS(s):
    y, m, d = map(int, s.split("-"))
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc)
               .timestamp() * 1000)
CUTOFF = MS("2026-12-01")
END = MS(os.environ.get("SHADOW_END", "2026-12-04"))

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
    tp = (high + low + close) / 3
    day = df.index.normalize()
    cum_pv = (tp * df["volume"]).groupby(day.values).cumsum()
    cum_v = df["volume"].groupby(day.values).cumsum()
    vwap = cum_pv / cum_v.replace(0, np.nan)
    X["vwap_dev"] = (close / vwap - 1).astype("float32")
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
    X["fwd"] = fwd.astype("float32")
    X["close"] = close
    X["low"] = df["low"].values
    X["high"] = df["high"].values
    X["ot"] = df["open_time"].values.astype(np.int64)
    X = X.replace([np.inf, -np.inf], np.nan)
    frames.append(X.dropna(subset=[c for c in X.columns
                                   if c not in ("fwd", "close", "low",
                                                "high")]))
    if i % 150 == 0:
        print(f"{i}/{len(members)} | {time.time()-t0:.0f}с", flush=True)

data = pd.concat(frames, ignore_index=True)
del frames
FEATS = ["ret_1", "ret_4", "ret_10", "ret_20", "h4_momentum",
         "atr_pct", "std_20", "skew", "vol_ratio", "taker_buy", "clv",
         "zscore", "rsi", "sma_cross", "btc_ret_10", "btc_ret_20",
         "btc_corr", "rel_ret_20", "rel_ret_60", "beta_20", "corr_20",
         "hour", "dow", "sym_id"]
ARMS = {"base": FEATS, "vdev": FEATS + ["vwap_dev"]}
train = data[data["ot"] < CUTOFF]
ev = data[(data["ot"] >= CUTOFF) & (data["ot"] < END)]
print(f"строк всего {len(data)}, обучение {len(train)}, "
      f"окно тени {len(ev)} | {time.time()-t0:.0f}с", flush=True)
if len(ev) < 10000:  # панель не догружена свежими днями — не фантазируем
    json.dump({"error": f"окно тени пустое ({len(ev)} строк): панель не "
                       "обновлена под SHADOW_END; обновить датасет extra_days "
                       "и пересобрать панель"},
              open("/kaggle/working/report.json", "w"), indent=1)
    raise SystemExit(0)

def collect(d, pools):
    rows = []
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
            if not filled:
                continue
            hit = (seg_lo.min() <= c * 0.85) if side == 1 \
                else (seg_hi.max() >= c * 1.15)
            exit_px = (c * 0.85 * (1 - SLIP)) if (hit and side == 1) else (
                (c * 1.15 * (1 + SLIP)) if (hit and side == -1)
                else exit_close * (1 - side * SLIP))
            pnl = (exit_px / c - 1 - MAKER_FEE - TAKER_FEE - SLIP) \
                if side == 1 else \
                ((c - exit_px) / c - MAKER_FEE - TAKER_FEE - SLIP)
            rows.append({"pnl": pnl, "side": side, "ot": row.ot,
                         "sym": row.sym_id})
    return pd.DataFrame(rows)

pools = {int(fi): gg.sort_values("ot") for fi, gg in data.groupby("sym_id")}
report = {"pre_reg": "CONFIRMED: n_vdev>=80 и Δ>=+0.03пп; REFUTED: Δ<=-0.03пп; "
                     "иначе INCONCLUSIVE",
          "cutoff": "2026-12-01", "end": os.environ.get(
              "SHADOW_END", "2026-12-04"), "arms": {}}
keysets = {}
for arm, feats in ARMS.items():
    m = lgb.LGBMClassifier(**PARAMS)
    m.fit(train[feats], train["y"], categorical_feature=["sym_id"])
    d = ev.assign(p=m.predict_proba(ev[feats])[:, 1])
    T = collect(d, pools)
    T["day"] = pd.to_datetime(T["ot"], unit="ms").dt.strftime("%m-%d")
    by_day = {k: {"n": int(len(g)), "avg_pct": round(
        float(g["pnl"].mean() * 100), 3)}
        for k, g in T.groupby("day")}
    report["arms"][arm] = {
        "n": int(len(T)),
        "avg_pct": round(float(T["pnl"].mean() * 100), 4) if len(T) else None,
        "wr": round(float((T["pnl"] > 0).mean() * 100), 1) if len(T) else None,
        "longs": int((T["side"] == 1).sum()) if len(T) else 0,
        "shorts": int((T["side"] == -1).sum()) if len(T) else 0,
        "by_day": by_day}
    keysets[arm] = set(zip(T["sym"], T["ot"], T["side"])) if len(T) else set()
    print(f"рука {arm}: {len(T)} сделок avg "
          f"{report['arms'][arm]['avg_pct']}% | {time.time()-t0:.0f}с",
          flush=True)

b, v = report["arms"]["base"], report["arms"]["vdev"]
diff = (v["avg_pct"] or 0) - (b["avg_pct"] or 0)
only_v = keysets["vdev"] - keysets["base"]
only_b = keysets["base"] - keysets["vdev"]
overlap = keysets["base"] & keysets["vdev"]
if (v["n"] or 0) >= 80 and diff >= 0.03:
    verdict = "CONFIRMED"
elif (v["n"] or 0) >= 80 and diff <= -0.03:
    verdict = "REFUTED"
else:
    verdict = "INCONCLUSIVE"
report["verdict"] = {"status": verdict, "diff_pp": round(diff, 4),
                     "n_vdev": v["n"], "n_base": b["n"],
                     "overlap": len(overlap), "only_vdev": len(only_v),
                     "only_base": len(only_b)}
json.dump(report, open("/kaggle/working/report.json", "w"), indent=1,
          ensure_ascii=False)
print("ВЕРДИКТ ТЕНИ:", verdict, f"(Δ{diff:+.4f}пп, "
      f"совпало {len(overlap)}, только-vdev {len(only_v)}, "
      f"только-base {len(only_b)})", flush=True)
