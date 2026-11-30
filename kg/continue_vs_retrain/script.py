"""ЭКСПЕРИМЕНТ ВЛАДЕЛЬЦА (30.11, предрегистрация ДО запуска).

Вопрос: зачем каждый месяц пересчитывать Бурю на всей истории,
если можно «только новый месяц»? Три руки на ОДНИХ невиданных
месяцах, экзамен 1:1 с ml5h_wide (признаки/метка/порог/издержки/
кулдаун/стоп — без подглядывания):

  A (статус-кво)  — свежий пересчёт на ВСЕЙ истории до конца месяца M,
  B (продолжение) — модель прошлого месяца + дописать месяц M поверх
                    (LightGBM init_model, старый опыт сохраняется),
  C (идея)        — свежая модель ТОЛЬКО на месяце M (с нуля).

Границы (обе проверяются, вывод только при согласии):
  граница-1: руки учатся до 30.09 включительно -> торгуют октябрь,
  граница-2: руки учатся до 31.10 включительно -> торгуют ноябрь.
  Для B прошлой моделью служит честная «предыдущая»: fresh-модель,
  обученная на истории до конца ПРЕДЫДУЩЕГО месяца (в реальном
  цикле предыдущая модель тоже обучалась на всей истории).

ПРЕДРЕГИСТРАЦИЯ критериев (до прогона):
  B = КАНДИДАТ на смену цикла, если avg_B >= avg_A - 3 бп в ОБОИХ
      границах (не хуже значимо; если B лучше A в обеих — тем более).
  C = принимается, только если avg_C >= avg_A в ОБОИХ границах.
  Иначе — статус-кво (пересчёт на всей истории) остаётся.
Дополнительно пишется время обучения каждой руки (аргумент скорости).
"""
import glob, json, time, zipfile, io, zlib, datetime
import numpy as np, pandas as pd, lightgbm as lgb

t0 = time.time()
H = 10
GATE = 0.65
COOLDOWN_MS = 10 * 1800_000
SLIP, TAKER_FEE, MAKER_FEE = 0.0005, 0.0005, 0.0002
PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=5,
              subsample=0.8, colsample_bytree=0.8, random_state=42,
              n_jobs=4, verbosity=-1, class_weight="balanced")
FEATS = ["ret_1", "ret_4", "ret_10", "ret_20", "h4_momentum",
         "atr_pct", "std_20", "skew", "vol_ratio", "taker_buy", "clv",
         "zscore", "rsi", "sma_cross", "btc_ret_10", "btc_ret_20",
         "btc_corr", "rel_ret_20", "rel_ret_60", "beta_20", "corr_20",
         "hour", "dow", "sym_id"]

MS = lambda s: int(datetime.datetime(2026, *map(int, s.split("-")),
                                     tzinfo=datetime.timezone.utc)
                   .timestamp() * 1000)
SEP_B, OCT_B, NOV_B = MS("2026-09-01"), MS("2026-10-01"), MS("2026-11-01")
END = MS("2026-12-01")

zips = glob.glob("/kaggle/input/**/panel.zip", recursive=True)
if not zips:
    json.dump({"verdict": "ERROR", "error": "panel.zip not found"},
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
    # 1:1 с живым ml5h/features.py (паритет боевых признаков)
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
ot = data["ot"].values
m_train = {
    "до_31.08": ot < SEP_B,
    "до_30.09": ot < OCT_B,
    "до_31.10": ot < NOV_B,
    "только_сент": (ot >= SEP_B) & (ot < OCT_B),
    "только_окт": (ot >= OCT_B) & (ot < NOV_B),
}
print(f"строк {len(data)}: " + ", ".join(f"{k}={int(v.sum())}"
      for k, v in m_train.items()) + f" | {time.time()-t0:.0f}с", flush=True)

def collect(d):
    # экзамен 1:1 с ml5h_wide.collect
    pools = {int(fi): gg.sort_values("ot") for fi, gg in d.groupby("sym_id")}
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
            hit = (seg_lo.min() <= c * 0.85) if side == 1 \
                else (seg_hi.max() >= c * 1.15)
            exit_px = (c * 0.85 * (1 - SLIP)) if (hit and side == 1) else (
                (c * 1.15 * (1 + SLIP)) if (hit and side == -1)
                else exit_close * (1 - side * SLIP))
            if side == 1:
                pnl = exit_px / c - 1 - MAKER_FEE - TAKER_FEE - SLIP
            else:
                pnl = (c - exit_px) / c - MAKER_FEE - TAKER_FEE - SLIP
            if not filled:
                continue
            rows.append({"pnl": pnl, "side": side})
    return pd.DataFrame(rows)

def null_pct(te, n_real, seeds=50):
    rng = np.random.default_rng(7)
    sub = te[["fwd"]].dropna()
    if n_real < 20 or len(sub) < n_real:
        return None
    out = []
    for _ in range(seeds):
        s = sub.sample(n=n_real, random_state=rng.integers(1 << 30))
        out.append((s["fwd"].values.astype("float64")
                    - 2 * TAKER_FEE).mean() * 100)
    return out

def train_fresh(mask, tag):
    tt = time.time()
    m = lgb.LGBMClassifier(**PARAMS)
    d = data[mask]
    m.fit(d[FEATS], d["y"], categorical_feature=["sym_id"])
    print(f"обучена {tag}: {int(mask.sum())} строк, {time.time()-tt:.0f}с",
          flush=True)
    return m, time.time() - tt

def eval_model(m, test_mask, test_tag):
    d = data[test_mask].assign(p=m.predict_proba(
        data.loc[test_mask, FEATS])[:, 1])
    T = collect(d)
    nl = null_pct(data[test_mask], len(T))
    nl_p = (float(np.mean(np.array(nl) < T["pnl"].mean() * 100) * 100)
            if (nl and len(T)) else None)
    out = {"тест": test_tag, "сделок": int(len(T)),
           "avg_bp": round(float(T["pnl"].mean() * 100), 2) if len(T) else None,
           "win": round(float((T["pnl"] > 0).mean() * 100), 1) if len(T) else None,
           "стопы": round(float((T["pnl"] < -0.14).mean() * 100), 1) if len(T) else None,
           "нуль_перс": round(nl_p, 1) if nl_p is not None else None,
           "лонги_bp": round(float(T[T["side"] == 1]["pnl"].mean() * 100), 2) if len(T) else None,
           "шорты_bp": round(float(T[T["side"] == -1]["pnl"].mean() * 100), 2) if len(T) else None}
    print(f"  {test_tag}: {out}", flush=True)
    return out

results = []
# --- граница-1: учимся до 30.09, торгуем октябрь ---
print("=== ГРАНИЦА-1: октябрь (невиданный) ===", flush=True)
mA_aug, tA_aug = train_fresh(m_train["до_31.08"], "M_prev(до 31.08)")
mA_sep, tA_sep = train_fresh(m_train["до_30.09"], "A1(до 30.09)")
mC_sep, tC_sep = train_fresh(m_train["только_сент"], "C1(только сент)")
tt = time.time()
mB1 = lgb.LGBMClassifier(**PARAMS)
mB1.fit(data[m_train["только_сент"]][FEATS],
        data[m_train["только_сент"]]["y"],
        categorical_feature=["sym_id"], init_model=mA_aug.booster_)
tB1 = time.time() - tt
print(f"обучена B1(продолжение на сент): {tB1:.0f}с", flush=True)
r = {"граница": "сент->окт",
     "A_пересчёт": eval_model(mA_sep, (ot >= OCT_B) & (ot < NOV_B), "октябрь"),
     "B_продолжение": eval_model(mB1, (ot >= OCT_B) & (ot < NOV_B), "октябрь"),
     "C_только_месяц": eval_model(mC_sep, (ot >= OCT_B) & (ot < NOV_B), "октябрь"),
     "время_с_A_пересчёт_с": round(tA_sep), "время_с_B_продолжение_с": round(tB1)}
results.append(r)

# --- граница-2: учимся до 31.10, торгуем ноябрь ---
print("=== ГРАНИЦА-2: ноябрь (невиданный) ===", flush=True)
mA_oct, tA_oct = train_fresh(m_train["до_31.10"], "A2(до 31.10)")
mC_oct, tC_oct = train_fresh(m_train["только_окт"], "C2(только окт)")
tt = time.time()
mB2 = lgb.LGBMClassifier(**PARAMS)
mB2.fit(data[m_train["только_окт"]][FEATS],
        data[m_train["только_окт"]]["y"],
        categorical_feature=["sym_id"], init_model=mA_aug.booster_)
tB2 = time.time() - tt
print(f"обучена B2(продолжение на окт): {tB2:.0f}с", flush=True)
r = {"граница": "окт->ноя",
     "A_пересчёт": eval_model(mA_oct, (ot >= NOV_B) & (ot < END), "ноябрь"),
     "B_продолжение": eval_model(mB2, (ot >= NOV_B) & (ot < END), "ноябрь"),
     "C_только_месяц": eval_model(mC_oct, (ot >= NOV_B) & (ot < END), "ноябрь"),
     "время_с_A_пересчёт_с": round(tA_oct), "время_с_B_продолжение_с": round(tB2)}
results.append(r)

# --- вердикт по предрегистрации ---
def avg(r, arm):
    v = r.get(arm, {}).get("avg_bp")
    return v if v is not None else -10**9
ok_b = all(avg(r, "B_продолжение") >= avg(r, "A_пересчёт") - 3 for r in results)
ok_c = all(avg(r, "C_только_месяц") >= avg(r, "A_пересчёт") for r in results)
verdict = ("B_ПРОДОЛЖЕНИЕ_КАНДИДАТ" if ok_b else
           "C_ПРИНЯТА" if ok_c else "СТАТУС_КВО_ОСТАЁТСЯ")
print("ВЕРДИКТ:", verdict, flush=True)
json.dump({"verdict": verdict, "критерий_B": "avg_B >= avg_A - 3бп в обеих",
           "критерий_C": "avg_C >= avg_A в обеих", "результаты": results,
           "запуск_utc": datetime.datetime.now(
               datetime.timezone.utc).isoformat()},
          open("/kaggle/working/report.json", "w"), indent=1, ensure_ascii=False)
