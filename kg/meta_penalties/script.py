"""ШТРАФЫ ДЛЯ МЕТЫ: ПЯТЬ РУК В ОДНОМ КОРЫТЕ (предрегистрация 01.12.2026,
слово владельца «го, запускай сегодня»).

ИДЕЯ ВЛАДЕЛЬЦА (01.12): «а что если в обучении меты внести штрафы?»
Сейчас для меты все ошибки равноценны: промах на сигнале −15% и на
сигнале +0.1% — одинаково «неверный ответ». Четыре штрафа = четыре
способа сказать мете, КАКИЕ ошибки дорогие:

  loss  — вес записи растёт с размером ПОТЕРИ (1 + |минус|/10бп):
          промах на глубоком минусе в разы больнее промаха на мелочи;
  miss  — вес записи растёт с размером УПУЩЕННОЙ прибыли
          (1 + плюс/10бп): завернуть богатыря дороже, чем мелочь;
  age   — вес записи падает со возрастом (половина веса за 12 мес):
          недавнему рынку верим больше, старью — меньше;
  swamp — «победа» только заметный плюс (>+30бп), «поражение» только
          заметный минус (<−30бп), болото между — не учится вовсе.

БАЗА — нынешняя помесячная мета без штрафов (прогон 01.12 дал
Δ+0.87бп): она же точка отсчёта, на тех же сигналах, в том же цикле.

МЕХАНИКА: шаг = месяц (схема владельца 23.11), Буря каждого месяца
обучена на всём ДО месяца, сигналы месяца — её OOS; мета каждой руки
обучена на прошлых месяцах со СВОИМ штрафом; месяц, где тетрадь руки
пустее 100 записей, — контроль для всех рук.

ПРЕДРЕГИСТРАЦИЯ ВЕРДИКТА (до прогона): рука = КАНДИДАТ, если на пуле
месяцев, где её мета работала: avg(принятые) − avg(все) >= +3бп И
n(принятых) >= 1000 И avg(принятых) > 0. Руки независимы; отчёт
публикуется ПОЛНОСТЬЮ по всем пяти; докрутка упавших рук запрещена
(соблазн сорока взглядов). Кандидат идёт на свежие дни судьи.

ДЕПЛОЙНЫЕ МОДЕЛИ: все пять сохраняются (meta_<рука>.txt) — выбор в бой
только словом владельца.
"""
import glob, json, time, zipfile, io, zlib, os, sys, traceback
import numpy as np, pandas as pd, lightgbm as lgb

# ЧЁРНЫЙ ЯЩИК (отладка 01.12): если скрипт упадёт, traceback уйдёт в
# report.json и ядро завершится «успешно» — иначе логи упавшего прогона
# через API не достать.
def _blackbox(*exc):
    try:
        json.dump({"crash": "".join(traceback.format_exception(*exc))},
                  open("/kaggle/working/report.json", "w"))
    except Exception:
        pass
    os._exit(0)
sys.excepthook = _blackbox

t0 = time.time()
H = 10
GATE = 0.65
COOLDOWN_MS = 10 * 1800_000
FEE = 0.0010
META_MIN = 100
ARMS = ["base", "loss", "miss", "age", "swamp"]
META_PARAMS = dict(n_estimators=120, learning_rate=0.05, max_depth=3,
                   num_leaves=7, subsample=0.8, colsample_bytree=0.8,
                   random_state=42, n_jobs=4, verbosity=-1)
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

def make_feats(df, btc_close, symbol):
    close = df["close"]; high, low = df["high"], df["low"]
    rets = close.pct_change()
    out = pd.DataFrame(index=df.index)
    for h in (1, 4, 10, 20):
        out[f"ret_{h}"] = close.pct_change(h).astype("float32")
    tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    out["atr_pct"] = (tr.rolling(14).mean() / close).astype("float32")
    out["std_20"] = rets.rolling(20).std().astype("float32")
    out["vol_ratio"] = (df["volume"] / df["volume"].rolling(20).mean()
                        .replace(0, np.nan)).astype("float32")
    tb = df["taker_buy_base"] / df["volume"].replace(0, np.nan)
    out["taker_buy"] = tb.rolling(20, min_periods=10).mean().astype("float32")
    rng = (high - low).replace(0, np.nan)
    out["clv"] = ((close - low) / rng - 0.5).rolling(20, min_periods=10) \
        .mean().astype("float32")
    sma = close.rolling(200, min_periods=50).mean()
    std = close.rolling(200, min_periods=50).std()
    out["zscore"] = ((close - sma) / std).replace([np.inf, -np.inf], np.nan) \
        .astype("float32")
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))) \
        .astype("float32")
    out["skew"] = rets.rolling(20, min_periods=10).skew().astype("float32")
    sma50, sma20 = close.rolling(50).mean(), close.rolling(20).mean()
    out["sma_cross"] = ((close > sma50).astype("float32")
                        - (close > sma20).astype("float32"))
    if btc_close is not None and symbol != "BTCUSDT":
        b = btc_close.reindex(df.index).ffill()
        out["btc_ret_10"] = b.pct_change(10).astype("float32")
        out["btc_ret_20"] = b.pct_change(20).astype("float32")
        bret = b.pct_change()
        out["btc_corr"] = rets.rolling(50, min_periods=20).corr(bret) \
            .astype("float32")
        out["rel_ret_20"] = (rets.rolling(20).sum()
                             - bret.rolling(20).sum()).astype("float32")
        out["rel_ret_60"] = (rets.rolling(60).sum()
                             - bret.rolling(60).sum()).astype("float32")
        cov = rets.rolling(480).cov(bret); var = bret.rolling(480).var()
        out["beta_20"] = (cov / var.replace(0, np.nan)).astype("float32")
        out["corr_20"] = rets.rolling(480, min_periods=100).corr(bret) \
            .astype("float32")
    out["h4_momentum"] = close.pct_change(48).astype("float32")
    ts = pd.to_datetime(df["open_time"], unit="ms")
    out["hour"] = ts.dt.hour.astype("float32")
    out["dow"] = ts.dt.dayofweek.astype("float32")
    out["sym_id"] = np.uint16(zlib.crc32(symbol.encode()) & 0xFFFF)
    return out, tr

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
    atr_rel = (tr.rolling(14).mean() / close).values.astype("float64")
    fut = np.full(len(df), np.nan, dtype="float64")
    fut[:-H] = close[H:]
    fwd = fut / close - 1
    thr = 0.5 * np.nan_to_num(atr_rel, nan=np.nan)
    X["y"] = np.where(np.isnan(fwd) | np.isnan(thr), np.nan,
                      np.where(fwd > thr, 1.0,
                               np.where(fwd < -thr, 0.0, np.nan)))
    X["fwd"] = fwd.astype("float32")
    X["atr_rel"] = atr_rel.astype("float32")
    X["close"] = close
    X["ot"] = df["open_time"].values.astype(np.int64)
    X = X.replace([np.inf, -np.inf], np.nan)
    frames.append(X.dropna(subset=["atr_pct"]))
    if i % 100 == 0:
        print(f"{i}/{len(members)} | {time.time()-t0:.0f}с", flush=True)

data = pd.concat(frames, ignore_index=True)
del frames
mo = pd.PeriodIndex(pd.to_datetime(data["ot"], unit="ms"), freq="M")
data["month"] = mo.astype(str)
months = sorted(data["month"].unique())
FEATS = ["ret_1", "ret_4", "ret_10", "ret_20", "h4_momentum",
         "atr_pct", "std_20", "skew", "vol_ratio", "taker_buy", "clv",
         "zscore", "rsi", "sma_cross", "btc_ret_10", "btc_ret_20",
         "btc_corr", "rel_ret_20", "rel_ret_60", "beta_20", "corr_20",
         "hour", "dow", "sym_id"]
MFEATS = FEATS + ["p_sig", "atr_rel"]
print(f"строк {len(data)}, месяцы {months[0]}..{months[-1]} "
      f"({len(months)}) | {time.time()-t0:.0f}с", flush=True)

def collect(d):
    """OOS-сигналы месяца с полным вектором признаков для меты."""
    pools = {int(fi): gg.sort_values("ot") for fi, gg in d.groupby("sym_id")}
    sigs = []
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
            if j >= len(ots) or ots[j] != row.ot or j + H >= len(ots):
                continue
            base = side * float(row.fwd) - FEE
            vec = [float(getattr(row, f)) for f in FEATS]
            vec.append(float(row.p))
            vec.append(float(row.atr_rel))
            sigs.append({"vec": vec, "base": base, "month": row.month})
    return sigs

def mon_num(s):
    y, m = int(s[:4]), int(s[5:7])
    return y * 12 + m - 1

def arm_fit_data(arm, hist, fold_month):
    """X, y, w руки: её штраф в весах/ярлыках учебника."""
    X = pd.DataFrame([h["vec"] for h in hist], columns=MFEATS)
    bp = np.array([h["base"] for h in hist]) * 1e4
    fm = mon_num(fold_month)
    age = np.array([fm - mon_num(h["month"]) for h in hist], dtype=float)
    if arm == "base":
        y = (bp > 0).astype(float); w = np.ones(len(bp))
    elif arm == "loss":
        y = (bp > 0).astype(float); w = 1.0 + np.maximum(0.0, -bp) / 10.0
    elif arm == "miss":
        y = (bp > 0).astype(float); w = 1.0 + np.maximum(0.0, bp) / 10.0
    elif arm == "age":
        y = (bp > 0).astype(float); w = 0.5 ** (age / 12.0)
    else:                                   # swamp: болото не учится
        keep = np.abs(bp) > 30.0
        X = X[keep.values if hasattr(keep, "values") else keep]
        y = (bp[keep] > 0).astype(float)
        w = np.ones(int(keep.sum()))
    return X, y, w

hist = []
pool = {a: {"acc": [], "all": []} for a in ARMS}
months_log = {}
for mm in months:
    trd = data[data["month"] < mm]
    ted = data[data["month"] == mm]
    if len(ted) < 20000 or len(trd) < 200_000:
        continue
    m = lgb.LGBMClassifier(**PARAMS)
    trd_ok = trd.dropna(subset=["y"])
    m.fit(trd_ok[FEATS], trd_ok["y"], categorical_feature=["sym_id"])
    d = ted.assign(p=m.predict_proba(ted[FEATS])[:, 1])
    sigs = collect(d)
    allbp = [s["base"] for s in sigs]
    line = {"n_all": len(sigs)}
    if len(hist) < META_MIN:
        line["note"] = "контроль (без мета)"
    else:
        Xf = pd.DataFrame([s["vec"] for s in sigs], columns=MFEATS)
        for a in ARMS:
            try:
                hX, hy, hw = arm_fit_data(a, hist, mm)
                if len(hX) < 50:            # болоту не на чем учиться
                    continue
                meta = lgb.LGBMClassifier(**META_PARAMS)
                meta.fit(hX, hy, sample_weight=hw)
                pw = meta.predict_proba(Xf)[:, 1]
                acc = [sigs[i]["base"] for i in range(len(sigs))
                       if pw[i] >= 0.5]
            except Exception as e:
                print(f"  рука {a} пропущена в {mm}: {e}", flush=True)
                continue
            pool[a]["acc"].extend(acc)
            pool[a]["all"].extend(allbp)
            line[a] = {"n_acc": len(acc),
                       "acc_bp": round(float(np.mean(acc)) * 1e4, 1)
                       if acc else None,
                       "share": round(len(acc) / max(1, len(sigs)), 2)}
    months_log[mm] = line
    print(f"месяц {mm}: {json.dumps(line, ensure_ascii=False)} | "
          f"{time.time()-t0:.0f}с", flush=True)
    hist.extend(sigs)

report = {"pre_reg": "рука=кандидат: дельта>=+3бп, n>=1000, avg_acc>0; "
                     "пул = месяцы работы меты; докрутка запрещена",
          "arms": {}, "deploy_models": []}
for a in ARMS:
    acc, allb = pool[a]["acc"], pool[a]["all"]
    if not acc:
        report["arms"][a] = {"error": "нет принятых"}
        continue
    a_acc = float(np.mean(acc)) * 1e4
    a_all = float(np.mean(allb)) * 1e4
    cand = bool(len(acc) >= 1000 and a_acc - a_all >= 3.0 and a_acc > 0)
    report["arms"][a] = {"n_acc": len(acc), "avg_acc_bp": round(a_acc, 2),
                         "avg_all_bp": round(a_all, 2),
                         "delta_bp": round(a_acc - a_all, 2),
                         "candidate": cand}
    print(f"РУКА {a}: принятые {a_acc:+.2f}бп против всех {a_all:+.2f}бп "
          f"(Δ{a_acc-a_all:+.2f}), n={len(acc)} -> "
          f"{'КАНДИДАТ' if cand else 'НЕТ'}", flush=True)
    try:
        hX, hy, hw = arm_fit_data(a, hist, months[-1])
        meta = lgb.LGBMClassifier(**META_PARAMS)
        meta.fit(hX, hy, sample_weight=hw)
        meta.booster_.save_model(f"/kaggle/working/meta_{a}.txt")
        report["deploy_models"].append(f"meta_{a}.txt")
    except Exception as e:
        report["arms"][a]["deploy_error"] = str(e)
json.dump(report, open("/kaggle/working/report.json", "w"), indent=1,
          ensure_ascii=False)
print("ПЯТЬ РУК ЗАВЕРШЕНЫ", flush=True)
