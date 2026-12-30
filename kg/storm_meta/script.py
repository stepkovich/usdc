"""МЕТА-ПОДТВЕРЖДЕНИЕ БУРИ — ПОМЕСЯЧНАЯ СХЕМА ВЛАДЕЛЬЦА.

ИСТОРИЯ РЕШЕНИЯ: предрегистрация 12.10 (мета = второе дерево на исходах
сигналов Бури); 20.10 владелец: «мета учится на своих исходах каждый
месяц, немедленно»; 23.11 помесячная репетиция на Кегле сравнила схему
владельца с квартальной: +206.8 бп против +205.3 (разница в монетку),
порог +10 бп не взят, НО владелец решил: «внедрить именно месяцы — один
худший месяц не зарубит весь следующий квартал». До 01.12.2026 решение
не доехало до кода (чат потерян), ядро осталось квартальным и деплойная
мета не пополнялась между границами кварталов. Фикс 01.12.2026.

МЕХАНИКА (шаг = месяц, walk-forward без подглядывания):
- январь 2020 не торгуется (нет истории); с февраля каждый месяц —
  фолд: Буря обучается на ВСЁМ до месяца, сигналы месяца — её OOS;
- мета включается, когда в её тетради >= 2000 исходов прошлых месяцев;
  до того месяц идёт контролем (все сигналы приняты);
- ДЕПЛОЙНАЯ МЕТА после цикла обучается на ВСЕХ OOS-сигналах ВСЕХ
  месяцев, ВКЛЮЧАЯ последний (исходы известны) — учебник пополняется
  КАЖДЫЙ месяц, а не раз в квартал;
- p сигнала + atr_rel + признаки сигнала; метка = выиграл после 10 бп.

ВЕРДИКТ (предрегистрация 01.12): КАНДИДАТ если на пуле месяцев, где
мета работала: avg(принятые) − avg(все) >= +3 бп, n(принятых) >= 1000,
avg(принятых) > 0. Вердикт оценивает ПОЛЬЗУ замка; деплойная мета
сохраняется всегда (правило 20.10).

ЧЕСТНЫЕ ОГОВОРКИ: Буря каждого фолда не видит свой месяц — утечки нет;
деплойная мета видела последний месяц (это и есть «учиться на свежем»,
её живую пользу мерит судья на днях, которых не было в панели).
"""
import glob, io, json, os, time, zipfile, zlib
import numpy as np, pandas as pd
import lightgbm as lgb

t0 = time.time()
H = 10
GATE = 0.65
COOLDOWN_MS = 10 * 1800_000
FEE = 0.0010
# 30.12: окно меты (мес) — как в симе: мета учится на сигналах
# последних META_WINDOW_M месяцев; 0 = вся история (как было)
META_WINDOW_M = int(os.environ.get("META_WINDOW_M", "3"))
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
    X["zscore"] = ((close - sma) / std).replace([np.inf, -np.inf],
                                                np.nan).astype("float32")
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
# ШАГ = МЕСЯЦ (схема владельца 23.11, решение «внедрить месяцы»):
# каждый месяц — фолд; январь 2020 пропускается (нет истории = не торгуем).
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
    """OOS-сигналы фолда с полным вектором признаков для мета."""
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
            sigs.append({"vec": vec, "base": base, "side": side})
    return sigs

def month_shift(ym, delta):
    """'YYYY-MM' + delta месяцев -> 'YYYY-MM' (окно меты)."""
    t = int(ym[:4]) * 12 + (int(ym[5:7]) - 1) + delta
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


META_MIN = 100   # тетрадь меты: с сотого исхода она выходит на смену
                 # (правило помесячной репетиции 23.11)
hist = []                       # OOS-сигналы прошлых месяцев для мета
report = {"pre_reg": "КАНДИДАТ: пул месяцев, где мета работала: "
                     "avg(принятые)−avg(все) >= +3бп, n>=1000, "
                     "avg(принятых)>0",
          "scheme": "помесячная (владелец 23.11): шаг=месяц, мета на "
                    "исходах всех прошлых месяцев, деплойная — на всех "
                    "включая последний",
          "meta_window_m": META_WINDOW_M,
          "months": {}}
acc_all, all_all, n_acc_pool, acc_pool = [], [], 0, 0.0
for mm in months:
    trd = data[data["month"] < mm]
    ted = data[data["month"] == mm]
    if len(ted) < 20000 or len(trd) < 200_000:
        continue                # январь 2020: истории нет — не торгуем
    m = lgb.LGBMClassifier(**PARAMS)
    trd_ok = trd.dropna(subset=["y"])
    m.fit(trd_ok[FEATS], trd_ok["y"], categorical_feature=["sym_id"])
    d = ted.assign(p=m.predict_proba(ted[FEATS])[:, 1])
    sigs = collect(d)
    for s_ in sigs:
        s_["month"] = mm
    allbp = [s["base"] for s in sigs]
    if len(hist) < META_MIN:
        acc = list(range(len(sigs)))       # тетрадь пуста: контроль
        meta_note = "контроль (без мета)"
        in_pool = False
    else:
        # 30.12 МЕТА-ОКНО (как в симе): только последние META_WINDOW_M
        # месяцев тетради; окно пустое -> вся история
        hwin = hist
        if META_WINDOW_M > 0:
            cutm = month_shift(mm, -META_WINDOW_M)
            hwin = [h for h in hist if h["month"] >= cutm]
            if not hwin:
                hwin = hist
        hm = pd.DataFrame([h["vec"] for h in hwin], columns=MFEATS)
        hy = np.array([1.0 if h["base"] > 0 else 0.0 for h in hwin])
        meta = lgb.LGBMClassifier(**META_PARAMS)
        meta.fit(hm, hy)
        Xf = pd.DataFrame([s["vec"] for s in sigs], columns=MFEATS)
        pw = meta.predict_proba(Xf)[:, 1]
        acc = [i for i in range(len(sigs)) if pw[i] >= 0.5]
        meta_note = (f"мета на {len(hwin)} сигн. (окно {META_WINDOW_M}м), "
                     f"принята доля {len(acc)/max(1,len(sigs))*100:.0f}%")
        in_pool = True
    accbp = [sigs[i]["base"] for i in acc]
    f_avg_all = float(np.mean(allbp)) * 1e4 if allbp else float("nan")
    f_avg_acc = float(np.mean(accbp)) * 1e4 if accbp else float("nan")
    wr = float(np.mean([1.0 if b > 0 else 0.0 for b in accbp]) * 100) \
        if accbp else float("nan")
    report["months"][mm] = {
        "n_all": len(sigs), "n_acc": len(acc),
        "avg_all_bp": round(f_avg_all, 2),
        "avg_acc_bp": round(f_avg_acc, 2), "wr_acc": round(wr, 1),
        "note": meta_note}
    print(f"месяц {mm}: все {len(sigs)} ({f_avg_all:+.1f}бп) | "
          f"принято {len(acc)} ({f_avg_acc:+.1f}бп, WR {wr:.0f}%) | "
          f"{meta_note} | {time.time()-t0:.0f}с", flush=True)
    if in_pool:
        acc_all.extend(accbp)
        all_all.extend(allbp)
        n_acc_pool += len(acc)
        acc_pool += sum(accbp)
    hist.extend(sigs)

if acc_all:
    a_acc = float(np.mean(acc_all)) * 1e4
    a_all = float(np.mean(all_all)) * 1e4
    cand = bool(n_acc_pool >= 1000 and a_acc - a_all >= 3.0 and a_acc > 0)
    report["verdict"] = {"pool": "месяцы, где мета работала",
                         "n_acc": n_acc_pool,
                         "avg_acc_bp": round(a_acc, 2),
                         "avg_all_bp": round(a_all, 2),
                         "delta_bp": round(a_acc - a_all, 2),
                         "candidate": cand}
    print(f"ИТОГ (месяцы с мета): принятые {a_acc:+.2f}бп против всех "
          f"{a_all:+.2f}бп (Δ{a_acc-a_all:+.2f}), n={n_acc_pool} -> "
          f"{'КАНДИДАТ' if cand else 'НЕТ'}", flush=True)
# ДЕПЛОЙНАЯ МЕТА (схема владельца, решение 23.11 «внедрить месяцы»):
# обучается на ВСЕХ OOS-сигналах ВСЕХ месяцев, ВКЛЮЧАЯ последний
# (на 01.12: февраль 2020 — ноябрь 2026). До фикса сохранялась модель,
# обученная ДО последнего среза, — учебник не пополнялся новыми
# месяцами и файл выходил байт-в-байт прежним. walk-forward вердикт
# выше НЕ изменён: там мета по-прежнему не видит свой месяц.
try:
    # 30.12 МЕТА-ОКНО: деплойная мета — последние META_WINDOW_M месяцев
    # панели (для следующего месяца: [M_next-окно .. M_next-1])
    hwin = hist
    cutm = None
    if META_WINDOW_M > 0:
        # отсечка от последнего месяца, где фолд реально был (hist),
        # а не от months[-1]: 1-го числа в данных уже есть кусочек
        # нового месяца, его фолд пропущен (< 20000 строк) — иначе окно
        # молча съехало бы на месяц
        last_m = hist[-1]["month"] if hist else months[-1]
        cutm = month_shift(last_m, -(META_WINDOW_M - 1))
        hwin = [h for h in hist if h["month"] >= cutm]
        if not hwin:
            hwin = hist
    hm = pd.DataFrame([h["vec"] for h in hwin], columns=MFEATS)
    hy = np.array([1.0 if h["base"] > 0 else 0.0 for h in hwin])
    meta_deploy = lgb.LGBMClassifier(**META_PARAMS)
    meta_deploy.fit(hm, hy)
    meta_deploy.booster_.save_model("/kaggle/working/meta.txt")
    report["deploy_meta"] = {"signals": len(hwin),
                             "window_m": META_WINDOW_M,
                             "cutoff": cutm if META_WINDOW_M > 0 else "вся история",
                             "scheme": "окно последних месяцев"}
    print(f"meta.txt сохранён: обучена на {len(hwin)} сигналах, окно "
          f"{META_WINDOW_M} мес (с {cutm if META_WINDOW_M > 0 else 'вся история'})",
          flush=True)
except Exception as e:
    print(f"мета не сохранена: {e}", flush=True)
json.dump(report, open("/kaggle/working/report.json", "w"), indent=1,
          ensure_ascii=False)
print("МЕТА-ПОДТВЕРЖДЕНИЕ ЗАВЕРШЕНО", flush=True)
