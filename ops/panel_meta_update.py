#!/usr/bin/env python3
"""30.12: автообновление датасета sewerted/usdc-panel-meta перед месячным
переобучением. Раньше список месяцев/свежих дней (months/extra_days)
правился руками — 4.12 его забыли, и 1.01 панель собралась бы по 3.12
(декабрь почти целиком мимо учебника).

Правила:
  - months (и months5y, его читает panel_downloader первым): от первого
    месяца датасета до последнего ЗАВЕРШЁННОГО месяца, для которого
    реально лежит месячный zip на data.binance.vision;
  - extra_days: все дни после этого месяца до вчера (UTC).
Датасет перевыкладывается только если список дат изменился.
Печатает итог одной строкой; код возврата 0 = ок.
"""
import io
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

DS = "sewerted/usdc-panel-meta"
# проверяем наличие месячного zip по одной монете (быстро, 1 HEAD-запрос)
PROBE = ("https://data.binance.vision/data/futures/um/monthly/klines/"
         "BTCUSDT/30m/BTCUSDT-30m-{}.zip")
META_DS = {"title": "usdc-panel-meta", "id": DS,
           "licenses": [{"name": "CC0-1.0"}]}


def kaggle(*args):
    return subprocess.run([sys.executable, "-m", "kaggle", *args],
                          capture_output=True, text=True)


def next_month(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y + (m == 12):04d}-{m % 12 + 1:02d}"


def month_exists(ym):
    req = urllib.request.Request(PROBE.format(ym), method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status == 200
    except Exception:
        return False


def daterange(a, b):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def load_meta(tmp):
    r = kaggle("datasets", "download", DS, "-p", str(tmp))
    if r.returncode != 0:
        raise RuntimeError("download: " + (r.stderr or r.stdout)[-200:])
    zips = list(Path(tmp).glob("*.zip"))
    if not zips:
        raise RuntimeError("в скачанном нет zip")
    z = zipfile.ZipFile(zips[0])
    name = [n for n in z.namelist() if n.endswith("panel_meta.json")][0]
    return json.loads(z.read(name))


def main():
    today = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)
    # последний завершённый месяц: 1-го числа этот месяц — уже вчерашний
    last_full = today.replace(day=1) - timedelta(days=1)
    last_full_ym = f"{last_full:%Y-%m}"

    with tempfile.TemporaryDirectory() as td:
        meta = load_meta(Path(td))
    old_months = list(meta.get("months") or [])
    old_extra = list(meta.get("extra_days") or [])
    if not old_months:
        raise RuntimeError("в panel_meta.json нет months")

    new_months = list(old_months)
    while new_months[-1] < last_full_ym:
        nm = next_month(new_months[-1])
        if nm <= last_full_ym and month_exists(nm):
            new_months.append(nm)
        else:
            break

    # дни после последнего месячного: с 1-го числа след. месяца по вчера
    y, m = int(new_months[-1][:4]), int(new_months[-1][5:7])
    extra_start = date(y + (m == 12), m % 12 + 1, 1)
    new_extra = [d.isoformat() for d in daterange(extra_start, yesterday)] \
        if extra_start <= yesterday else []

    if new_months == old_months and new_extra == old_extra:
        print(f"panel-meta актуален: months до {new_months[-1]}, "
              f"extra_days {len(new_extra)} шт.", flush=True)
        return 0

    meta["months"] = new_months
    meta["months5y"] = new_months
    meta["extra_days"] = new_extra
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "panel_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        (tp / "dataset-metadata.json").write_text(
            json.dumps(META_DS), encoding="utf-8")
        msg = (f"auto: months до {new_months[-1]}, "
               f"extra_days {new_extra[0] if new_extra else '-'}"
               f"..{new_extra[-1] if new_extra else '-'} ({len(new_extra)})")
        r = kaggle("datasets", "version", "-p", str(tp), "-m", msg)
        if r.returncode != 0:
            raise RuntimeError("version: " + (r.stderr or r.stdout)[-300:])

    # ждём, пока новая версия датасета станет готовой (panel её уже читает)
    for _ in range(60):
        s = subprocess.run([sys.executable, "-m", "kaggle", "datasets",
                            "status", DS], capture_output=True, text=True)
        loose = (s.stdout or "").strip().lower()
        if loose.endswith("ready") or loose == "ready":
            break
        time.sleep(10)
    else:
        raise RuntimeError("датасет не стал ready за 10 мин")

    print(f"panel-meta обновлён: months {old_months[-1]}->{new_months[-1]}, "
          f"extra_days {len(old_extra)}->{len(new_extra)} "
          f"({new_extra[0] if new_extra else '-'}.."
          f"{new_extra[-1] if new_extra else '-'})", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # наружу — чтобы конвейер увидел и прислал алерт
        print(f"panel_meta_update ОШИБКА: {e}", flush=True)
        sys.exit(1)
