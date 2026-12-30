#!/bin/bash
# МЕСЯЧНОЕ ПЕРЕОБУЧЕНИЕ НА СЕРВЕРЕ (крон 1-го числа 07:00 UTC):
# кагл -> экзамен -> деплой моделей в бот -> рестарт -> синк репо.
# 30.11 вернул файл В РЕПОЗИТОРИЙ (жил только на сервере и протух) и
# перенёс фиксы monthly_retrain.sh: таймаут кернела = ОШИБКА (раньше
# забирались артефакты ПРОШЛОЙ версии — старый verdict=True ставил
# старую модель как «новую»), свежесть паспорта по trained_at,
# окна 40/150/540 мин, flock, scp-алерт.
ROOT="${USDC_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
REAL="${USDC_REAL_DIR:-/root/usdc-real}"  # боевой том на сервере

exec 9>/tmp/retrain_server.lock
flock -n 9 || { echo "уже идёт"; exit 0; }
set -e
cd "$ROOT"
source "$ROOT/.tg_env" 2>/dev/null || true
# ключ Кегля из .env (один источник ключей на сервере)
if [ -f "$ROOT/.env" ]; then set -a; source "$ROOT/.env"; set +a; fi
notify() { curl -s -o /dev/null -m 20 -X POST "https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage" \
  -d chat_id="${TELEGRAM_CHAT_ID}" -d parse_mode=HTML --data-urlencode "text=$1"; }
TODAY=$(date -u +%F)

notify "🧠 МЕСЯЧНОЕ ПЕРЕОБУЧЕНИЕ (сервер): старт"

wait_kernel() {
  local slug="$1" mins="$2" S="" i
  for i in $(seq 1 "$mins"); do
    sleep 60
    S=$(python3 -m kaggle kernels status "$slug" 2>&1) || true
    echo "$i: $S"
    echo "$S" | grep -q COMPLETE && return 0
    echo "$S" | grep -qE "ERROR|CANCEL" && return 1
  done
  return 2
}

# --- 0. Список дат панели (30.12: автоматом; раньше правился руками и 4.12
# застрял на 3-м числе — 1.01 панель собралась бы без всего декабря) ---
python3 "$ROOT/ops/panel_meta_update.py" \
  || notify "⚠️ Конвейер: panel-meta не обновился — панель может быть по старым датам"

# --- 1. Панель (30.12: окно 40->90 мин — 1.12 шла 30 мин, запас был 10) ---
(cd kg/panel_downloader && python3 -m kaggle kernels push -p . >/dev/null 2>&1) \
  || { notify "❌ Конвейер: panel не запустился — СТОП"; exit 1; }
wait_kernel sewerted/usdc-panel-downloader 90 \
  || { notify "❌ Конвейер: panel упал или таймаут 90 мин — СТОП"; exit 1; }

# --- 2. Буря (реальный прогон ~107 мин — окно 150) ---
(cd kg/ml5h_wide && python3 -m kaggle kernels push -p . >/dev/null 2>&1) \
  || { notify "❌ Конвейер: Буря не запустилась — СТОП"; exit 1; }
wait_kernel sewerted/usdc-ml5h-wide 150 \
  || { notify "❌ Конвейер: Буря упала или таймаут 150 мин — СТОП, деплоя не будет"; exit 1; }

# --- 3. Экзамен + свежесть ---
rm -rf /tmp/wide_out && mkdir -p /tmp/wide_out
python3 -m kaggle kernels output sewerted/usdc-ml5h-wide -p /tmp/wide_out >/dev/null 2>&1
if [ ! -f /tmp/wide_out/ml5h_meta.json ]; then
  notify "❌ Конвейер: паспорт модели не получен — СТОП"; exit 1
fi
TA=$(python3 -c "import json;print(str(json.load(open('/tmp/wide_out/ml5h_meta.json')).get('trained_at',''))[:10])" 2>/dev/null || echo "")
if [ "$TA" != "$TODAY" ]; then
  notify "❌ Конвейер: артефакты НЕ сегодняшние (trained_at=$TA, ждём $TODAY) — СТОП, не деплою"
  exit 1
fi
VERDICT=$(python3 -c "import json; print(json.load(open('/tmp/wide_out/report.json')).get('verdict', False))" 2>/dev/null || echo False)
if [ "$VERDICT" = "True" ] && [ -f /tmp/wide_out/ml5h.txt ]; then
  cp /tmp/wide_out/ml5h.txt /tmp/wide_out/ml5h_meta.json "$REAL/data/models/"
  [ -f /tmp/wide_out/calibration.json ] && cp /tmp/wide_out/calibration.json "$REAL/data/models/"
  # (г) git-архив всеми файлами — иначе декабрьский коммит собрал бы «франкенштейна»
  cp /tmp/wide_out/ml5h.txt /tmp/wide_out/ml5h_meta.json "$ROOT/models/"
  [ -f /tmp/wide_out/calibration.json ] && cp /tmp/wide_out/calibration.json "$ROOT/models/"
  docker restart unified-real >/dev/null 2>&1 || notify "⚠️ рестарт unified-real не удался"
  notify "🧠✅ Буря сдала — новая модель на сервере"
else
  notify "🧠⚠️ Буря НЕ сдала — остаётся текущая"
fi

# --- 4. Мета (прогон до ~8 ч — окно 540) ---
notify "🧠 Мета: старт переобучения"
(cd kg/storm_meta && python3 -m kaggle kernels push -p . >/dev/null 2>&1) \
  || { notify "⚠️ Мета: не запустилось — работает предыдущая"; exit 1; }
wait_kernel sewerted/usdc-storm-meta 540 \
  || { notify "⚠️ Мета упала или таймаут 9 ч — работает предыдущая, деплой отменён"; exit 1; }
rm -rf /tmp/meta_cyc && mkdir -p /tmp/meta_cyc
python3 -m kaggle kernels output sewerted/usdc-storm-meta -p /tmp/meta_cyc >/dev/null 2>&1
if [ -f /tmp/meta_cyc/meta.txt ]; then
  cp /tmp/meta_cyc/meta.txt "$REAL/data/models/meta.txt"
  cp /tmp/meta_cyc/meta.txt "$ROOT/models/meta.txt"
  # отчёт кёрнела (вердикт/фолды) в архив
  [ -f /tmp/meta_cyc/report.json ] && cp /tmp/meta_cyc/report.json "$ROOT/models/meta_report.json"
  docker restart unified-real >/dev/null 2>&1 || notify "⚠️ рестарт unified-real не удался"
  notify "🧠✅ Мета переучена — бот и судья синхронны"
else
  notify "⚠️ Мета: файл не получен — работает предыдущая"
fi

# --- 5. СИНК В РЕПО ---
git add models/ && git -c user.name=iek -c user.email=iek@local \
  commit -q -m "модели $(date -u +%F) (серверный конвейер)" || true
git push -q origin main && notify "📦 Модели синкнуты в репозитарий" \
  || notify "⚠️ Синк моделей в репо не прошёл"
notify "🏁 МЕСЯЧНЫЙ ЦИКЛ ЗАВЕРШЁН"
