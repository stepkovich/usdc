#!/bin/bash
# МЕСЯЧНОЕ ПЕРЕОБУЧЕНИЕ (1-е число, 10:00 МСК):
# 1) panel_downloader на Кегле качает свечи с зеркала биржи (интернет там)
# 2) ml5h_wide на Кегле GPU: тренировка + экзамен 8 кварталов
#    Сдал -> ml5h.txt деплоится на DO-сервер, бот перезапускается
# 3) storm_meta: мета переучивается на сигналах новой Бури -> на DO
# Владелец 27.10: реал на DigitalOcean, Франция упразднена.
# Фикс 30.11 (владелец «го»): таймаут ожидания кернела = ОШИБКА. Раньше
# скрипт молча ехал дальше и забирал артефакты ПРОШЛОЙ версии кернела —
# старый verdict=True ставил старую модель как «новую». Теперь:
# окно завершено без COMPLETE -> стоп цикла; свежесть паспорта Бури
# проверяется по trained_at = сегодня; путь проекта из USDC_ROOT; замок.
ROOT="${USDC_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
source "$ROOT/ops/vps.env" 2>/dev/null
VPS="${VPS_SSH:-$VPS}"     # адрес сервера: ops/vps.env
REAL="${USDC_REAL_DIR:-/root/usdc-real}"  # боевой том на сервере

exec 9>/tmp/monthly_retrain.lock
flock -n 9 || { echo "уже идёт"; exit 0; }
set -e
cd "$ROOT" || { echo "нет папки проекта $ROOT"; exit 1; }
source ops/tg_env.sh 2>/dev/null || true
notify() { ./ops/tg_notify.sh "$1"; }
TODAY=$(date -u +%F)

notify "🧠 МЕСЯЧНОЕ ПЕРЕОБУЧЕНИЕ: старт (1-го числа)"

# Ждём кернел: 0 = COMPLETE, 1 = ERROR/CANCEL, 2 = таймаут (тоже ошибка!)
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

# --- 1. Панель: свежий месяц качается на Кегле ---
(cd kg/panel_downloader && python3 -m kaggle kernels push -p . >/dev/null 2>&1) \
  || { notify "❌ Месячный цикл: не запустился загрузчик панели на Кегле — СТОП"; exit 1; }
if ! wait_kernel sewerted/usdc-panel-downloader 40; then
  notify "❌ Месячный цикл: загрузчик панели упал или не уложился в 40 мин — СТОП (старые артефакты не трогаю)"
  exit 1
fi

# --- 2. Буря: тренировка + экзамен на Кегле GPU ---
# реальный прогон ~107 мин (6354s в логах 16.11) — окно 150 мин
(cd kg/ml5h_wide && python3 -m kaggle kernels push -p . >/dev/null 2>&1) \
  || { notify "❌ Месячный цикл: не запустилась тренировка Бури — СТОП"; exit 1; }
if ! wait_kernel sewerted/usdc-ml5h-wide 150; then
  notify "❌ Месячный цикл: тренировка Бури упала или не уложилась в 150 мин — СТОП (деплоя не будет)"
  exit 1
fi

# --- 3. Результат экзамена + проверка свежести ---
rm -rf /tmp/wide_out && mkdir -p /tmp/wide_out
python3 -m kaggle kernels output sewerted/usdc-ml5h-wide -p /tmp/wide_out >/dev/null 2>&1
if [ ! -f /tmp/wide_out/ml5h_meta.json ]; then
  notify "❌ Месячный цикл: паспорт модели не получен с Кегля — СТОП"
  exit 1
fi
TA=$(python3 -c "import json;print(str(json.load(open('/tmp/wide_out/ml5h_meta.json')).get('trained_at',''))[:10])" 2>/dev/null || echo "")
if [ "$TA" != "$TODAY" ]; then
  notify "❌ Месячный цикл: артефакты НЕ сегодняшние (trained_at=$TA, ждём $TODAY) — это старая версия кернела, НЕ деплою"
  exit 1
fi
VERDICT=$(python3 -c "import json; print(json.load(open('/tmp/wide_out/report.json')).get('verdict', False))" 2>/dev/null || echo False)
if [ "$VERDICT" = "True" ] && [ -f /tmp/wide_out/ml5h.txt ]; then
  cp /tmp/wide_out/ml5h.txt /tmp/wide_out/ml5h_meta.json "$ROOT/models/"
  scp -q "$ROOT/models/ml5h.txt" "$ROOT/models/ml5h_meta.json" $VPS:$REAL/data/models/ \
    || { notify "❌ Месячный цикл: не смог доставить модель на сервер (scp) — НА СЕРВЕРЕ СТАРАЯ, локально новая. Повторить вручную!"; exit 1; }
  ssh $VPS 'docker restart unified-real' >/dev/null 2>&1
  notify "🧠✅ Буря сдала месячный экзамен — новая модель УЖЕ на сервере"
else
  notify "🧠⚠️ Буря НЕ сдала месячный экзамен — остаётся текущая модель"
fi

# --- 4. Мета: переобучение на сигналах свежей Бури ---
# прогон v10 занимал 7-8 часов — окно 540 мин
(cd kg/storm_meta && python3 -m kaggle kernels push -p . >/dev/null 2>&1) \
  || { notify "⚠️ Мета: не запустилось переобучение — работает предыдущая"; exit 1; }
if ! wait_kernel sewerted/usdc-storm-meta 540; then
  notify "⚠️ Мета: переобучение упало или не уложилось в 9 ч — работает предыдущая (деплой меты отменён)"
  exit 1
fi
rm -rf /tmp/meta_cyc && mkdir -p /tmp/meta_cyc
python3 -m kaggle kernels output sewerted/usdc-storm-meta -p /tmp/meta_cyc >/dev/null 2>&1
if [ -f /tmp/meta_cyc/meta.txt ]; then
  cp /tmp/meta_cyc/meta.txt "$ROOT/models/meta.txt"
  scp -q "$ROOT/models/meta.txt" $VPS:$REAL/data/models/meta.txt \
    || { notify "⚠️ Мета: не смог доставить на сервер — работает предыдущая"; exit 1; }
  ssh $VPS 'docker restart unified-real' >/dev/null 2>&1
  notify "🧠✅ Мета переучена на свежей истории — развезена, бот перезапущен"
else
  notify "⚠️ Мета: файл не получен — работает предыдущая"
fi

# --- 5. СИНК МОДЕЛЕЙ В РЕПО (бой = репо, без ручной памяти) ---
cd "$ROOT"
if git status --porcelain models/ | grep -q .; then
  git add models/
  git -c user.name=iek -c user.email=iek@local \
      commit -q -m "месячное переобучение $(date -u +%F): модели в репо"
  git bundle create /tmp/usdc_models.bundle main
  scp -q /tmp/usdc_models.bundle $VPS:/tmp/
  ssh $VPS 'cd ~/usdc && git pull -q /tmp/usdc_models.bundle main && git push -q origin main; git reflog expire --expire=now --all; git gc --prune=now --quiet; rm -f /tmp/usdc_models.bundle' >/dev/null 2>&1 \
    && notify "📦 Модели синкнуты в репозитарий" \
    || notify "⚠️ Синк моделей в репо не прошёл — повторить вручную"
  rm -f /tmp/usdc_models.bundle
fi

notify "🏁 МЕСЯЧНЫЙ ЦИКЛ ЗАВЕРШЁН"
