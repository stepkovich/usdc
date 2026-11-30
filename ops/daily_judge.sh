#!/bin/bash
# Дневной теневой судья Бури: вчера -> модель -> исходы -> сводка.
# Cron 06:50 по локальному времени (дневные пакеты биржи уже Published).
# Фикс 30.11: упавший судья больше не молчит и не пересылает вчерашнюю
# сводку как сегодняшнюю; путь проекта из USDC_ROOT или рядом со скриптом.
ROOT="${USDC_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
exec 9>/tmp/daily_judge.lock
flock -n 9 || { echo "уже идёт"; exit 0; }
cd "$ROOT" || { bash "$ROOT/ops/tg_notify.sh" "🛑 Судья: нет папки проекта $ROOT"; exit 1; }
STAMP=$(date +%s)
python3 ops/daily_judge.py >> ops/judge/cron.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  TAIL=$(tail -c 600 ops/judge/cron.log 2>/dev/null | tr '\n' ' ')
  bash ops/tg_notify.sh "🛑 <b>Судья упал</b> (код $RC). Последние строки лога:
<pre>${TAIL}</pre>"
  exit $RC
fi
# сводка годна, только если файл перезаписан ЭТИМ запуском
if [ -f ops/judge/summary.txt ] && [ "$(date +%s -r ops/judge/summary.txt)" -ge "$STAMP" ]; then
  SUM=$(cat ops/judge/summary.txt)
  [ -n "$SUM" ] && bash ops/tg_notify.sh "$SUM"
else
  bash ops/tg_notify.sh "🛑 <b>Судья отработал без сводки</b> — новых решённых сигналов нет либо запись не обновилась."
fi
