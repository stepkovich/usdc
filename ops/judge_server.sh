#!/bin/bash
# СУДЬЯ НА СЕРВЕРЕ (крон 11:00 UTC): вчерашний день -> модель -> исходы.
# 30.11 вернул файл В РЕПОЗИТОРИЙ (жил только на сервере и протух):
# та же механика docker-run + JUDGE_ROOT, плюс фикс daily_judge.sh —
# при краше судьи в ТГ уходит алерт с хвостом лога, а не вчерашняя сводка;
# сводка шлётся только если перезаписана ЭТИМ запуском.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec 9>/tmp/judge.lock
flock -n 9 || { echo "уже идёт"; exit 0; }
STAMP=$(date +%s)
set -a; source "$ROOT/.tg_env" 2>/dev/null; set +a
docker run --rm \
  -v "$ROOT:/repo" -w /repo \
  -v /root/usdc-real/data/models:/repo/models:ro \
  -v /root/usdc-real/data:/app/data \
  -e JUDGE_ROOT=/repo \
  -e TELEGRAM_TOKEN -e TELEGRAM_CHAT_ID \
  --entrypoint python3 usdc-unified /repo/ops/daily_judge.py \
  >> "$ROOT/ops/judge/cron.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  TAIL=$(tail -c 600 "$ROOT/ops/judge/cron.log" 2>/dev/null | tr '\n' ' ')
  curl -s -o /dev/null -m 20 -X POST "https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage" \
    -d chat_id="${TELEGRAM_CHAT_ID}" -d parse_mode=HTML \
    --data-urlencode "text=🛑 <b>Судья упал</b> (код $RC): <pre>${TAIL}</pre>"
  exit $RC
fi
if [ -f "$ROOT/ops/judge/summary.txt" ] && [ "$(date +%s -r "$ROOT/ops/judge/summary.txt")" -ge "$STAMP" ]; then
  SUM=$(cat "$ROOT/ops/judge/summary.txt")
  [ -n "$SUM" ] && curl -s -o /dev/null -m 20 -X POST "https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage" \
    -d chat_id="${TELEGRAM_CHAT_ID}" -d parse_mode=HTML \
    --data-urlencode "text=$SUM"
else
  curl -s -o /dev/null -m 20 -X POST "https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage" \
    -d chat_id="${TELEGRAM_CHAT_ID}" -d parse_mode=HTML \
    --data-urlencode "text=🛑 Судья отработал без свежей сводки — проверить ops/judge/cron.log"
fi
# ФЛАГ ПЕРЕОБУЧЕНИЯ: бот просит пересмотр (30 сделок в минусе)
if [ -f /root/usdc-real/data/signals/retrain_needed ]; then
  curl -s -o /dev/null -m 20 -X POST "https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage" \
    -d chat_id="${TELEGRAM_CHAT_ID}" -d parse_mode=HTML \
    --data-urlencode "text=🧠⚠️ Флаг переобучения активен (30 сделок в минусе) — решение за владельцем"
fi
