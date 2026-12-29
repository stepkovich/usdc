#!/bin/bash
# СУДЬЯ НА СЕРВЕРЕ (крон 11:00 UTC): вчерашний день -> модель -> исходы.
# 30.11 вернул файл В РЕПОЗИТОРИЙ (жил только на сервере и протух):
# та же механика docker-run + JUDGE_ROOT, плюс фикс daily_judge.sh —
# при краше судьи в ТГ уходит алерт с хвостом лога, а не вчерашняя сводка;
# сводка шлётся только если перезаписана ЭТИМ запуском.
ROOT="${USDC_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
REAL="${USDC_REAL_DIR:-/root/usdc-real}"  # боевой том на сервере

exec 9>/tmp/judge.lock
# ротация лога: держим последний 1 МБ (30.11 — был 42 МБ)
if [ -f "$ROOT/ops/judge/cron.log" ] && [ "$(stat -c%s "$ROOT/ops/judge/cron.log")" -gt 1048576 ]; then
  tail -c 1048576 "$ROOT/ops/judge/cron.log" > "$ROOT/ops/judge/cron.log.tmp" \
    && mv "$ROOT/ops/judge/cron.log.tmp" "$ROOT/ops/judge/cron.log"
fi
flock -n 9 || { echo "уже идёт"; exit 0; }
STAMP=$(date +%s)
set -a; source "$ROOT/.tg_env" 2>/dev/null; set +a
# 29.12: образ берём у РАБОТАЮЩЕГО контейнера (после деплоя тег не
# :latest, а свой — старый :latest удалён → судья падал «Unable to find
# image usdc-unified:latest» и сводка не приходила)
IMG=$(docker inspect -f '{{.Config.Image}}' unified-real 2>/dev/null)
[ -n "$IMG" ] || IMG=usdc-unified:latest
docker run --rm \
  -v "$ROOT:/repo" -w /repo \
  -v "$REAL/data/models:/repo/models:ro" \
  -v "$REAL/data:/app/data" \
  -e JUDGE_ROOT=/repo \
  -e TELEGRAM_TOKEN -e TELEGRAM_CHAT_ID \
  --entrypoint python3 "$IMG" /repo/ops/daily_judge.py \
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
if [ -f "$REAL/data/signals/retrain_needed" ]; then
  curl -s -o /dev/null -m 20 -X POST "https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage" \
    -d chat_id="${TELEGRAM_CHAT_ID}" -d parse_mode=HTML \
    --data-urlencode "text=🧠⚠️ Флаг переобучения активен (30 сделок в минусе) — решение за владельцем"
fi
