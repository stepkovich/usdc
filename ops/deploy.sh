#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/ops/vps.env" 2>/dev/null
VPS="${VPS_SSH:-root@159.65.133.26}"   # адрес сервера: ops/vps.env
# ДЕПЛОЙ кода (дискобезопасный): коммит -> сервер -> GitHub -> пересборка.
# Порядок важен: на VPS 8.7ГБ, два образа сразу не помещаются —
# сначала down+снос старого образа, потом сборка нового.
set -e
cd "$ROOT"
git add -A
git -c user.name=iek -c user.email=iek@local commit -m "deploy $(date -u +%FT%TZ)" || echo "нечего коммитить"
git bundle create /tmp/usdc_deploy.bundle main
scp -q /tmp/usdc_deploy.bundle $VPS:/tmp/
ssh $VPS 'cd ~/usdc && git pull -q /tmp/usdc_deploy.bundle main && git push -q origin main; # модели в каждом коммите — история растёт на ~5МБ/деплой, жмём сразу
git reflog expire --expire=now --all >/dev/null 2>&1; git gc --prune=now --quiet >/dev/null 2>&1; for d in ~/usdc/kg/*/; do n=$(basename "$d"); mkdir -p ~/kg/$n; cp -f "$d"script.py "$d"kernel-metadata.json ~/kg/$n/ 2>/dev/null; done; docker compose down && docker image prune -af >/dev/null 2>&1; docker compose up -d --build && docker image prune -af >/dev/null 2>&1; df -h / | tail -1'
ssh $VPS 'docker builder prune -af >/dev/null 2>&1' || true
rm -f /tmp/usdc_deploy.bundle
echo "задеплоено (дискобезопасно)"
