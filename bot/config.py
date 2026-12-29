"""Конфигурация единой системы.

  Буря (ML-5ч): все живые USDT-перпетуалы (~515), сигнал каждые 30
  минут; гейт 0.65 берётся из паспорта модели, холд 10 баров, вход/выход
  мейкером. Сайзинг владельца (v3, 02.11): номинал = баланс × 50% пула ×
  плечо 3 × 10% (= 15% баланса), пол = мин-ордер монеты × 1.1; слоты 10
  (полный стол = 50% баланса маржей); дневной кап 4% баланса.
  Двигатель «Стакан» (lob) выключен в бою (LOB_ENABLED=0).

Принципы: биржа — источник правды; Decimal; тик/шаг с биржи; дневной кап.
"""
from __future__ import annotations

import os
from decimal import Decimal
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from binance_common.constants import (
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_DEMO_URL,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL,
)

ROOT = Path(__file__).resolve().parent.parent


class Mode(str, Enum):
    DEMO = "demo"
    TESTNET = "testnet"
    MAINNET = "mainnet"


EXEC_REST_URL = {
    Mode.DEMO: DERIVATIVES_TRADING_USDS_FUTURES_REST_API_DEMO_URL,
    Mode.TESTNET: DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL,
    Mode.MAINNET: DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
}


def load_dotenv(path: Path) -> None:
    """Инлайн-комментарии отрезаются: KEY=val  # пояснение."""
    if not path.exists():
        return
    import re
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            v = re.split(r"\s+#", v.strip(), maxsplit=1)[0].strip()
            os.environ.setdefault(k.strip(), v)


class ML5HConfig(BaseModel):
    enabled: bool = True
    symbols: list[str] = []
    model_path: Path = ROOT / "data" / "models" / "ml5h.txt"   # на томе данных: обновление без пересборки
    meta_path: Path = ROOT / "data" / "models" / "ml5h_meta.json"
    gate: float = 0.55               # запасной гейт, если в паспорте модели нет
    hold_bars: int = 10              # 10 x 30м = 5 часов
    bar_minutes: int = 30
    warmup_bars: int = 1000          # 30м-баров истории на старте
    bar_buffer: int = 1200           # сколько баров держать в памяти на монету
    bar_grace_ms: int = 5000         # ждать после границы бара — честное закрытие
    notional_pct: Decimal = Decimal("0.10")   # доля от ПЛЕЧЕВОЙ ЁМКОСТИ пула (v3 02.11)
    margin_pool_pct: Decimal = Decimal("0.5") # пул = половина баланса
    min_notional_buffer: Decimal = Decimal("1.1")  # пол = биржевой MIN_NOTIONAL × 1.1 (монеты с дорогим мин-лотом пропускаются — решение владельца 02.11)
    max_slots: int = 10             # v3: 10 × маржа 5% баланса = ровно 50% пула
    max_long_slots: int = 0        # потолок лонгов: 0 = без ограничения (как было)
    max_short_slots: int = 0       # потолок шортов: 0 = без ограничения (как было)
    # САЙЗИНГ ПО УВЕРЕННОСТИ (решение владельца 20.12, прогон usdc-sizing-arms-3:
    # 0.65+масштаб = x2827 против x766 у обычного). 0 = выключен (как было);
    # 1 = +1% номинала за каждый шаг 0.01 уверенности (|p-0.5|) ВВЕРХ от
    # порога: p=0.65 -> как раньше, 0.66 -> +2%, 0.67 -> +3%, ... 0.99 -> +35%.
    # Шорт зеркально (уверенность на падение = 1 - p).
    sizing_scale: float = 0.0      # 0 = выключен, 1 = включен
    sizing_max: float = 0.35       # потолок надбавки (не больше +35%)
    entry_ttl_s: int = 60
    exit_ttl_s: int = 90
    leverage: int = 3
    emergency_stop_pct: Decimal = Decimal("0.15")  # аварийный выход (MAE-исследование 28.09)
    # ТЕЙК +1.8% (решение владельца 29.12; «репетиция жизни» v24 = бой+тейк):
    # сразу после входа на бирже встаёт reduce-only лимитка на выход — лонг
    # px×(1+tp_pct), шорт px×(1−tp_pct); коснулась — вышли (мейкер).
    # Приоритет: стоп -> тейк -> обычный выход по 10 барам. 0 = выключен.
    tp_pct: Decimal = Decimal("0.018")
    risk_usdc: Decimal = Decimal("0")              # риск НА СДЕЛКУ в деньгах (0 = процентный)
    day_cap_usdc: Decimal = Decimal("0")           # дневной кап в деньгах (0 = процентный)
    quiet_filter: bool = True                      # фильтр «тихая треть» (рентген 12.10)
    meta_gate: bool = True                         # мета-вето; решение владельца 01.11 «мета всегда остаётся» (30.11 дефолт True)
    taker_fallback: bool = False                   # демо: мейкер не взялся за TTL -> вход по рынку
    meta_model_path: Path = ROOT / "data" / "models" / "meta.txt"


class LobConfig(BaseModel):
    # Полигон «Спринтер» (стакан). 30.11: дефолт ВЫКЛ — полигон, не бой
    # (в .env.example тоже 0). Раньше дефолт True: потерянный .env поднимал
    # бы стакан со всеми его известными болячками.
    enabled: bool = False
    symbols: list[str] = []   # пусто = ВСЕ живые USDC-перпетуалы (авто с биржи)
    model_path: Path = ROOT / "data" / "lob" / "model.txt"
    db_path: Path = ROOT / "data" / "lob" / "lob.db"
    gate: float = 0.62
    hold_s: int = 300                # секунд в позиции (будильник)
    row_ms: int = 500                # шаг записи признаков стакана
    hot_hours: int = 6               # горячий хвост в sqlite
    archive_days: int = 5            # ротация parquet-архива (сутки)
    risk_pct: Decimal = Decimal("0.0015")
    buffer_spread_mult: int = 3      # оценочный убыток = N x спред
    min_buffer_bp: int = 3           # ...но не меньше этого числа бп
    max_notional: Decimal = Decimal("25")   # потолок номинала сделки
    max_slots: int = 3
    entry_ttl_s: int = 60
    exit_ttl_s: int = 45
    leverage: int = 3
    emergency_stop_pct: Decimal = Decimal("0.15")  # аварийный выход (флеш-краш защита)
    risk_usdc: Decimal = Decimal("0")              # риск НА СДЕЛКУ в деньгах (0 = процентный)
    day_cap_usdc: Decimal = Decimal("0")           # дневной кап в деньгах (0 = процентный)
    day_cap_pct: Decimal = Decimal("0.005")        # дневной кап процентом баланса
    recon_s: int = 600                # интервал сверки с биржей


class Config(BaseModel):
    mode: Mode = Mode.DEMO
    api_key: str = ""
    api_secret: str = ""
    telegram_token: str = ""
    telegram_chat_id: str = ""
    data_dir: Path = ROOT / "data"
    dry_run: bool = False

    ml5h: ML5HConfig = ML5HConfig()
    lob: LobConfig = LobConfig()

    daily_cap_pct: Decimal = Decimal("0.04")   # дневной кап 4% баланса (02.11: ~2 стопа/день)

    # --- сервисные ручки (30.11: всё, что было константами в коде) ------
    exec_timeout_ms: int = 5000       # таймаут REST-запроса к бирже
    exec_retries: int = 3             # повторы REST на уровне SDK
    exec_backoff_ms: int = 1000       # пауза между повторами SDK
    rest_page_limit: int = 1000       # страниц/строк за запрос истории
    own_orders_limit: int = 50        # глубина поиска «своего» входа
    history_window_h: int = 6         # окно «чья позиция/чей PnL», часов
    recon_interval_s: int = 600       # сверка позиций с биржей
    timesync_interval_s: int = 900    # сверка часов с биржей
    balance_retry_s: int = 120        # перечитывать нулевой баланс раз в N с
    day_cache_s: int = 120            # кэш дневного PnL с биржи
    close_alert_s: int = 300          # троттлинг алертов «закрытие не прошло»
    log_max_mb: int = 10              # ротация лога: размер файла
    log_backups: int = 2              # ротация лога: сколько копий

    @property
    def exec_rest_url(self) -> str:
        return EXEC_REST_URL[self.mode]

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Config":
        load_dotenv((root or ROOT) / ".env")
        cfg = cls(
            mode=Mode(os.environ.get("BOT_MODE", "demo")),
            api_key=os.environ.get("API_KEY", ""),
            api_secret=os.environ.get("API_SECRET", ""),
            telegram_token=os.environ.get("TELEGRAM_TOKEN", ""),
            telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""),
            dry_run=os.environ.get("BOT_DRY_RUN", "0") == "1",
        )
        # денежный сайзинг (малый профиль): риск и дневной кап в деньгах,
        # гибрид с процентным потолком
        ml5h_risk = os.environ.get("ML5H_RISK_USDC", "")
        cfg.ml5h.risk_usdc = Decimal(ml5h_risk) if ml5h_risk else Decimal("0")
        ml5h_day = os.environ.get("ML5H_DAY_CAP_USDC", "")
        cfg.ml5h.day_cap_usdc = Decimal(ml5h_day) if ml5h_day else Decimal("0")
        lob_risk = os.environ.get("LOB_RISK_USDC", "")
        cfg.lob.risk_usdc = Decimal(lob_risk) if lob_risk else Decimal("0")
        lob_day = os.environ.get("LOB_DAY_CAP_USDC", "")
        cfg.lob.day_cap_usdc = Decimal(lob_day) if lob_day else Decimal("0")
        cfg.ml5h.enabled = os.environ.get("ML5H_ENABLED", "1") == "1"
        cfg.ml5h.quiet_filter = os.environ.get("ML5H_QUIET_FILTER", "1") == "1"
        if os.environ.get("ML5H_META"):
            cfg.ml5h.meta_gate = os.environ["ML5H_META"] == "1"
        if os.environ.get("ML5H_TAKER_FALLBACK"):
            cfg.ml5h.taker_fallback = os.environ["ML5H_TAKER_FALLBACK"] == "1"
        if os.environ.get("ML5H_MAX_SLOTS"):
            cfg.ml5h.max_slots = int(os.environ["ML5H_MAX_SLOTS"])
        if os.environ.get("ML5H_MAX_LONG_SLOTS"):
            cfg.ml5h.max_long_slots = int(os.environ["ML5H_MAX_LONG_SLOTS"])
        if os.environ.get("ML5H_MAX_SHORT_SLOTS"):
            cfg.ml5h.max_short_slots = int(os.environ["ML5H_MAX_SHORT_SLOTS"])
        if os.environ.get("ML5H_SIZING"):
            cfg.ml5h.sizing_scale = float(os.environ["ML5H_SIZING"])
        if os.environ.get("ML5H_SIZING_MAX"):
            cfg.ml5h.sizing_max = float(os.environ["ML5H_SIZING_MAX"])
        # остальные боевые параметры Бури — всё через env (26.11:
        # «ничего не хардкоди, по максимуму всё в env», владелец)
        if os.environ.get("ML5H_GATE"):
            cfg.ml5h.gate = float(os.environ["ML5H_GATE"])
        if os.environ.get("ML5H_HOLD_BARS"):
            cfg.ml5h.hold_bars = int(os.environ["ML5H_HOLD_BARS"])
        if os.environ.get("ML5H_BAR_MINUTES"):
            cfg.ml5h.bar_minutes = int(os.environ["ML5H_BAR_MINUTES"])
        if os.environ.get("ML5H_WARMUP_BARS"):
            cfg.ml5h.warmup_bars = int(os.environ["ML5H_WARMUP_BARS"])
        if os.environ.get("ML5H_NOTIONAL_PCT"):
            cfg.ml5h.notional_pct = Decimal(os.environ["ML5H_NOTIONAL_PCT"])
        if os.environ.get("ML5H_MARGIN_POOL_PCT"):
            cfg.ml5h.margin_pool_pct = Decimal(os.environ["ML5H_MARGIN_POOL_PCT"])
        if os.environ.get("ML5H_MIN_NOTIONAL_BUFFER"):
            cfg.ml5h.min_notional_buffer = Decimal(
                os.environ["ML5H_MIN_NOTIONAL_BUFFER"])
        if os.environ.get("ML5H_ENTRY_TTL_S"):
            cfg.ml5h.entry_ttl_s = int(os.environ["ML5H_ENTRY_TTL_S"])
        if os.environ.get("ML5H_EXIT_TTL_S"):
            cfg.ml5h.exit_ttl_s = int(os.environ["ML5H_EXIT_TTL_S"])
        if os.environ.get("ML5H_LEVERAGE"):
            cfg.ml5h.leverage = int(os.environ["ML5H_LEVERAGE"])
        if os.environ.get("ML5H_EMERGENCY_STOP_PCT"):
            cfg.ml5h.emergency_stop_pct = Decimal(
                os.environ["ML5H_EMERGENCY_STOP_PCT"])
        if os.environ.get("ML5H_TP_PCT"):
            cfg.ml5h.tp_pct = Decimal(os.environ["ML5H_TP_PCT"])
        if os.environ.get("DAILY_CAP_PCT"):
            cfg.daily_cap_pct = Decimal(os.environ["DAILY_CAP_PCT"])
        # 30.11: безопасный дефолт НЕ перебивается from_env (раньше здесь
        # стояло "1" — дефолт класса True игнорировался)
        cfg.lob.enabled = os.environ.get("LOB_ENABLED", "0") == "1"
        # --- сервисные ручки (30.11) ---
        if os.environ.get("EXEC_TIMEOUT_MS"):
            cfg.exec_timeout_ms = int(os.environ["EXEC_TIMEOUT_MS"])
        if os.environ.get("EXEC_RETRIES"):
            cfg.exec_retries = int(os.environ["EXEC_RETRIES"])
        if os.environ.get("EXEC_BACKOFF_MS"):
            cfg.exec_backoff_ms = int(os.environ["EXEC_BACKOFF_MS"])
        if os.environ.get("REST_PAGE_LIMIT"):
            cfg.rest_page_limit = int(os.environ["REST_PAGE_LIMIT"])
        if os.environ.get("OWN_ORDERS_LIMIT"):
            cfg.own_orders_limit = int(os.environ["OWN_ORDERS_LIMIT"])
        if os.environ.get("HISTORY_WINDOW_H"):
            cfg.history_window_h = int(os.environ["HISTORY_WINDOW_H"])
        if os.environ.get("RECON_INTERVAL_S"):
            cfg.recon_interval_s = int(os.environ["RECON_INTERVAL_S"])
        if os.environ.get("TIMESYNC_INTERVAL_S"):
            cfg.timesync_interval_s = int(os.environ["TIMESYNC_INTERVAL_S"])
        if os.environ.get("BALANCE_RETRY_S"):
            cfg.balance_retry_s = int(os.environ["BALANCE_RETRY_S"])
        if os.environ.get("DAY_CACHE_S"):
            cfg.day_cache_s = int(os.environ["DAY_CACHE_S"])
        if os.environ.get("CLOSE_ALERT_S"):
            cfg.close_alert_s = int(os.environ["CLOSE_ALERT_S"])
        if os.environ.get("LOG_MAX_MB"):
            cfg.log_max_mb = int(os.environ["LOG_MAX_MB"])
        if os.environ.get("LOG_BACKUPS"):
            cfg.log_backups = int(os.environ["LOG_BACKUPS"])
        if os.environ.get("ML5H_BAR_BUFFER"):
            cfg.ml5h.bar_buffer = int(os.environ["ML5H_BAR_BUFFER"])
        if os.environ.get("ML5H_BAR_GRACE_MS"):
            cfg.ml5h.bar_grace_ms = int(os.environ["ML5H_BAR_GRACE_MS"])
        # --- спринтер: константы движка -> env (30.11) ---
        if os.environ.get("LOB_GATE"):
            cfg.lob.gate = float(os.environ["LOB_GATE"])
        if os.environ.get("LOB_HOLD_S"):
            cfg.lob.hold_s = int(os.environ["LOB_HOLD_S"])
        if os.environ.get("LOB_ROW_MS"):
            cfg.lob.row_ms = int(os.environ["LOB_ROW_MS"])
        if os.environ.get("LOB_HOT_HOURS"):
            cfg.lob.hot_hours = int(os.environ["LOB_HOT_HOURS"])
        if os.environ.get("LOB_ARCHIVE_DAYS"):
            cfg.lob.archive_days = int(os.environ["LOB_ARCHIVE_DAYS"])
        if os.environ.get("LOB_RISK_PCT"):
            cfg.lob.risk_pct = Decimal(os.environ["LOB_RISK_PCT"])
        if os.environ.get("LOB_BUFFER_SPREAD_MULT"):
            cfg.lob.buffer_spread_mult = int(os.environ["LOB_BUFFER_SPREAD_MULT"])
        if os.environ.get("LOB_MIN_BUFFER_BP"):
            cfg.lob.min_buffer_bp = int(os.environ["LOB_MIN_BUFFER_BP"])
        if os.environ.get("LOB_MAX_NOTIONAL"):
            cfg.lob.max_notional = Decimal(os.environ["LOB_MAX_NOTIONAL"])
        if os.environ.get("LOB_MAX_SLOTS"):
            cfg.lob.max_slots = int(os.environ["LOB_MAX_SLOTS"])
        if os.environ.get("LOB_ENTRY_TTL_S"):
            cfg.lob.entry_ttl_s = int(os.environ["LOB_ENTRY_TTL_S"])
        if os.environ.get("LOB_EXIT_TTL_S"):
            cfg.lob.exit_ttl_s = int(os.environ["LOB_EXIT_TTL_S"])
        if os.environ.get("LOB_LEVERAGE"):
            cfg.lob.leverage = int(os.environ["LOB_LEVERAGE"])
        if os.environ.get("LOB_DAY_CAP_PCT"):
            cfg.lob.day_cap_pct = Decimal(os.environ["LOB_DAY_CAP_PCT"])
        if os.environ.get("LOB_RECON_S"):
            cfg.lob.recon_s = int(os.environ["LOB_RECON_S"])
        if os.environ.get("ML5H_SYMBOLS"):
            cfg.ml5h.symbols = [s.strip().upper() for s in
                                os.environ["ML5H_SYMBOLS"].split(",") if s.strip()]
        if os.environ.get("LOB_SYMBOLS"):
            cfg.lob.symbols = [s.strip().upper() for s in
                               os.environ["LOB_SYMBOLS"].split(",") if s.strip()]
        if not cfg.api_key or not cfg.api_secret:
            raise ValueError("API_KEY/API_SECRET не заданы (.env)")
        return cfg
