# Automate Analysis Forex — Dokumentasi Lengkap

Sistem analisis forex otomatis berbasis **Machine Learning** yang memonitor pasar secara real-time, menghasilkan sinyal trading berkualitas tinggi, mengeksekusi order ke MetaTrader 5, dan mengirimkan notifikasi ke Telegram.

---

## Daftar Isi

1. [Detail Aplikasi](#1-detail-aplikasi)
2. [Arsitektur Aplikasi](#2-arsitektur-aplikasi)
3. [Seluruh Fungsi yang Ada](#3-seluruh-fungsi-yang-ada)
4. [Flow Aplikasi Berjalan](#4-flow-aplikasi-berjalan)
5. [Teknologi yang Digunakan](#5-teknologi-yang-digunakan)
6. [Tata Cara Install](#6-tata-cara-install)
7. [Tata Cara Menggunakan](#7-tata-cara-menggunakan)
8. [Changelog](#8-changelog)

---

## 1. Detail Aplikasi

| Atribut | Nilai |
|---|---|
| Nama | Automate Analysis Forex |
| Versi | 2.1.0 |
| Platform | Windows (Python 3.11) |
| Framework Backend | FastAPI (async) |
| Dashboard | Web UI (HTML/JS statis) |
| Port Default | `8000` |

### Fungsi Utama
- **Real-time monitoring** terhadap 13 pasangan mata uang (pairs) setiap 3 menit.
- **Analisis multi-timeframe** (H1, H4, D1) dengan sistem konfluensi.
- **Ensemble ML** (XGBoost + LightGBM + CatBoost) untuk prediksi arah harga.
- **Auto-trading ke MT5**: entry, SL/TP otomatis, breakeven, partial close, trailing stop.
- **Notifikasi Telegram** untuk setiap sinyal berkualitas tinggi.
- **Manajemen risiko berlapis**: daily loss limit, correlasi pair, session filter, weekend protection.

### Pairs yang Didukung

| Pair | Kategori Risiko | SL Range |
|---|---|---|
| EUR/USD | Moderate | 150–200 pip |
| GBP/USD | High | 180–250 pip |
| USD/JPY | Moderate-High | 140–180 pip |
| AUD/USD | Low-Moderate | 120–170 pip |
| USD/CAD | Low | 110–150 pip |
| USD/CHF | Low | 130–160 pip |
| NZD/USD | Low | 90–130 pip |
| EUR/GBP | Very Low | 72–100 pip |
| AUD/NZD | Very Low | 63–95 pip |
| EUR/AUD | Low-Moderate | 117–160 pip |
| EUR/JPY | Moderate | 100–150 pip |
| GBP/JPY | High | 150–200 pip |
| XAU/USD | Very High | 200–500 pip |

---

## 2. Arsitektur Aplikasi

```
automate_analysis_forex/
│
├── app/
│   ├── main.py              # Entry point FastAPI, semua route API
│   ├── config.py            # Konfigurasi & environment settings (Pydantic)
│   ├── schemas.py           # Model data Pydantic (Signal, MarketHealth, dll)
│   │
│   ├── data/
│   │   └── fetcher.py       # Ambil data OHLCV dari MT5 (primer) atau yfinance (fallback)
│   │
│   ├── indicators/
│   │   └── technical.py     # Kalkulasi indikator teknikal via TA-Lib
│   │
│   ├── ml/
│   │   ├── features.py      # Feature engineering (80+ fitur dari OHLCV + indikator)
│   │   └── trainer.py       # Training & manajemen ensemble model ML
│   │
│   ├── signals/
│   │   └── generator.py     # Generate sinyal trading + MTF confluence check
│   │
│   ├── monitor/
│   │   ├── monitor.py       # Loop monitoring pasar (APScheduler)
│   │   └── live_performance.py  # Tracker performa live trading vs backtest
│   │
│   ├── notifications/
│   │   └── telegram.py      # Kirim notifikasi ke Telegram via HTTP API
│   │
│   ├── trading/
│   │   └── mt5_trader.py    # Koneksi & eksekusi order ke MetaTrader 5
│   │
│   └── static/
│       └── index.html       # Dashboard web UI
│
├── data/                    # File JSON runtime (active signals, MT5 trades)
├── models/                  # Model ML tersimpan (.joblib per pair per TF)
├── logs/                    # Log aplikasi (rotasi harian)
├── history/                 # Riwayat sinyal & trade
├── .env                     # Konfigurasi rahasia (token, akun)
├── requirements.txt
├── install_windows.bat
└── start_windows.bat
```

### Lapisan Sistem

```
┌────────────────────────────────────────────────────────┐
│                  LAYER 5: AUTO TRADING                 │
│              MetaTrader5 (entry, SL/TP, trail)         │
├────────────────────────────────────────────────────────┤
│               LAYER 4: NOTIFICATION                    │
│              Telegram Bot (sinyal alert)               │
├────────────────────────────────────────────────────────┤
│              LAYER 3: SIGNAL GENERATION                │
│   ML Ensemble + MTF Confluence + Risk Filter           │
├────────────────────────────────────────────────────────┤
│            LAYER 2: FEATURE ENGINEERING                │
│     80+ fitur dari OHLCV + TA-Lib indicators           │
├────────────────────────────────────────────────────────┤
│               LAYER 1: DATA FETCHING                   │
│         MT5 (realtime) → yfinance (fallback)           │
└────────────────────────────────────────────────────────┘
```

---

## 3. Seluruh Fungsi yang Ada

### `app/data/fetcher.py` — DataFetcher

| Fungsi | Deskripsi |
|---|---|
| `fetch_ohlcv(pair, timeframe, limit)` | Ambil data OHLCV, coba MT5 dahulu lalu fallback ke yfinance |
| `_fetch_from_mt5(pair, tf, limit)` | Ambil data dari terminal MT5 secara langsung |
| `_fetch_from_yfinance(pair, tf, limit)` | Ambil data dari yfinance dengan retry & backoff |
| `_is_mt5_available()` | Cek apakah MT5 sudah terkoneksi |
| `_resolve_mt5_symbol(pair)` | Resolve nama simbol MT5 (handle suffix broker seperti `m`, `.s`) |
| `_get_mt5_timeframe(tf)` | Konversi string timeframe ke konstanta MT5 |

### `app/indicators/technical.py` — TechnicalIndicators

| Fungsi | Deskripsi |
|---|---|
| `ema(series, period)` | Exponential Moving Average |
| `sma(series, period)` | Simple Moving Average |
| `rsi(series, period)` | Relative Strength Index |
| `macd(series, fast, slow, signal)` | MACD line, signal, histogram |
| `atr(df, period)` | Average True Range |
| `bollinger_bands(series, period, std_dev)` | Upper, middle, lower band |
| `stochastic(df, k_period, d_period)` | Stochastic %K dan %D |
| `cci(df, period)` | Commodity Channel Index |
| `williams_r(df, period)` | Williams %R |
| `adx(df, period)` | ADX + DI+ dan DI- |
| `obv(df)` | On-Balance Volume |
| `ichimoku(df)` | Tenkan, Kijun, Senkou A/B, Chikou |
| `pivot_points(df)` | Pivot, support, resistance |
| `candlestick_patterns(df)` | Deteksi 10+ pola candlestick via TA-Lib |
| `compute_all_indicators(df)` | Hitung semua indikator sekaligus |

### `app/ml/features.py` — Feature Engineering

| Fungsi | Deskripsi |
|---|---|
| `create_features(df, normalize)` | Buat 80+ fitur dari OHLCV + indikator untuk input ML |
| `create_labels(df, forward_bars, threshold)` | Buat label target (BUY/SELL/HOLD) berdasarkan return ke depan |
| `prepare_training_data(df)` | Gabungkan features + labels, bersihkan NaN |

**Kategori fitur yang dibuat:**
- Return harga (1, 3, 5, 10, 20 bar)
- Volatilitas rolling
- EMA 9/21/50/200 dan rasionya terhadap harga
- MACD, RSI (7 & 14), Stochastic, CCI, Williams %R
- Bollinger Bands (posisi & lebar)
- ATR normalized, ADX, Ichimoku
- Pola candlestick (hammer, engulfing, doji, dll)
- OBV, volume ratio
- Regime pasar (trending/ranging)

### `app/ml/trainer.py` — EnsembleTrainer

| Fungsi/Method | Deskripsi |
|---|---|
| `EnsembleTrainer.train(df, pair, tf)` | Training model ensemble: XGBoost + LightGBM + CatBoost + RandomForest |
| `EnsembleTrainer.predict(features)` | Prediksi arah pasar + confidence score |
| `EnsembleTrainer._backtest(df)` | Backtest realistis (spread, slippage, walk-forward) |
| `EnsembleTrainer._calibrate_probabilities()` | Kalibrasi probabilitas ensemble dengan isotonic regression |
| `train_model(df, pair, tf)` | Wrapper: training + simpan model ke disk |
| `get_trainer(pair, tf)` | Load model dari disk ke memori |
| `get_all_models_info()` | Info semua model (umur, accuracy, win rate) |
| `get_training_models()` | Daftar model yang sedang di-training |
| `is_any_training_in_progress()` | Cek apakah ada training berjalan |
| `get_retrain_epoch()` | Counter epoch retrain (untuk UI refresh) |
| `_wilson_lower_bound(wins, total)` | Hitung estimasi win rate konservatif (Wilson 95% lower bound) |

### `app/signals/generator.py` — SignalGenerator

| Fungsi/Method | Deskripsi |
|---|---|
| `generate_signal(pair, timeframe)` | Generate sinyal untuk satu pair + timeframe |
| `generate_multi_timeframe_signal(pair)` | Sinyal dengan analisis semua timeframe |
| `_check_mtf_confluence(pair, tf, direction)` | Cek apakah timeframe lain setuju dengan arah sinyal |
| `_get_higher_timeframe_bias(pair, tf)` | Ambil bias arah dari timeframe lebih besar |
| `_get_candle_maturity(tf, now)` | Hitung kematangan candle saat ini (0.0–1.0) |
| `_calculate_sl_tp(pair, tf, df, direction)` | Hitung level SL dan 3 level TP berbasis ATR |
| `_compute_lot_size(pair, sl_distance)` | Hitung lot size dari risiko & balance |
| `_is_valid_session()` | Cek apakah jam trading valid |
| `_check_weekend_protection(tf)` | Blokir entry baru mendekati akhir pekan |

### `app/monitor/monitor.py` — MarketMonitor

| Fungsi/Method | Deskripsi |
|---|---|
| `start()` | Mulai scheduler APScheduler |
| `stop()` | Hentikan scheduler |
| `_run_signal_check()` | Loop utama: scan semua pair, generate & kirim sinyal |
| `_check_position_updates()` | Monitor posisi MT5: trailing, breakeven, partial close |
| `_check_retrain()` | Cek model kadaluarsa, retrain otomatis |
| `_update_trade_outcome(signal, outcome)` | Catat hasil trade ke history |
| `get_status()` | Ambil status monitor saat ini |
| `get_risk_management_status()` | Status manajemen risiko (loss harian, consecutive loss) |
| `get_last_signals()` | Sinyal terakhir semua pair |
| `_reset_daily_counter()` | Reset counter sinyal harian |
| `_load_active_signals()` | Load sinyal aktif dari disk saat startup |
| `_save_active_signals()` | Simpan sinyal aktif ke disk |
| `_init_consecutive_loss_count()` | Init counter consecutive loss dari history |

### `app/monitor/live_performance.py` — Live Performance Tracker

| Fungsi | Deskripsi |
|---|---|
| `get_live_stats(pair, timeframe)` | Hitung statistik live: win rate, avg PnL, jumlah trade |
| `get_lot_multiplier(pair, tf, backtest_wr)` | Hitung lot multiplier berdasarkan perbandingan live WR vs backtest WR |
| `_compute_stats_for_key(trades, pair, tf, days)` | Komputasi statistik dari history JSON |
| `_load_trade_history()` | Load history trade dari file |

### `app/trading/mt5_trader.py` — MT5Trader

| Fungsi/Method | Deskripsi |
|---|---|
| `connect()` | Login ke terminal MT5 |
| `disconnect()` | Putus koneksi MT5 |
| `place_order(signal)` | Buka posisi baru sesuai sinyal (market order) |
| `close_position(ticket)` | Tutup posisi berdasarkan ticket |
| `close_all_positions()` | Tutup semua posisi aktif |
| `move_sl_to_breakeven(ticket)` | Pindahkan SL ke harga entry |
| `apply_trailing_stop(ticket, pips)` | Pasang trailing stop |
| `partial_close(ticket, percent)` | Partial close sebagian volume posisi |
| `get_positions()` | Ambil semua posisi terbuka |
| `get_account_info()` | Ambil info akun (balance, equity, margin) |
| `get_account_balance()` | Ambil saldo akun saja |
| `start_position_monitor()` | Mulai loop monitoring posisi |
| `_calculate_lot_size(signal)` | Hitung lot size dinamis berdasarkan risiko |
| `_resolve_symbol(pair)` | Resolve simbol MT5 dengan broker suffix |

### `app/notifications/telegram.py` — TelegramNotifier

| Fungsi/Method | Deskripsi |
|---|---|
| `connect()` | Verifikasi koneksi bot via HTTP |
| `send_signal(signal)` | Kirim notifikasi sinyal trading |
| `send_message(text)` | Kirim pesan teks biasa |
| `test_connection()` | Test kirim pesan ke Telegram |
| `_format_signal_message(signal)` | Format sinyal jadi pesan Telegram mobile-friendly |
| `send_signal_notification(signal)` | Helper async untuk kirim notifikasi sinyal |

### `app/main.py` — API Endpoints

| Method | Route | Fungsi |
|---|---|---|
| GET | `/` | Redirect ke dashboard |
| GET | `/api/status` | Status sistem lengkap |
| GET | `/api/health` | Health check |
| GET | `/api/pairs` | Daftar pairs yang didukung |
| GET | `/api/config/pairs` | Pairs + model tersedia |
| GET | `/api/signals` | Sinyal semua pairs (H1) |
| GET | `/api/signal/{pair}` | Sinyal satu pair |
| GET | `/api/signal/{pair}/mtf` | Sinyal multi-timeframe |
| GET | `/api/health/{pair}` | Market health satu pair |
| POST | `/api/train` | Training semua model (background) |
| POST | `/api/train/{pair}` | Training model satu pair |
| GET | `/api/models` | Info semua model tersimpan |
| GET | `/api/models/reliability-summary` | Ringkasan reliabilitas model |
| GET | `/api/history` | Riwayat sinyal |
| POST | `/api/telegram/test` | Test koneksi Telegram |
| POST | `/api/monitor/start` | Mulai monitoring |
| POST | `/api/monitor/stop` | Hentikan monitoring |
| GET | `/api/mt5/status` | Status MT5 & posisi aktif |
| POST | `/api/mt5/connect` | Koneksi ke MT5 |
| POST | `/api/mt5/close-all` | Tutup semua posisi MT5 |
| POST | `/api/logs/cleanup` | Bersihkan log lama |

---

## 4. Flow Aplikasi Berjalan

### Startup

```
1. FastAPI `lifespan` dipanggil
   ├── Cleanup log lama
   ├── MarketMonitor.start()
   │   ├── Telegram.connect() → verifikasi bot token
   │   ├── MT5Trader.connect() → login ke terminal MT5
   │   ├── Load active signals dari disk (data/active_signals.json)
   │   ├── Jika RETRAIN_ON_STARTUP=True → retrain model kadaluarsa
   │   └── Daftarkan 2 job ke APScheduler:
   │       ├── signal_check  → setiap 180 detik (SIGNAL_CHECK_INTERVAL)
   │       └── position_check → setiap 30 detik (POSITION_CHECK_INTERVAL)
   └── Server siap menerima request di port 8000
```

### Loop Sinyal (setiap 3 menit)

```
_run_signal_check()
│
├── Cek weekend? → skip jika pasar tutup
├── Cek daily loss limit? → skip jika sudah melewati batas
├── Cek consecutive loss cooldown? → skip jika dalam masa cooldown
│
└── Untuk setiap PAIR dalam TRADING_PAIRS:
    └── Untuk setiap TIMEFRAME (H1, H4, D1):
        │
        ├── [DATA] DataFetcher.fetch_ohlcv()
        │   ├── Coba MT5 (realtime, no delay)
        │   └── Fallback ke yfinance jika MT5 tidak tersedia
        │
        ├── [FEATURES] create_features(df)
        │   └── Hasilkan 80+ fitur dari OHLCV + indikator TA-Lib
        │
        ├── [PREDICT] EnsembleTrainer.predict(features)
        │   ├── XGBoost + LightGBM + CatBoost + RandomForest
        │   ├── Voting berbobot → confidence score (0.0–1.0)
        │   └── Filter: MIN_CONFIDENCE (0.70) ≤ score ≤ MAX_CONFIDENCE (0.82)
        │
        ├── [CONFLUENCE] _check_mtf_confluence()
        │   └── Cek apakah H1/H4/D1 setuju dengan arah → min 1 TF setuju
        │
        ├── [RISK FILTERS]
        │   ├── Session filter (jam trading valid?)
        │   ├── Weekend protection (mendekati Friday close?)
        │   ├── Correlated pairs block (ada pair korelas terbuka?)
        │   ├── Max open positions (< 4 posisi?)
        │   └── Live performance check (WR live vs backtest ratio)
        │
        ├── [SIGNAL] Buat objek Signal dengan SL/TP/lot size
        │
        ├── [NOTIFY] Kirim ke Telegram jika sinyal baru & belum notif
        │
        └── [TRADE] MT5Trader.place_order() jika MT5_AUTO_TRADE=True
```

### Loop Posisi (setiap 30 detik)

```
_check_position_updates()
│
└── Untuk setiap posisi terbuka di MT5:
    ├── Cek early breakeven (profit ≥ 0.5R → pindah SL ke entry+2pip)
    ├── Cek TP1 hit → partial close 25% volume + pindah SL ke TP1
    ├── Cek TP2 hit → partial close 35% volume
    ├── Cek trailing stop aktif → geser SL mengikuti harga
    ├── Cek max trade age → auto close jika terlalu lama
    └── Jika posisi close → catat ke history + update loss counter
```

### Retrain Otomatis

```
_check_retrain() [dipanggil tiap signal check]
│
└── Untuk setiap pair + timeframe:
    ├── Ambil umur model dari disk
    ├── Jika umur > RETRAIN_INTERVAL_HOURS (6 jam) → jadwalkan retrain
    ├── Jika umur > FORCE_RETRAIN_AFTER_HOURS (48 jam) → block sinyal
    └── Training berjalan di background thread (non-blocking)
        ├── Fetch data baru (lookback bars per TF)
        ├── Feature engineering
        ├── TimeSeriesSplit cross-validation (5 fold)
        ├── Training XGBoost + LightGBM + CatBoost
        ├── Kalibrasi probabilitas (isotonic regression)
        ├── Backtest walk-forward dengan spread & slippage
        └── Simpan model ke models/{PAIR}_{TF}.joblib
```

---

## 5. Teknologi yang Digunakan

### Backend Framework
| Library | Versi | Kegunaan |
|---|---|---|
| **FastAPI** | 0.104.1 | REST API framework (async) |
| **Uvicorn** | 0.24.0 | ASGI server |
| **Pydantic** | 2.5.2 | Validasi data & schema |
| **pydantic-settings** | 2.1.0 | Load konfigurasi dari `.env` |

### Machine Learning
| Library | Versi | Kegunaan |
|---|---|---|
| **XGBoost** | 2.0.2 | Model gradient boosting utama |
| **LightGBM** | 4.1.0 | Model gradient boosting cepat |
| **CatBoost** | 1.2.2 | Model robust untuk fitur kategorikal |
| **scikit-learn** | 1.3.2 | RandomForest, VotingClassifier, preprocessing |
| **joblib** | 1.3.2 | Serialisasi model ke disk |

### Data & Analisis Teknikal
| Library | Versi | Kegunaan |
|---|---|---|
| **TA-Lib** | 0.6.3 | Kalkulasi 150+ indikator teknikal (wheel lokal) |
| **pandas** | 2.1.3 | Manipulasi data OHLCV |
| **numpy** | 1.26.2 | Komputasi numerik |
| **yfinance** | ≥0.2.36 | Sumber data pasar (fallback) |
| **MetaTrader5** | ≥5.0.45 | Data realtime + auto trading |

### Notifikasi & Networking
| Library | Versi | Kegunaan |
|---|---|---|
| **python-telegram-bot** | 20.7 | Telegram Bot SDK |
| **aiohttp** | 3.9.1 | HTTP client async (Telegram fallback) |
| **httpx** | 0.25.2 | HTTP client async |

### Infrastruktur
| Library | Versi | Kegunaan |
|---|---|---|
| **APScheduler** | 3.10.4 | Penjadwal job monitoring (AsyncIOScheduler) |
| **loguru** | 0.7.2 | Logging dengan rotasi file otomatis |
| **python-dotenv** | 1.0.0 | Load file `.env` |

### Testing
| Library | Versi | Kegunaan |
|---|---|---|
| **pytest** | 7.4.3 | Test framework |
| **pytest-asyncio** | 0.21.1 | Support test async |

---

## 6. Tata Cara Install

### Prasyarat

- **Windows 10/11**
- **Python 3.11** (wajib, karena TA-Lib wheel untuk cp311)
- **MetaTrader 5 terminal** terinstall (opsional, untuk auto trading & data realtime)
- **Telegram Bot Token** dan **Chat ID** (opsional, untuk notifikasi)

### Langkah Install

#### 1. Clone / Extract Project

```powershell
cd D:\Coding\Learning\Iseng\automate_analysis_forex
```

#### 2. Jalankan Installer Otomatis

```powershell
.\install_windows.bat
```

Installer akan:
- Membuat virtual environment `.venv`
- Install semua dependency dari `requirements.txt`
- Install TA-Lib dari wheel lokal `ta_lib-0.6.3-cp311-cp311-win_amd64.whl`
- Membuat folder `data/`, `models/`, `logs/`, `history/`
- Salin `.env.example` ke `.env` (jika belum ada)

#### 3. Buat & Konfigurasi File `.env`

Buka file `.env` dan isi konfigurasi berikut:

```env
# ===== WAJIB: Telegram =====
TELEGRAM_BOT_TOKEN=1234567890:ABCdefGHIjklMNOpqrsTUVwxyz
TELEGRAM_CHAT_ID=123456789

# ===== OPSIONAL: MT5 Auto Trading =====
MT5_ACCOUNT=12345678
MT5_PASSWORD=your_mt5_password
MT5_SERVER=Exness-MT5Real
MT5_AUTO_TRADE=false          # Ubah ke true untuk aktifkan auto trading
MT5_CENT_ACCOUNT=false        # true jika akun Cent (balance dalam sen)

# ===== Trading Settings =====
MIN_CONFIDENCE=0.70
MAX_CONFIDENCE=0.82
ACCOUNT_SIZE=10000
RISK_PER_TRADE=0.015          # 1.5% per trade
MAX_OPEN_POSITIONS=4
MAX_DAILY_LOSS_PERCENT=3.0

# ===== Session Filter =====
ENABLE_SESSION_FILTER=true
TRADING_SESSION_START=2       # 2 AM UTC (Asian open)
TRADING_SESSION_END=21        # 9 PM UTC (NY close)

# ===== Log =====
LOG_LEVEL=INFO
```

> **Cara mendapatkan Telegram Bot Token:**
> Buka Telegram → cari `@BotFather` → `/newbot` → ikuti instruksi.
>
> **Cara mendapatkan Chat ID:**
> Kirim pesan ke bot → buka `https://api.telegram.org/bot<TOKEN>/getUpdates` → ambil nilai `chat.id`.

#### 4. Install Manual (Tanpa Batch File)

```powershell
# Buat virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install TA-Lib dari wheel lokal (WAJIB)
pip install ta_lib-0.6.3-cp311-cp311-win_amd64.whl
```

---

## 7. Tata Cara Menggunakan

### Menjalankan Aplikasi

```powershell
.\start_windows.bat
```

Atau manual:

```powershell
.venv\Scripts\activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Setelah server berjalan:
- **Dashboard**: `http://localhost:8000`
- **API Docs (Swagger)**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

---

### Menggunakan Dashboard Web

Buka `http://localhost:8000` di browser.

Fitur di dashboard:
- **Status sistem**: uptime, Telegram connected, MT5 connected
- **Sinyal aktif**: semua pair dengan confidence, arah, SL/TP
- **Model status**: umur model, win rate backtest, sedang training atau tidak
- **MT5 positions**: posisi terbuka saat ini
- **Manual retrain**: trigger training ulang dari UI

---

### Menggunakan API Secara Manual

#### Cek status sistem
```bash
GET http://localhost:8000/api/status
```

#### Ambil sinyal semua pair
```bash
GET http://localhost:8000/api/signals
```

#### Ambil sinyal satu pair + timeframe
```bash
GET http://localhost:8000/api/signal/EURUSD?timeframe=H1
GET http://localhost:8000/api/signal/XAUUSD?timeframe=H4
```

#### Ambil sinyal multi-timeframe (konfluensi)
```bash
GET http://localhost:8000/api/signal/EURUSD/mtf
```

#### Training model satu pair
```bash
POST http://localhost:8000/api/train/EURUSD?timeframe=H1
```

#### Training semua model (background)
```bash
POST http://localhost:8000/api/train
Content-Type: application/json

{
  "timeframes": ["H1", "H4", "D1"]
}
```

#### Test notifikasi Telegram
```bash
POST http://localhost:8000/api/telegram/test
```

#### Cek status MT5
```bash
GET http://localhost:8000/api/mt5/status
```

---

### Manajemen Risiko — Penjelasan Fitur

| Fitur | Parameter `.env` | Default | Penjelasan |
|---|---|---|---|
| Confidence filter | `MIN_CONFIDENCE` / `MAX_CONFIDENCE` | 0.70 / 0.82 | Hanya sinyal di rentang ini yang dikirim |
| Max posisi terbuka | `MAX_OPEN_POSITIONS` | 4 | Tidak buka trade baru jika sudah 4 posisi |
| Daily loss limit | `MAX_DAILY_LOSS_PERCENT` | 3% | Stop trading hari itu jika loss melebihi 3% |
| Consecutive loss | `MAX_CONSECUTIVE_LOSSES` | 3 | Cooldown 4 jam setelah 3 SL berturut-turut |
| Correlation block | `BLOCK_CORRELATED_PAIRS` | true | Tidak buka pair yang berkorelasi tinggi bersamaan |
| Session filter | `ENABLE_SESSION_FILTER` | true | Hanya trading jam 02:00–21:00 UTC |
| Weekend protection | `ENABLE_WEEKEND_PROTECTION` | true | Blokir entry H4/H1 mendekati akhir pekan |
| Dynamic lot size | `ENABLE_DYNAMIC_LOT_SIZING` | true | Lot dihitung dari risiko × balance ÷ jarak SL |
| Live performance | `ENABLE_LIVE_PERFORMANCE_ADJUSTMENT` | true | Kurangi lot jika WR live < 50% dari WR backtest |

---

### Konfigurasi MT5 Auto Trading

Aktifkan auto trading di `.env`:

```env
MT5_AUTO_TRADE=true
MT5_AUTO_BREAKEVEN=true         # Geser SL ke breakeven setelah TP1
MT5_PARTIAL_CLOSE=true          # Partial close 25%/35%/40% di TP1/TP2/TP3
MT5_TRAILING_STOP=true          # Trailing stop setelah breakeven
MT5_TRAILING_STOP_PIPS=15       # Jarak trailing untuk H1
MT5_TRAILING_STOP_PIPS_H4=25    # Jarak trailing untuk H4
MT5_TRAILING_STOP_PIPS_D1=50    # Jarak trailing untuk D1
MT5_EARLY_BREAKEVEN_R=0.5       # Lock breakeven saat profit 0.5R
```

> **Penting:** Pastikan MetaTrader 5 sedang berjalan dan sudah login ke akun broker sebelum menjalankan server. Izinkan "Automated Trading" di MT5 (Tools → Options → Expert Advisors → Allow automated trading).

---

### Menjalankan Tests

```powershell
.venv\Scripts\activate
pytest tests/ -v
```

---

### Tips & Troubleshooting

| Masalah | Solusi |
|---|---|
| `TA-Lib not available` | Jalankan `pip install ta_lib-0.6.3-cp311-cp311-win_amd64.whl` |
| `MT5 login failed` | Cek `MT5_ACCOUNT`, `MT5_PASSWORD`, `MT5_SERVER` di `.env`; pastikan MT5 sudah terbuka |
| `Telegram not configured` | Isi `TELEGRAM_BOT_TOKEN` dan `TELEGRAM_CHAT_ID` di `.env` |
| Tidak ada sinyal keluar | Cek `MIN_CONFIDENCE`; coba turunkan ke `0.65`; pastikan model sudah terlatih |
| Model belum ada | Buka `http://localhost:8000/api/train` (POST) untuk training pertama kali |
| Sinyal terlalu sedikit | Turunkan `MTF_MIN_AGREEMENT=1` atau `ENABLE_SESSION_FILTER=false` sementara |
| yfinance data lambat | Install MT5 dan konfigurasi agar data real-time diambil dari MT5 |

---

## 8. Changelog

### v2.1.0 — 2026-05-19

#### Fitur Baru

**1. Adaptive Exit Strategy (auto-scaling per ukuran akun)**
Sistem exit yang otomatis menyesuaikan TP1/TP2/TP3 dan early breakeven berdasarkan ukuran akun (`AGGRESSIVE` < $500, `HYBRID` $500-$1000, `PRO_TRADER` >= $1000).

| Mode | TP1 | TP2 | TP3 | Early BE | Small Lot Strategy |
|------|-----|-----|-----|----------|---------------------|
| AGGRESSIVE | 1.0R | 1.5R | 2.2R | 1.0R | Full close di TP1 (semua pair) |
| HYBRID | 0.9R | 1.4R | 2.0R | 0.85R | Full close wide-spread, BE+trail tight-spread |
| PRO_TRADER | 0.8R | 1.3R | 2.0R | 0.7R | BE + trailing untuk runner |

**Alasan**: Akun kecil (<$500) butuh R:R ratio terbalik dari 0.39 ke ~1.0+. TP1 di 1.0R memastikan setiap win minimum +1R bahkan jika trade balik dan kena BE.

**2. RR Ratio Boost untuk AGGRESSIVE**
- H1: 1.3 → **1.5**
- H4: 1.3 → **1.6**
- D1: 1.3 → **1.6**
- M15/M30: 1.0/1.0 → **1.2/1.3**

**3. News Event Filter** ([app/monitor/news_filter.py](app/monitor/news_filter.py))
- Block trade 30 menit sebelum/sesudah high-impact news (NFP, FOMC, ECB, CPI)
- API: ForexFactory + recurring fallback (jika API down)
- Config: `ENABLE_NEWS_FILTER`, `NEWS_BLOCK_MINUTES_BEFORE/AFTER`

**4. Drawdown Recovery Mode** ([app/monitor/drawdown_recovery.py](app/monitor/drawdown_recovery.py))
- Auto kurangi risk 50% saat drawdown > 5% dari peak balance
- Restore 100% saat balance recover ke 98% peak
- State persisted di `data/drawdown_state.json`

**5. Compounding Boost (4 tier)**
- Tier 1 (growth 20%): risk +0.5%
- Tier 2 (growth 40%): risk +1.0%
- Tier 3 (growth 60%): risk +1.5%
- Tier 4 (growth 100%): risk +2.0% + reset baseline (lock profit)

**6. Time-of-Day Tracker** ([app/monitor/time_tracker.py](app/monitor/time_tracker.py))
- Pelajari WR per UTC hour per pair (rolling 30 hari)
- Block hour dengan WR < 30%, boost hour dengan WR > 65%
- Cache di `data/hour_performance.json`

**7. Auto-Tuner Lock**
Whitelist settings yang TIDAK boleh di-override auto-tuner:
- `MAX_OPEN_POSITIONS`
- `DISABLED_TRADE_TIMEFRAMES`

#### Bug Fixes

**1. Telegram Race Condition**
Pesan Telegram dipindah dari SEBELUM ke SETELAH MT5 execution. Sekarang menampilkan harga aktual yang dieksekusi (bukan harga signal).

**2. JPY D1 SL Anomaly**
Fix `min_sl_distance > max_sl_distance` di JPY D1 yang menyebabkan SL selalu di-widen (cap-then-widen loop).

**3. Datetime Variable Shadowing**
Fix `cannot access local variable 'datetime'` error di signal generator (`app/signals/generator.py:1286`) — re-import datetime di dalam fungsi menutupi import global.

**4. ML Quality Gate**
- `MIN_CV_ACCURACY`: 0.45 → **0.50**
- `MIN_REALISTIC_WIN_RATE`: 0.45 → **0.50**
- BB extreme filter disabled untuk D1 (D1 candle sering di edge)
- ADX threshold per TF: H1=10, H4=12, D1=8

**5. XAUUSD Data Source**
- yfinance ticker: `GC=F` (futures) → `XAUUSD=X` (spot) — beda 3-5%
- `ENFORCE_MT5_FOR_TRAINING=True` — block training jika MT5 down

#### Dashboard Redesign ([app/static/index.html](app/static/index.html))

**Layout baru (mobile-first, minimalis-elegan):**
- 6 section utama (sebelumnya 11): Status Bar, Active Positions, Signals, Performance, Models, Trade History
- Backtest Summary card (Avg Score, Avg WR, total TP/SL hits)
- Dark mode auto via `prefers-color-scheme: dark`
- Single column di mobile, 2-column di desktop

**Trade History improvements:**
- Pagination 10 trades/halaman dengan ‹ 1 2 3 ... › controls
- Side icon: ▲ BUY / ▼ SELL (emoji untuk visibility)
- Result badge: TP1/TP2/TP3/SL/Trail/Time/BE
- Reason column: alasan close (Stop loss hit, Max age (H1), TP1 hit trail stopped, dll)
- Kolom: Time, Pair, TF, Side, Entry, Exit, SL, Result, Reason, PnL
- Horizontal scroll untuk mobile

**Search functionality:**
- Search input di setiap card dengan table (Positions, Signals, Models, Trade History)
- Auto-reset pagination saat search

**Active Positions:**
- TP1/TP2/TP3 progress badges per posisi (hijau saat hit)
- Update real-time setiap 10s

#### Files Changed

```
Modified:
- app/config.py                — new settings (news, drawdown, compounding, time, locks)
- app/signals/generator.py     — adaptive TP R-multiples, RR boost, time/news integration, datetime fix
- app/trading/mt5_trader.py    — _get_strategy_mode, adaptive early BE, AGGRESSIVE full close
- app/monitor/monitor.py       — Telegram ordering fix, drawdown integration
- app/notifications/telegram.py — execution status display, new notification types
- app/ml/trainer.py            — ADX/RSI/BB threshold alignment, min fold check
- app/auto_tuner.py            — whitelist locked settings
- app/static/index.html        — full mobile-first redesign + pagination + search
- app/main.py                  — endpoint consistency
- app/schemas.py               — mt5_executed_price field

New:
- app/monitor/news_filter.py
- app/monitor/drawdown_recovery.py
- app/monitor/time_tracker.py
- data/hour_performance.json
- data/news_schedule.json
- data/drawdown_state.json
```

#### Performance Impact

Setelah refactor, dengan account $182.11 (AGGRESSIVE mode):
- **R:R ratio**: 0.39 → ~1.0+ (target)
- **Avg win**: $3.86 → diharapkan ~$6-8
- **Avg loss**: $9.80 (tetap, tapi compensated oleh win lebih besar)
- **Backtest avg score**: 77.9 (1 Excellent + 27 Good)
- **Backtest avg WR**: 87.9%

---

### v2.0.0 — Sebelumnya

- Initial release dengan ML ensemble (XGBoost + LightGBM + CatBoost + RandomForest)
- Multi-timeframe confluence (H1, H4, D1)
- MT5 auto-trading dengan partial close, breakeven, trailing stop
- Telegram notifications
- Dashboard web UI
- Pair blacklist & live performance adjustment
- Probationary mode untuk model dengan sample kecil
