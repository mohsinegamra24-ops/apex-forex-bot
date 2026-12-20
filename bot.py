import html
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

# --- Settings ---
PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "XAU/USD"]
TIMEFRAME = "1h"           # Options: 15min, 30min, 1h, 4h, 1day
OUTPUT_SIZE = 260          # Enough candles for EMA 200 to stabilize
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
STATE_FILE = Path("state.json")
REQUEST_SPACING_SEC = 2.0  # Stays safely under Twelve Data's 8/min free limit


def get_env(name: str, required: bool = True) -> str:
    value = os.environ.get(name, "").strip()
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def http_get_json(url: str, timeout: int = 20) -> dict:
    req = Request(url, headers={"User-Agent": "ApexForexBot/1.0"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"HTTP {exc.code} during GET request: {body}") from None
    except URLError as exc:
        raise RuntimeError(f"Network error during GET request: {exc.reason}") from None


def http_post_json(url: str, payload: dict, headers: dict | None = None, timeout: int = 25) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": "ApexForexBot/1.0"}
    if headers:
        req_headers.update(headers)
    req = Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"HTTP {exc.code} during POST request: {body}") from None
    except URLError as exc:
        raise RuntimeError(f"Network error during POST request: {exc.reason}") from None


def load_state() -> dict:
    if not STATE_FILE.exists():
        return {"last_signal_candle": {}}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "last_signal_candle" not in data:
            return {"last_signal_candle": {}}
        return data
    except Exception:
        return {"last_signal_candle": {}}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def fetch_candles(symbol: str, api_key: str) -> list[dict]:
    params = urlencode({
        "symbol": symbol,
        "interval": TIMEFRAME,
        "outputsize": OUTPUT_SIZE,
        "timezone": "UTC",
        "apikey": api_key,
    })
    url = f"https://api.twelvedata.com/time_series?{params}"
    data = http_get_json(url)
    if data.get("status") == "error" or "values" not in data:
        msg = data.get("message", "Unknown Twelve Data error")
        raise RuntimeError(f"Twelve Data error for {symbol}: {msg}")

    candles = []
    for row in data["values"]:
        candles.append({
            "datetime": str(row["datetime"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        })
    candles.sort(key=lambda c: c["datetime"])
    return candles


def calc_ema(values: list[float], period: int) -> list[float | None]:
    if len(values) < period:
        raise ValueError(f"Not enough data for EMA({period})")
    k = 2.0 / (period + 1)
    ema = [sum(values[:period]) / period]
    for price in values[period:]:
        ema.append(price * k + ema[-1] * (1.0 - k))
    return [None] * (period - 1) + ema


def calc_rsi(closes: list[float], period: int = 14) -> list[float | None]:
    if len(closes) <= period:
        raise ValueError(f"Not enough data for RSI({period})")
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def to_rsi(ag: float, al: float) -> float:
        if al == 0.0:
            return 100.0 if ag > 0 else 50.0
        return 100.0 - (100.0 / (1.0 + (ag / al)))

    rsi_vals: list[float | None] = [None] * period + [to_rsi(avg_gain, avg_loss)]
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rsi_vals.append(to_rsi(avg_gain, avg_loss))
    return rsi_vals


def calc_atr(candles: list[dict], period: int = 14) -> float:
    if len(candles) <= period:
        raise ValueError(f"Not enough data for ATR({period})")
    trs = []
    for i in range(1, len(candles)):
        h = candles[i]["high"]
        l = candles[i]["low"]
        prev_c = candles[i - 1]["close"]
        trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def fmt_price(symbol: str, value: float) -> str:
    if "XAU" in symbol or "XAG" in symbol:
        return f"{value:.2f}"
    if "JPY" in symbol:
        return f"{value:.3f}"
    return f"{value:.5f}"


def fmt_utc_time(dt_str: str) -> str:
    cleaned = dt_str.strip()
    if len(cleaned) == 19 and cleaned.endswith(":00"):
        cleaned = cleaned[:16]
    return f"{cleaned} UTC"


def analyze_pair(symbol: str, candles: list[dict]) -> dict:
    # Drop the latest candle (still forming) to prevent repainting signals
    closed = candles[:-1]
    if len(closed) < 210:
        raise RuntimeError(f"Insufficient closed candles for {symbol}: {len(closed)}")

    closes = [c["close"] for c in closed]
    ema20 = calc_ema(closes, 20)
    ema50 = calc_ema(closes, 50)
    ema200 = calc_ema(closes, 200)
    rsi = calc_rsi(closes, 14)
    atr = calc_atr(closed, 14)

    curr_close = closes[-1]
    e20_curr, e20_prev = ema20[-1], ema20[-2]
    e50_curr, e50_prev = ema50[-1], ema50[-2]
    e200_curr = ema200[-1]
    rsi_curr = rsi[-1]

    direction = None
    if e20_prev <= e50_prev and e20_curr > e50_curr and curr_close > e200_curr and 45 <= rsi_curr <= 70:
        direction = "BUY"
    elif e20_prev >= e50_prev and e20_curr < e50_curr and curr_close < e200_curr and 30 <= rsi_curr <= 55:
        direction = "SELL"

    result = {
        "symbol": symbol,
        "candle_time": closed[-1]["datetime"],
        "close": curr_close,
        "ema20": e20_curr,
        "ema50": e50_curr,
        "ema200": e200_curr,
        "rsi": rsi_curr,
        "atr": atr,
        "direction": direction,
    }

    if direction == "BUY":
        result["entry"] = curr_close
        result["sl"] = curr_close - (1.5 * atr)
        result["tp1"] = curr_close + (2.25 * atr)  # 1:1.5 R:R
        result["tp2"] = curr_close + (3.0 * atr)   # 1:2.0 R:R
    elif direction == "SELL":
        result["entry"] = curr_close
        result["sl"] = curr_close + (1.5 * atr)
        result["tp1"] = curr_close - (2.25 * atr)  # 1:1.5 R:R
        result["tp2"] = curr_close - (3.0 * atr)   # 1:2.0 R:R

    return result


def generate_ai_summary(info: dict, gemini_key: str, is_test: bool = False) -> str:
    sym = info["symbol"]
    if is_test:
        prompt = (
            f"Write ONE short English sentence (max 15 words) summarizing the current bias for {sym} ({TIMEFRAME}). "
            f"Use only these values: Close {fmt_price(sym, info['close'])}, "
            f"EMA20 {fmt_price(sym, info['ema20'])}, EMA50 {fmt_price(sym, info['ema50'])}, "
            f"EMA200 {fmt_price(sym, info['ema200'])}, RSI {info['rsi']:.1f}. "
            f"Plain text only, end with a period, no markdown."
        )
    else:
        prompt = (
            f"Write ONE short English sentence (max 15 words) explaining this {info['direction']} setup on {sym} ({TIMEFRAME}). "
            f"Use only these values: Entry {fmt_price(sym, info['entry'])}, "
            f"EMA20 {fmt_price(sym, info['ema20'])}, EMA50 {fmt_price(sym, info['ema50'])}, "
            f"EMA200 {fmt_price(sym, info['ema200'])}, RSI {info['rsi']:.1f}. "
            f"Plain text only, no guarantees, end with a period, no markdown."
        )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        # High ceiling ensures internal thinking tokens never cut off the final sentence
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }
    headers = {"x-goog-api-key": gemini_key}

    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            try:
                data = http_post_json(url, payload, headers=headers)
                candidates = data.get("candidates") or []
                if not candidates:
                    continue
                cand = candidates[0]
                finish_reason = cand.get("finishReason", "")
                parts = cand.get("content", {}).get("parts", [])
                # Skip internal reasoning parts if present
                text = " ".join(
                    p.get("text", "").strip()
                    for p in parts
                    if p.get("text") and not p.get("thought")
                ).strip()
                text = " ".join(text.split())
                if text and finish_reason == "STOP":
                    return text if text.endswith((".", "!", "?")) else f"{text}."
                print(f"[WARN] Incomplete response from {model} (finishReason={finish_reason})")
            except RuntimeError as exc:
                err_text = str(exc)
                print(f"[WARN] Gemini model {model} attempt {attempt + 1} failed: {err_text}")
                if "HTTP 429" in err_text or "HTTP 503" in err_text or "HTTP 500" in err_text:
                    time.sleep(3 * (attempt + 1))
                    continue
                break

    # Safe one-line fallback if Gemini is rate-limited or returns incomplete output
    trend = "above" if info["close"] > info["ema200"] else "below"
    if is_test:
        if info["rsi"] >= 60:
            mom = "bullish"
        elif info["rsi"] <= 40:
            mom = "bearish"
        else:
            mom = "neutral"
        return f"Price sits {trend} EMA200 with {mom} momentum (RSI {info['rsi']:.1f})."
    cross = "above" if info["direction"] == "BUY" else "below"
    return f"EMA20 crossed {cross} EMA50 {trend} EMA200 with RSI at {info['rsi']:.1f}."


def build_message(info: dict, summary: str, is_test: bool = False) -> str:
    sym = html.escape(info["symbol"])
    tf = html.escape(TIMEFRAME.upper())
    candle_utc = html.escape(fmt_utc_time(info["candle_time"]))
    safe_summary = html.escape(summary)
    disclaimer = "⚠️ <i>AI-assisted analysis, not financial advice.</i>"

    if is_test:
        return (
            f"🧪 <b>TEST — {sym} ({tf})</b>\n"
            f"Price: <code>{fmt_price(info['symbol'], info['close'])}</code> | "
            f"RSI: <code>{info['rsi']:.1f}</code>\n"
            f"EMA 20/50/200: <code>{fmt_price(info['symbol'], info['ema20'])}</code> / "
            f"<code>{fmt_price(info['symbol'], info['ema50'])}</code> / "
            f"<code>{fmt_price(info['symbol'], info['ema200'])}</code>\n"
            f"ATR: <code>{fmt_price(info['symbol'], info['atr'])}</code> | {candle_utc}\n\n"
            f"{safe_summary}\n\n"
            f"{disclaimer}"
        )

    icon = "🟢" if info["direction"] == "BUY" else "🔴"
    return (
        f"{icon} <b>{info['direction']} {sym} ({tf})</b>\n"
        f"Entry: <code>{fmt_price(info['symbol'], info['entry'])}</code> | "
        f"SL: <code>{fmt_price(info['symbol'], info['sl'])}</code>\n"
        f"TP1: <code>{fmt_price(info['symbol'], info['tp1'])}</code> | "
        f"TP2: <code>{fmt_price(info['symbol'], info['tp2'])}</code>\n"
        f"RSI: <code>{info['rsi']:.1f}</code> | {candle_utc}\n\n"
        f"{safe_summary}\n\n"
        f"{disclaimer}"
    )


def send_telegram(bot_token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    data = http_post_json(url, payload)
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API error: {data.get('description', 'unknown error')}")


def main() -> None:
    twelve_key = get_env("TWELVE_DATA_API_KEY")
    gemini_key = get_env("GEMINI_API_KEY")
    bot_token = get_env("TELEGRAM_BOT_TOKEN")
    chat_id = get_env("TELEGRAM_CHAT_ID")
    mode = os.environ.get("RUN_MODE", "normal").strip().lower()

    print(f"[INFO] Start | mode={mode} | tf={TIMEFRAME} | utc={datetime.now(timezone.utc).isoformat()}")

    if mode == "test_report":
        candles = fetch_candles(PAIRS[0], twelve_key)
        info = analyze_pair(PAIRS[0], candles)
        summary = generate_ai_summary(info, gemini_key, is_test=True)
        msg = build_message(info, summary, is_test=True)
        send_telegram(bot_token, chat_id, msg)
        print(f"[OK] Test message sent for {PAIRS[0]} | candle_utc={info['candle_time']}")
        return

    state = load_state()
    last_sent = state.get("last_signal_candle", {})
    sent_count = 0

    for idx, symbol in enumerate(PAIRS):
        if idx > 0:
            time.sleep(REQUEST_SPACING_SEC)
        try:
            candles = fetch_candles(symbol, twelve_key)
            info = analyze_pair(symbol, candles)
            print(
                f"[SCAN] {symbol} | candle={info['candle_time']} UTC | "
                f"close={fmt_price(symbol, info['close'])} | RSI={info['rsi']:.1f} | "
                f"signal={info['direction'] or 'NONE'}"
            )
            if not info["direction"]:
                continue
            if last_sent.get(symbol) == info["candle_time"]:
                print(f"[SKIP] Already sent {symbol} at {info['candle_time']} UTC")
                continue

            summary = generate_ai_summary(info, gemini_key, is_test=False)
            msg = build_message(info, summary, is_test=False)
            send_telegram(bot_token, chat_id, msg)

            last_sent[symbol] = info["candle_time"]
            state["last_signal_candle"] = last_sent
            save_state(state)
            sent_count += 1
            time.sleep(1.5)
        except Exception as exc:
            print(f"[ERROR] Failed {symbol}: {exc}", file=sys.stderr)

    print(f"[DONE] Signals sent: {sent_count}")


if __name__ == "__main__":
    main()
