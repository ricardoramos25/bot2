import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import re
import xml.etree.ElementTree as ET
from openai import OpenAI

BINANCE_SPOT_API = "https://api.binance.com"
BINANCE_FUTURES_API = "https://fapi.binance.com"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Integraciones de API (puedes reemplazarlas cuando quieras).
HYBLOCK_API_KEY = ""
DEEPSEEK_API_KEY = ""
HYBLOCK_API_URL = ""
ECONOMIC_CALENDAR_XML = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""


st.set_page_config(page_title="BTC AI Quant Analyzer", layout="wide")
st.title("BTC AI Quant Analyzer")


if "symbol_sel" not in st.session_state:
    st.session_state["symbol_sel"] = "BTCUSDT"
if "temporalidades_sel" not in st.session_state:
    st.session_state["temporalidades_sel"] = ["15m", "1h", "4h"]
if "tf_grafico_sel" not in st.session_state:
    st.session_state["tf_grafico_sel"] = "15m"
if "modelo_sel" not in st.session_state:
    st.session_state["modelo_sel"] = "deepseek-reasoner"
if "deepseek_key_input" not in st.session_state:
    st.session_state["deepseek_key_input"] = DEEPSEEK_API_KEY
if "hyblock_key_input" not in st.session_state:
    st.session_state["hyblock_key_input"] = HYBLOCK_API_KEY
if "hyblock_url_input" not in st.session_state:
    st.session_state["hyblock_url_input"] = HYBLOCK_API_URL
if "calendar_url_input" not in st.session_state:
    st.session_state["calendar_url_input"] = ECONOMIC_CALENDAR_XML
if "precio_usuario_input" not in st.session_state:
    st.session_state["precio_usuario_input"] = 95000.0
if "telegram_token_input" not in st.session_state:
    st.session_state["telegram_token_input"] = TELEGRAM_BOT_TOKEN
if "telegram_chat_id_input" not in st.session_state:
    st.session_state["telegram_chat_id_input"] = TELEGRAM_CHAT_ID
if "telegram_alertas_activas" not in st.session_state:
    st.session_state["telegram_alertas_activas"] = True
if "ultima_alerta_id" not in st.session_state:
    st.session_state["ultima_alerta_id"] = ""


def _get_json(url: str, params: dict | None = None, timeout: int = 10):
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl="45s")
def obtener_datos_tecnicos(symbol: str = "BTCUSDT", interval: str = "1h", limit: int = 220) -> pd.DataFrame:
    data = _get_json(
        f"{BINANCE_FUTURES_API}/fapi/v1/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
    )

    df = pd.DataFrame(
        data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "qav",
            "num_trades",
            "taker_base_vol",
            "taker_quote_vol",
            "ignore",
        ],
    )

    if df.empty:
        raise ValueError(f"Sin datos para {symbol} en {interval}.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["taker_base_vol"] = df["taker_base_vol"].astype(float)

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr"] = df["tr"].rolling(window=14).mean()

    df["bb_mid"] = df["close"].rolling(window=20).mean()
    df["bb_std"] = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_mid"] + (2 * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (2 * df["bb_std"])
    df["bb_width"] = ((df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]) * 100

    # Flujo agresivo: CVD y ratio taker buy/sell.
    df["taker_sell_vol"] = (df["volume"] - df["taker_base_vol"]).clip(lower=0)
    df["delta_vol"] = df["taker_base_vol"] - df["taker_sell_vol"]
    df["cvd"] = df["delta_vol"].cumsum()
    df["taker_buy_sell_ratio"] = df["taker_base_vol"] / df["taker_sell_vol"].replace(0, np.nan)

    return df


@st.cache_data(ttl="30s")
def _agrupar_liquidez(depth_json: dict, factor_bloque: float = 0.0015):
    bids = pd.DataFrame(depth_json.get("bids", []), columns=["price", "qty"], dtype=float)
    asks = pd.DataFrame(depth_json.get("asks", []), columns=["price", "qty"], dtype=float)

    if bids.empty or asks.empty:
        raise ValueError("Binance no devolvio profundidad de mercado.")

    # Bloque dinamico por activo: ~0.15% del precio actual para agrupar liquidez.
    best_bid = float(bids["price"].max())
    best_ask = float(asks["price"].min())
    precio_ref = (best_bid + best_ask) / 2 if best_bid > 0 and best_ask > 0 else float(bids["price"].median())
    bloque = max(precio_ref * factor_bloque, 0.01)

    decimales = 0
    if bloque < 1:
        decimales = min(6, int(np.ceil(-np.log10(bloque))) + 1)

    bids["zona"] = (np.floor(bids["price"] / bloque) * bloque).round(decimales)
    asks["zona"] = (np.floor(asks["price"] / bloque) * bloque).round(decimales)

    top_bids = bids.groupby("zona")["qty"].sum().sort_values(ascending=False).head(6)
    top_asks = asks.groupby("zona")["qty"].sum().sort_values(ascending=False).head(6)

    asks_total = asks["qty"].sum()
    ratio_ob = round((bids["qty"].sum() / asks_total), 2) if asks_total else 0.0

    return {
        "top_bids": top_bids,
        "top_asks": top_asks,
        "ratio": ratio_ob,
        "precio_ref": precio_ref,
        "bloque": bloque,
    }


@st.cache_data(ttl="30s")
def obtener_spot_y_futuros_liquidez(symbol: str = "BTCUSDT", factor_bloque: float = 0.0015):
    depth_spot = _get_json(
        f"{BINANCE_SPOT_API}/api/v3/depth",
        params={"symbol": symbol, "limit": 500},
    )
    depth = _get_json(
        f"{BINANCE_FUTURES_API}/fapi/v1/depth",
        params={"symbol": symbol, "limit": 500},
    )

    spot = _agrupar_liquidez(depth_spot, factor_bloque=factor_bloque)
    futures = _agrupar_liquidez(depth, factor_bloque=factor_bloque)

    ratio_spot = spot["ratio"]
    ratio_fut = futures["ratio"]

    confirmacion = "NEUTRAL"
    if ratio_spot >= 1.05 and ratio_fut >= 1.05:
        confirmacion = "LONG"
    elif ratio_spot <= 0.95 and ratio_fut <= 0.95:
        confirmacion = "SHORT"

    spoofing = "NONE"
    if ratio_fut <= 0.9 and ratio_spot >= 1.05:
        spoofing = "BULLISH_SPOOF"
    elif ratio_fut >= 1.1 and ratio_spot <= 0.95:
        spoofing = "BEARISH_SPOOF"

    funding = 0.0
    open_interest = 0.0
    try:
        prem = _get_json(
            f"{BINANCE_FUTURES_API}/fapi/v1/premiumIndex",
            params={"symbol": symbol},
            timeout=8,
        )
        funding = round(float(prem.get("lastFundingRate", 0.0)) * 100, 4)

        oi_data = _get_json(
            f"{BINANCE_FUTURES_API}/fapi/v1/openInterest",
            params={"symbol": symbol},
            timeout=8,
        )
        open_interest = round(float(oi_data.get("openInterest", 0.0)), 2)
    except Exception:
        pass

    return {
        "spot": spot,
        "futures": futures,
        "ratio_spot": ratio_spot,
        "ratio_fut": ratio_fut,
        "confirmacion": confirmacion,
        "spoofing": spoofing,
        "funding": funding,
        "open_interest": open_interest,
    }


@st.cache_data(ttl="10m")
def obtener_noticias():
    try:
        fg = _get_json("https://api.alternative.me/fng/", params={"limit": 1}, timeout=8)["data"][0]
        fg_texto = f"{fg['value']}/100 ({fg['value_classification']})"
    except Exception:
        fg_texto = "N/D"

    try:
        news = _get_json(
            "https://min-api.cryptocompare.com/data/v2/news/",
            params={"lang": "EN"},
            timeout=8,
        )
        titulares = [item.get("title", "(sin titulo)") for item in news.get("Data", [])[:5]]
        if not titulares:
            titulares = ["Sin titulares disponibles."]
    except Exception:
        titulares = ["Sin titulares disponibles."]

    return fg_texto, titulares


@st.cache_data(ttl="15m")
def obtener_contexto_macro_influencers(calendar_url: str) -> dict:
    macro_eventos = []
    titulares_influyentes = []

    # 1) Macro: calendario economico (XML)
    try:
        xml_text = requests.get(calendar_url, timeout=12).text
        root = ET.fromstring(xml_text)
        items = root.findall(".//item")

        for item in items:
            title = (item.findtext("title") or "").strip()
            country = (item.findtext("country") or "").strip().upper()
            impact = (item.findtext("impact") or item.findtext("importance") or "").strip()
            date_txt = (item.findtext("date") or item.findtext("pubDate") or "").strip()

            texto = f"{title} {impact}".lower()
            if country in {"USD", "EUR", "JPY", "CNY"} and (
                "high" in texto or "fomc" in texto or "cpi" in texto or "nfp" in texto or "pce" in texto
            ):
                macro_eventos.append(f"{date_txt} | {country} | {title} | impacto: {impact or 'N/D'}")

        macro_eventos = macro_eventos[:8]
    except Exception:
        macro_eventos = ["No se pudo leer calendario macro."]

    # 2) Noticias/chismes influyentes (RSS de Google News)
    try:
        rss_url = (
            "https://news.google.com/rss/search?"
            "q=Bitcoin%20OR%20crypto%20Elon%20Musk%20BlackRock%20MicroStrategy%20Fed%20SEC"
            "&hl=en-US&gl=US&ceid=US:en"
        )
        rss_text = requests.get(rss_url, timeout=12).text
        rss_root = ET.fromstring(rss_text)
        for item in rss_root.findall(".//item")[:12]:
            title = (item.findtext("title") or "").strip()
            if title:
                titulares_influyentes.append(title)
    except Exception:
        titulares_influyentes = ["No se pudieron leer titulares de influyentes."]

    bullish_words = [
        "etf inflow", "approval", "adoption", "accumulat", "buy", "partnership", "treasury",
        "institutional demand", "support", "record inflow",
    ]
    bearish_words = [
        "outflow", "lawsuit", "ban", "hack", "sell", "liquidation", "rejection", "rate hike",
        "regulatory crackdown", "war", "inflation spike", "fear",
    ]

    score_noticias = 0
    for h in titulares_influyentes:
        low = h.lower()
        if any(w in low for w in bullish_words):
            score_noticias += 1
        if any(w in low for w in bearish_words):
            score_noticias -= 1

    if score_noticias >= 2:
        sesgo_noticias = "BULLISH"
    elif score_noticias <= -2:
        sesgo_noticias = "BEARISH"
    else:
        sesgo_noticias = "NEUTRAL"

    riesgo_macro = min(10, len([e for e in macro_eventos if e != "No se pudo leer calendario macro."]))

    return {
        "macro_eventos": macro_eventos,
        "titulares_influyentes": titulares_influyentes[:8],
        "score_noticias": score_noticias,
        "sesgo_noticias": sesgo_noticias,
        "riesgo_macro": riesgo_macro,
    }


def resolver_api_key(api_key_sidebar: str) -> str:
    if api_key_sidebar.strip():
        return api_key_sidebar.strip()

    if DEEPSEEK_API_KEY.strip():
        return DEEPSEEK_API_KEY.strip()

    try:
        return str(st.secrets.get("DEEPSEEK_API_KEY", "")).strip()
    except Exception:
        return ""


def resolver_hyblock_key(api_key_sidebar: str) -> str:
    if api_key_sidebar.strip():
        return api_key_sidebar.strip()

    if HYBLOCK_API_KEY.strip():
        return HYBLOCK_API_KEY.strip()

    try:
        return str(st.secrets.get("HYBLOCK_API_KEY", "")).strip()
    except Exception:
        return ""


def resolver_hyblock_url(url_sidebar: str) -> str:
    if url_sidebar.strip():
        return url_sidebar.strip()

    if HYBLOCK_API_URL.strip():
        return HYBLOCK_API_URL.strip()

    try:
        return str(st.secrets.get("HYBLOCK_API_URL", "")).strip()
    except Exception:
        return ""


def resolver_telegram_token(token_sidebar: str) -> str:
    if token_sidebar.strip():
        return token_sidebar.strip()

    if TELEGRAM_BOT_TOKEN.strip():
        return TELEGRAM_BOT_TOKEN.strip()

    try:
        return str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
    except Exception:
        return ""


def resolver_telegram_chat_id(chat_id_sidebar: str) -> str:
    if chat_id_sidebar.strip():
        return chat_id_sidebar.strip()

    if TELEGRAM_CHAT_ID.strip():
        return TELEGRAM_CHAT_ID.strip()

    try:
        return str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        return ""


def enviar_alerta_telegram(token: str, chat_id: str, texto: str) -> tuple[bool, str]:
    if not token:
        return False, "Token de Telegram vacio"
    if not chat_id:
        return False, "Chat ID de Telegram vacio"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": texto,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }

    try:
        r = requests.post(url, json=payload, timeout=12)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:160]}"
        data = r.json()
        if not data.get("ok", False):
            return False, str(data)
        return True, "OK"
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl="60s")
def obtener_hyblock_contexto(hyblock_url: str, hyblock_key: str) -> dict:
    if not hyblock_url:
        return {"ok": False, "detalle": "HYBLOCK_API_URL vacia", "texto": "N/D"}
    if not hyblock_key:
        return {"ok": False, "detalle": "HYBLOCK_API_KEY vacia", "texto": "N/D"}

    try:
        response = requests.get(
            hyblock_url,
            headers={"x-api-key": hyblock_key},
            timeout=10,
        )

        if response.status_code != 200:
            return {
                "ok": False,
                "detalle": f"HTTP {response.status_code}",
                "texto": response.text[:400],
            }

        raw_text = response.text
        preview = raw_text[:1200]
        try:
            payload = response.json()
            preview = str(payload)[:1200]
        except Exception:
            pass

        return {
            "ok": True,
            "detalle": "OK",
            "texto": preview,
        }
    except Exception as exc:
        return {"ok": False, "detalle": str(exc), "texto": "N/D"}


def _mask_secret(secret: str) -> str:
    if not secret:
        return "(vacio)"
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def probar_integraciones(
    deepseek_key: str,
    hyblock_key: str,
    hyblock_url: str,
    calendar_url: str,
) -> pd.DataFrame:
    resultados = []

    # DeepSeek: prueba ligera de autenticacion con listado de modelos.
    try:
        if not deepseek_key:
            raise ValueError("API key vacia")
        r = requests.get(
            f"{DEEPSEEK_BASE_URL}/models",
            headers={"Authorization": f"Bearer {deepseek_key}"},
            timeout=10,
        )
        ok = r.status_code == 200
        detalle = "OK" if ok else f"HTTP {r.status_code}: {r.text[:120]}"
    except Exception as exc:
        ok = False
        detalle = str(exc)
    resultados.append({"Servicio": "DeepSeek", "Estado": "OK" if ok else "ERROR", "Detalle": detalle})

    # Hyblock: depende de endpoint especifico; se intenta con x-api-key.
    try:
        if not hyblock_url:
            raise ValueError("HYBLOCK_API_URL vacia")
        if not hyblock_key:
            raise ValueError("HYBLOCK_API_KEY vacia")
        r = requests.get(
            hyblock_url,
            headers={"x-api-key": hyblock_key},
            timeout=10,
        )
        ok = r.status_code in (200, 201)
        detalle = "OK" if ok else f"HTTP {r.status_code}: {r.text[:120]}"
    except Exception as exc:
        ok = False
        detalle = str(exc)
    resultados.append({"Servicio": "Hyblock", "Estado": "OK" if ok else "ERROR", "Detalle": detalle})

    # Calendario economico XML.
    try:
        r = requests.get(calendar_url, timeout=10)
        ok = r.status_code == 200 and "<" in r.text[:200]
        detalle = "OK" if ok else f"HTTP {r.status_code}: respuesta no XML valida"
    except Exception as exc:
        ok = False
        detalle = str(exc)
    resultados.append({"Servicio": "Economic Calendar XML", "Estado": "OK" if ok else "ERROR", "Detalle": detalle})

    return pd.DataFrame(resultados)


def calcular_snapshot(df: pd.DataFrame) -> dict:
    close = float(df["close"].iloc[-1])
    ema20 = float(df["ema_20"].iloc[-1])
    ema50 = float(df["ema_50"].iloc[-1])
    ema200 = float(df["ema_200"].iloc[-1])
    rsi = float(df["rsi"].iloc[-1])
    atr = float(df["atr"].iloc[-1])
    bb_up = float(df["bb_upper"].iloc[-1])
    bb_mid = float(df["bb_mid"].iloc[-1])
    bb_low = float(df["bb_lower"].iloc[-1])
    delta_vol = float(df["delta_vol"].iloc[-1])
    cvd = float(df["cvd"].iloc[-1])
    ratio_taker = float(df["taker_buy_sell_ratio"].iloc[-1]) if pd.notna(df["taker_buy_sell_ratio"].iloc[-1]) else 1.0
    cvd_trend = float((df["cvd"].iloc[-1] - df["cvd"].iloc[-10])) if len(df) >= 10 else 0.0
    atr_media_25 = float(df["atr"].tail(25).mean()) if len(df) >= 25 else float(df["atr"].mean())
    bb_width_actual = float(df["bb_width"].iloc[-1]) if pd.notna(df["bb_width"].iloc[-1]) else 0.0
    bb_width_media_25 = float(df["bb_width"].tail(25).mean()) if len(df) >= 25 else float(df["bb_width"].mean())

    ratio_vol = float(atr / atr_media_25) if atr_media_25 > 0 else 1.0
    ratio_bb = float(bb_width_actual / bb_width_media_25) if bb_width_media_25 > 0 else 1.0
    alta_volatilidad = bool(ratio_vol >= 1.45 or ratio_bb >= 1.55)

    if bb_up > bb_low:
        pct_b = float(((close - bb_low) / (bb_up - bb_low)) * 100)
    else:
        pct_b = 50.0

    score = 0
    if close > ema20 > ema50:
        score += 2
    elif close < ema20 < ema50:
        score -= 2

    if close > ema200:
        score += 1
    elif close < ema200:
        score -= 1

    if rsi < 35:
        score += 1
    elif rsi > 65:
        score -= 1

    if pct_b < 25:
        score += 1
    elif pct_b > 75:
        score -= 1

    if ratio_taker > 1.05 and delta_vol > 0:
        score += 1
    elif ratio_taker < 0.95 and delta_vol < 0:
        score -= 1

    sesgo = "LONG" if score > 0 else "SHORT" if score < 0 else "NEUTRAL"

    return {
        "close": close,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi": rsi,
        "atr": atr,
        "bb_up": bb_up,
        "bb_mid": bb_mid,
        "bb_low": bb_low,
        "pct_b": pct_b,
        "delta_vol": delta_vol,
        "cvd": cvd,
        "cvd_trend": cvd_trend,
        "taker_ratio": ratio_taker,
        "ratio_vol": ratio_vol,
        "ratio_bb": ratio_bb,
        "alta_volatilidad": alta_volatilidad,
        "score": score,
        "sesgo": sesgo,
    }


def sugerir_entradas(
    precio_actual: float,
    snapshot_ref: dict,
    top_bids: pd.Series,
    top_asks: pd.Series,
    modo_alta_volatilidad: bool = False,
) -> dict:
    atr = snapshot_ref["atr"] if snapshot_ref["atr"] > 0 else max(precio_actual * 0.005, 50)

    if modo_alta_volatilidad:
        ema_ref = snapshot_ref["ema50"]
        mult_espera = 0.85
        mult_sl = 2.1
        mult_tp = 3.8
    else:
        ema_ref = snapshot_ref["ema20"]
        mult_espera = 0.5
        mult_sl = 1.2
        mult_tp = 1.8

    zonas_bid_debajo = [float(z) for z in top_bids.index if float(z) < precio_actual]
    zonas_ask_encima = [float(z) for z in top_asks.index if float(z) > precio_actual]

    muro_compra = max(zonas_bid_debajo) if zonas_bid_debajo else np.nan
    muro_venta = min(zonas_ask_encima) if zonas_ask_encima else np.nan

    candidatos_long = [snapshot_ref["bb_low"], ema_ref]
    if not np.isnan(muro_compra):
        candidatos_long.append(muro_compra)
    candidatos_long = [x for x in candidatos_long if x < precio_actual]
    entrada_long_espera = max(candidatos_long) if candidatos_long else (precio_actual - mult_espera * atr)

    candidatos_short = [snapshot_ref["bb_up"], ema_ref]
    if not np.isnan(muro_venta):
        candidatos_short.append(muro_venta)
    candidatos_short = [x for x in candidatos_short if x > precio_actual]
    entrada_short_espera = min(candidatos_short) if candidatos_short else (precio_actual + mult_espera * atr)

    return {
        "long_espera": round(float(entrada_long_espera), 2),
        "long_invalidacion": round(float(entrada_long_espera - mult_sl * atr), 2),
        "long_obj1": round(float(entrada_long_espera + mult_tp * atr), 2),
        "short_espera": round(float(entrada_short_espera), 2),
        "short_invalidacion": round(float(entrada_short_espera + mult_sl * atr), 2),
        "short_obj1": round(float(entrada_short_espera - mult_tp * atr), 2),
    }


def calcular_confianza_confluencia(
    df_resumen: pd.DataFrame,
    direccion: str,
    ratio_spot: float,
    ratio_fut: float,
    spoofing: str,
    funding: float,
    score_noticias: int,
    riesgo_macro: int,
    modo_alta_volatilidad: bool,
    sesgo_diario: str,
) -> tuple[float, dict]:
    df_eval = df_resumen
    if modo_alta_volatilidad and "Temporalidad" in df_resumen.columns:
        df_eval = df_resumen[~df_resumen["Temporalidad"].isin(["5m", "15m"])]
        if df_eval.empty:
            df_eval = df_resumen

    total = max(len(df_eval), 1)
    fav = int((df_eval["Sesgo"] == direccion).sum())
    contra = int((df_eval["Sesgo"] != direccion).sum())

    # Base por alineacion de temporalidades.
    score = 45 + (fav / total) * 35 - (contra / total) * 10

    # Ajuste por order book Spot + Futuros por separado.
    if direccion == "LONG":
        if ratio_spot >= 1.05:
            score += 6
        elif ratio_spot < 0.95:
            score -= 6

        if ratio_fut >= 1.05:
            score += 4
        elif ratio_fut < 0.95:
            score -= 4

        if spoofing == "BULLISH_SPOOF":
            score += 4
        elif spoofing == "BEARISH_SPOOF":
            score -= 4
    else:
        if ratio_spot <= 0.95:
            score += 6
        elif ratio_spot > 1.05:
            score -= 6

        if ratio_fut <= 0.95:
            score += 4
        elif ratio_fut > 1.05:
            score -= 4

        if spoofing == "BEARISH_SPOOF":
            score += 4
        elif spoofing == "BULLISH_SPOOF":
            score -= 4

    # Ajuste por funding (contrarian suave).
    if direccion == "LONG" and funding < 0:
        score += 4
    if direccion == "LONG" and funding > 0.03:
        score -= 4
    if direccion == "SHORT" and funding > 0:
        score += 4
    if direccion == "SHORT" and funding < -0.03:
        score -= 4

    # Ajuste por titulares influyentes (chisme/newsflow) acorde a direccion.
    if direccion == "LONG":
        score += max(-8, min(8, score_noticias * 2))
    else:
        score += max(-8, min(8, -score_noticias * 2))

    # Riesgo macro alto reduce confianza operativa.
    if riesgo_macro >= 6:
        score -= 6
    elif riesgo_macro >= 3:
        score -= 3

    # Veto estructural diario y exigencia adicional en regimen volatil.
    if sesgo_diario and sesgo_diario != direccion:
        score -= 12
    if modo_alta_volatilidad:
        score -= 5

    confianza = float(max(0, min(99, round(score, 1))))
    detalle = {
        "favorables": fav,
        "totales": total,
        "ratio_spot": ratio_spot,
        "ratio_fut": ratio_fut,
        "spoofing": spoofing,
        "funding": funding,
        "score_noticias": score_noticias,
        "riesgo_macro": riesgo_macro,
        "modo_alta_volatilidad": modo_alta_volatilidad,
        "sesgo_diario": sesgo_diario,
        "temporalidades_consideradas": total,
    }
    return confianza, detalle


def extraer_confianza_modelo(texto: str) -> float | None:
    match = re.search(r"(\d{1,2}|100)\s*%", texto)
    if not match:
        return None
    try:
        valor = float(match.group(1))
        return max(0.0, min(100.0, valor))
    except Exception:
        return None


def generar_analisis_deepseek(api_key: str, modelo: str, prompt: str) -> str:
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
    response = client.chat.completions.create(
        model=modelo,
        messages=[
            {
                "role": "system",
                "content": "Eres un analista cuantitativo de mercados cripto. Responde en espanol claro y accionable.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content or "No hubo respuesta del modelo."


def calcular_probabilidades(long_conf: float, short_conf: float) -> tuple[float, float]:
    total = max(long_conf + short_conf, 0.0001)
    prob_long = round((long_conf / total) * 100, 1)
    prob_short = round(100 - prob_long, 1)
    return prob_long, prob_short


def construir_plan_operativo(
    direccion_sugerida: str,
    entradas: dict,
    confianza_confluencia: float,
    umbral_confianza: int,
) -> dict:
    if direccion_sugerida == "LONG":
        entrada = float(entradas["long_espera"])
        invalidacion = float(entradas["long_invalidacion"])
        objetivo = float(entradas["long_obj1"])
    else:
        entrada = float(entradas["short_espera"])
        invalidacion = float(entradas["short_invalidacion"])
        objetivo = float(entradas["short_obj1"])

    riesgo = abs(entrada - invalidacion)
    recompensa = abs(objetivo - entrada)
    rr = round((recompensa / riesgo), 2) if riesgo > 0 else np.nan

    accion = "ENTRAR" if confianza_confluencia >= umbral_confianza else "ESPERAR"
    return {
        "accion": accion,
        "entrada": entrada,
        "invalidacion": invalidacion,
        "objetivo": objetivo,
        "rr": rr,
    }


with st.sidebar:
    st.header("Configuracion")

    symbol = st.selectbox("Par", ["BTCUSDT", "ETHUSDT", "SOLUSDT"], key="symbol_sel")

    temporalidades = st.multiselect(
        "Temporalidades para analisis simultaneo",
        ["5m", "15m", "1h", "4h", "1d"],
        key="temporalidades_sel",
    )
    st.caption("Nota: el analisis de temporalidad diaria (1D) se incluye siempre.")

    if not temporalidades:
        st.warning("Selecciona al menos una temporalidad.")

    tf_opciones = temporalidades if temporalidades else ["1h"]
    if st.session_state["tf_grafico_sel"] not in tf_opciones:
        st.session_state["tf_grafico_sel"] = tf_opciones[0]

    tf_grafico = st.selectbox(
        "Temporalidad del grafico",
        tf_opciones,
        key="tf_grafico_sel",
    )

    modelo = st.selectbox("Modelo IA", ["deepseek-reasoner", "deepseek-chat"], key="modelo_sel")

    st.divider()
    st.subheader("API de DeepSeek")
    api_key_sidebar = st.text_input(
        "API key (opcional si ya esta integrada arriba)",
        type="password",
        key="deepseek_key_input",
        placeholder="sk-...",
    )

    st.divider()
    st.subheader("API de Hyblock")
    hyblock_key_sidebar = st.text_input(
        "HYBLOCK API key",
        type="password",
        key="hyblock_key_input",
        placeholder="Pega tu key",
    )
    hyblock_url_sidebar = st.text_input(
        "HYBLOCK API URL",
        key="hyblock_url_input",
        placeholder="https://api.hyblockcapital.com/tu-endpoint",
    )

    st.divider()
    st.subheader("Economic Calendar")
    calendar_url_sidebar = st.text_input(
        "XML URL",
        key="calendar_url_input",
    )

    st.divider()
    st.subheader("Alertas Telegram")
    telegram_token_sidebar = st.text_input(
        "Bot Token",
        type="password",
        key="telegram_token_input",
        placeholder="Token de BotFather",
    )
    telegram_chat_id_sidebar = st.text_input(
        "Chat ID",
        key="telegram_chat_id_input",
        placeholder="Ej: 8796347511",
    )
    telegram_alertas_activas = st.toggle(
        "Enviar alerta cuando setup ideal",
        key="telegram_alertas_activas",
    )

    probar_apis = st.button("Probar integraciones API", width="stretch")

    st.divider()
    st.subheader("Evaluar precio")
    umbral_confianza = st.slider("Umbral minimo de confianza (%)", min_value=70, max_value=95, value=80, step=1)
    precio_usuario = st.number_input(
        "Tu precio de espera (USD)",
        min_value=100.0,
        max_value=1000000.0,
        key="precio_usuario_input",
        step=50.0,
    )

    ejecutar = st.button("Analizar", type="primary", width="stretch")


if probar_apis:
    deepseek_key_prueba = resolver_api_key(api_key_sidebar)
    hyblock_key_prueba = resolver_hyblock_key(hyblock_key_sidebar)
    hyblock_url_prueba = resolver_hyblock_url(hyblock_url_sidebar)
    calendar_url_prueba = calendar_url_sidebar.strip() or ECONOMIC_CALENDAR_XML

    with st.spinner("Probando conexiones API..."):
        estado_df = probar_integraciones(
            deepseek_key=deepseek_key_prueba,
            hyblock_key=hyblock_key_prueba,
            hyblock_url=hyblock_url_prueba,
            calendar_url=calendar_url_prueba,
        )

    st.subheader("Estado de integraciones")
    st.dataframe(estado_df, hide_index=True)
    st.caption(
        "Keys cargadas: "
        f"DeepSeek {_mask_secret(deepseek_key_prueba)} | "
        f"Hyblock {_mask_secret(hyblock_key_prueba)}"
    )


if ejecutar:
    if not temporalidades:
        st.error("Debes seleccionar al menos una temporalidad.")
        st.stop()

    api_key = resolver_api_key(api_key_sidebar)
    if not api_key:
        st.error("No hay API key disponible. Ponla en DEEPSEEK_API_KEY o en la barra lateral.")
        st.stop()

    # 15m, 1H, 4H y 1D se agregan siempre para confluencia y contexto estructural.
    temporalidades_analisis = list(dict.fromkeys([*temporalidades, "15m", "1h", "4h", "1d"]))

    try:
        with st.spinner("Cargando datos multi-temporalidad, liquidez y noticias..."):
            dfs_por_tf = {tf: obtener_datos_tecnicos(symbol=symbol, interval=tf) for tf in temporalidades_analisis}
            snapshots = {tf: calcular_snapshot(df_tf) for tf, df_tf in dfs_por_tf.items()}

            tf_inicial = tf_grafico
            modo_plazo_amplio = bool(snapshots[tf_inicial]["alta_volatilidad"])
            tf_efectivo = tf_inicial
            if modo_plazo_amplio:
                tf_efectivo = "1d" if bool(snapshots["4h"]["alta_volatilidad"]) else "4h"

            factor_bloque = 0.0045 if modo_plazo_amplio else 0.0015

            liquidez = obtener_spot_y_futuros_liquidez(symbol=symbol, factor_bloque=factor_bloque)
            top_bids = liquidez["futures"]["top_bids"]
            top_asks = liquidez["futures"]["top_asks"]
            ratio_spot = liquidez["ratio_spot"]
            ratio_fut = liquidez["ratio_fut"]
            confirmacion_orderbook = liquidez["confirmacion"]
            spoofing = liquidez["spoofing"]
            funding = liquidez["funding"]
            open_interest = liquidez["open_interest"]
            fg_texto, titulares = obtener_noticias()
            contexto_macro = obtener_contexto_macro_influencers(calendar_url_sidebar.strip() or ECONOMIC_CALENDAR_XML)
            hyblock_key = resolver_hyblock_key(hyblock_key_sidebar)
            hyblock_url = resolver_hyblock_url(hyblock_url_sidebar)
            hyblock_contexto = obtener_hyblock_contexto(hyblock_url=hyblock_url, hyblock_key=hyblock_key)

            snapshot_ref = snapshots[tf_efectivo]
            precio_actual = snapshot_ref["close"]
            entradas = sugerir_entradas(
                precio_actual,
                snapshot_ref,
                top_bids,
                top_asks,
                modo_alta_volatilidad=modo_plazo_amplio,
            )

            precio_objetivo = float(precio_usuario)
            diferencia_pct = round(((precio_objetivo - precio_actual) / precio_actual) * 100, 2)

    except Exception as exc:
        st.error(f"Error al cargar datos: {exc}")
        st.stop()

    filas_resumen = []
    for tf in temporalidades_analisis:
        snap = snapshots[tf]
        filas_resumen.append(
            {
                "Temporalidad": tf,
                "Sesgo": snap["sesgo"],
                "Score": snap["score"],
                "Precio": round(snap["close"], 2),
                "RSI": round(snap["rsi"], 2),
                "%B": round(snap["pct_b"], 1),
                "Delta Vol": round(snap["delta_vol"], 2),
                "CVD trend": round(snap["cvd_trend"], 2),
                "Taker B/S": round(snap["taker_ratio"], 3),
                "EMA20": round(snap["ema20"], 2),
                "EMA50": round(snap["ema50"], 2),
                "EMA200": round(snap["ema200"], 2),
                "Alta Vol": "SI" if snap["alta_volatilidad"] else "NO",
            }
        )

    df_resumen = pd.DataFrame(filas_resumen)
    long_count = int((df_resumen["Sesgo"] == "LONG").sum())
    short_count = int((df_resumen["Sesgo"] == "SHORT").sum())
    neutral_count = int((df_resumen["Sesgo"] == "NEUTRAL").sum())

    sesgo_general = "LONG" if long_count > short_count else "SHORT" if short_count > long_count else "NEUTRAL"
    sesgo_diario = snapshots["1d"]["sesgo"]
    confianza_long, detalle_long = calcular_confianza_confluencia(
        df_resumen,
        "LONG",
        ratio_spot,
        ratio_fut,
        spoofing,
        funding,
        score_noticias=contexto_macro["score_noticias"],
        riesgo_macro=contexto_macro["riesgo_macro"],
        modo_alta_volatilidad=modo_plazo_amplio,
        sesgo_diario=sesgo_diario,
    )
    confianza_short, detalle_short = calcular_confianza_confluencia(
        df_resumen,
        "SHORT",
        ratio_spot,
        ratio_fut,
        spoofing,
        funding,
        score_noticias=contexto_macro["score_noticias"],
        riesgo_macro=contexto_macro["riesgo_macro"],
        modo_alta_volatilidad=modo_plazo_amplio,
        sesgo_diario=sesgo_diario,
    )
    direccion_sugerida = "LONG" if confianza_long >= confianza_short else "SHORT"
    confianza_confluencia = max(confianza_long, confianza_short)
    detalle_conf = detalle_long if direccion_sugerida == "LONG" else detalle_short
    prob_long, prob_short = calcular_probabilidades(confianza_long, confianza_short)
    plan_operativo = construir_plan_operativo(
        direccion_sugerida=direccion_sugerida,
        entradas=entradas,
        confianza_confluencia=confianza_confluencia,
        umbral_confianza=umbral_confianza,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Precio actual", f"${precio_actual:,.2f}")
    c2.metric("Direccion sugerida", direccion_sugerida)
    c3.metric("Temporalidades LONG", str(long_count))
    c4.metric("Temporalidades SHORT", str(short_count))
    c5.metric("Confianza cuant", f"{confianza_confluencia}%")

    if modo_plazo_amplio:
        st.warning(
            f"Modo Plazo Amplio por Alta Volatilidad activado. "
            f"Temporalidad inicial: {tf_inicial} -> temporalidad efectiva: {tf_efectivo}."
        )

    st.subheader("Decision puntual")
    d1, d2, d3 = st.columns(3)
    d1.metric("Probabilidad LONG", f"{prob_long}%")
    d2.metric("Probabilidad SHORT", f"{prob_short}%")
    d3.metric("Accion sugerida", plan_operativo["accion"])

    if plan_operativo["accion"] == "ENTRAR":
        st.success(
            f"{direccion_sugerida}: entrada ${plan_operativo['entrada']:,.2f} | "
            f"invalidacion ${plan_operativo['invalidacion']:,.2f} | "
            f"objetivo 1 ${plan_operativo['objetivo']:,.2f} | "
            f"R:R {plan_operativo['rr']}"
        )
    else:
        st.warning(
            f"Esperar: {direccion_sugerida} aun no supera el umbral ({umbral_confianza}%). "
            f"Nivel de interes: ${plan_operativo['entrada']:,.2f} | "
            f"invalidacion ${plan_operativo['invalidacion']:,.2f} | "
            f"objetivo 1 ${plan_operativo['objetivo']:,.2f} | "
            f"R:R {plan_operativo['rr']}"
        )

    st.caption(
        f"Confianza LONG {confianza_long}% | SHORT {confianza_short}% | "
        f"Prob LONG {prob_long}% | Prob SHORT {prob_short}% | "
        f"OB Spot {ratio_spot}x | OB Fut {ratio_fut}x | spoof {spoofing} | "
        f"noticias {contexto_macro['sesgo_noticias']} | bloque_liquidez {factor_bloque * 100:.2f}%"
    )

    m1, m2 = st.columns(2)
    m1.metric("Sesgo noticias influyentes", contexto_macro["sesgo_noticias"])
    m2.metric("Riesgo macro (0-10)", str(contexto_macro["riesgo_macro"]))

    v1, v2, v3 = st.columns(3)
    v1.metric(f"Delta volumen ({tf_efectivo})", f"{snapshot_ref['delta_vol']:.2f}")
    v2.metric(f"CVD actual ({tf_efectivo})", f"{snapshot_ref['cvd']:.2f}")
    v3.metric(f"Taker Buy/Sell ({tf_efectivo})", f"{snapshot_ref['taker_ratio']:.3f}")

    ob1, ob2, ob3 = st.columns(3)
    ob1.metric("Ratio Order Book Spot", f"{ratio_spot}x")
    ob2.metric("Ratio Order Book Futuros", f"{ratio_fut}x")
    ob3.metric("Lectura Spot+Fut", f"{confirmacion_orderbook} / {spoofing}")

    st.caption(f"Hyblock: {hyblock_contexto['detalle']}")

    if confianza_confluencia < umbral_confianza:
        st.warning(
            f"La confianza de la direccion sugerida ({confianza_confluencia}%) esta por debajo del umbral ({umbral_confianza}%). "
            "Sugerencia: esperar mejor confluencia antes de entrar."
        )

    st.subheader("Resumen multi-temporalidad")
    st.dataframe(df_resumen, hide_index=True)

    # Confluencia operativa de intradia para mejorar precision de entrada.
    sesgo_15m = snapshots["15m"]["sesgo"]
    sesgo_1h = snapshots["1h"]["sesgo"]
    sesgo_4h = snapshots["4h"]["sesgo"]
    tfs_alineadas = sesgo_15m == sesgo_1h == sesgo_4h and sesgo_15m in {"LONG", "SHORT"}
    direccion_tfs = sesgo_15m if tfs_alineadas else "MIXTO"

    ratio_ok = (
        (direccion_tfs == "LONG" and ratio_spot >= 1.0 and ratio_fut >= 1.0)
        or (direccion_tfs == "SHORT" and ratio_spot <= 1.0 and ratio_fut <= 1.0)
    )
    flujo_ok = (
        (direccion_tfs == "LONG" and snapshot_ref["cvd_trend"] > 0 and snapshot_ref["taker_ratio"] >= 1.0)
        or (direccion_tfs == "SHORT" and snapshot_ref["cvd_trend"] < 0 and snapshot_ref["taker_ratio"] <= 1.0)
    )
    diario_ok = sesgo_diario == direccion_tfs if direccion_tfs in {"LONG", "SHORT"} else False
    cuant_ok = confianza_confluencia >= umbral_confianza
    direccion_ok = direccion_tfs == direccion_sugerida if direccion_tfs in {"LONG", "SHORT"} else False

    checklist_ok = sum([tfs_alineadas, direccion_ok, cuant_ok, diario_ok, ratio_ok, flujo_ok])
    setup_listo = checklist_ok >= 5 and tfs_alineadas

    st.subheader("Confluencia 15m + 1h + 4h")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("15m", sesgo_15m)
    a2.metric("1h", sesgo_1h)
    a3.metric("4h", sesgo_4h)
    a4.metric("Alineacion", "SI" if tfs_alineadas else "NO")

    st.caption(
        f"Checklist trade certero: {checklist_ok}/6 | "
        f"Direccion TFs: {direccion_tfs} | Direccion cuant: {direccion_sugerida} | TF efectiva: {tf_efectivo}"
    )

    if setup_listo:
        st.success(
            f"SETUP LISTO ({direccion_tfs}): entrada ${plan_operativo['entrada']:,.2f} | "
            f"SL ${plan_operativo['invalidacion']:,.2f} | TP1 ${plan_operativo['objetivo']:,.2f} | "
            f"R:R {plan_operativo['rr']}"
        )

        telegram_token = resolver_telegram_token(telegram_token_sidebar)
        telegram_chat_id = resolver_telegram_chat_id(telegram_chat_id_sidebar)
        alerta_id = (
            f"{symbol}|{direccion_tfs}|{tf_efectivo}|{plan_operativo['entrada']}|"
            f"{plan_operativo['invalidacion']}|{plan_operativo['objetivo']}"
        )

        if telegram_alertas_activas and plan_operativo["accion"] == "ENTRAR":
            if st.session_state.get("ultima_alerta_id", "") != alerta_id:
                alerta_txt = (
                    "*ALERTA SETUP IDEAL*\n"
                    f"Par: {symbol}\n"
                    f"Direccion: {direccion_tfs}\n"
                    f"TF efectiva: {tf_efectivo}\n"
                    f"Confianza: {confianza_confluencia}%\n"
                    f"Checklist: {checklist_ok}/6\n"
                    f"Entrada: ${plan_operativo['entrada']:,.2f}\n"
                    f"SL: ${plan_operativo['invalidacion']:,.2f}\n"
                    f"TP1: ${plan_operativo['objetivo']:,.2f}\n"
                    f"R:R: {plan_operativo['rr']}\n"
                    f"Alta volatilidad: {'SI' if modo_plazo_amplio else 'NO'}"
                )
                ok_tg, detalle_tg = enviar_alerta_telegram(telegram_token, telegram_chat_id, alerta_txt)
                if ok_tg:
                    st.session_state["ultima_alerta_id"] = alerta_id
                    st.caption("Telegram: alerta enviada correctamente.")
                else:
                    st.warning(f"Telegram: no se pudo enviar alerta ({detalle_tg}).")
            else:
                st.caption("Telegram: alerta ya enviada para este mismo setup.")
    else:
        faltantes = []
        if not tfs_alineadas:
            faltantes.append("alineacion 15m/1h/4h")
        if tfs_alineadas and not direccion_ok:
            faltantes.append("coincidencia con direccion cuant")
        if not cuant_ok:
            faltantes.append("confianza cuant")
        if not diario_ok:
            faltantes.append("confirmacion diaria")
        if not ratio_ok:
            faltantes.append("confirmacion de order book")
        if not flujo_ok:
            faltantes.append("flujo CVD/Taker")

        st.warning(
            "SETUP AUN NO OPTIMO. Esperar confirmacion en: " + ", ".join(faltantes)
        )

    detalle_alineacion = pd.DataFrame(
        [
            {
                "Temporalidad": "15m",
                "Sesgo": snapshots["15m"]["sesgo"],
                "Score": snapshots["15m"]["score"],
                "RSI": round(snapshots["15m"]["rsi"], 2),
                "CVD trend": round(snapshots["15m"]["cvd_trend"], 2),
                "Taker B/S": round(snapshots["15m"]["taker_ratio"], 3),
            },
            {
                "Temporalidad": "1h",
                "Sesgo": snapshots["1h"]["sesgo"],
                "Score": snapshots["1h"]["score"],
                "RSI": round(snapshots["1h"]["rsi"], 2),
                "CVD trend": round(snapshots["1h"]["cvd_trend"], 2),
                "Taker B/S": round(snapshots["1h"]["taker_ratio"], 3),
            },
            {
                "Temporalidad": "4h",
                "Sesgo": snapshots["4h"]["sesgo"],
                "Score": snapshots["4h"]["score"],
                "RSI": round(snapshots["4h"]["rsi"], 2),
                "CVD trend": round(snapshots["4h"]["cvd_trend"], 2),
                "Taker B/S": round(snapshots["4h"]["taker_ratio"], 3),
            },
        ]
    )
    st.dataframe(detalle_alineacion, hide_index=True, width="stretch")

    snap_diario = snapshots["1d"]
    st.subheader("Analisis diario (1D)")
    dly1, dly2, dly3, dly4 = st.columns(4)
    dly1.metric("Sesgo diario", snap_diario["sesgo"])
    dly2.metric("RSI diario", f"{snap_diario['rsi']:.2f}")
    dly3.metric("CVD trend diario", f"{snap_diario['cvd_trend']:.2f}")
    dly4.metric("Taker B/S diario", f"{snap_diario['taker_ratio']:.3f}")

    if snap_diario["sesgo"] != direccion_sugerida:
        st.info(
            "La temporalidad diaria no esta alineada con la direccion sugerida. "
            "Considera reducir riesgo o esperar confirmacion."
        )

    st.subheader("Sugerencias de entrada si esperas mejor precio")
    l1, l2, l3 = st.columns(3)
    l1.metric("Entrada LONG sugerida", f"${entradas['long_espera']:,.2f}")
    l2.metric("Invalidacion LONG", f"${entradas['long_invalidacion']:,.2f}")
    l3.metric("Objetivo 1 LONG", f"${entradas['long_obj1']:,.2f}")

    s1, s2, s3 = st.columns(3)
    s1.metric("Entrada SHORT sugerida", f"${entradas['short_espera']:,.2f}")
    s2.metric("Invalidacion SHORT", f"${entradas['short_invalidacion']:,.2f}")
    s3.metric("Objetivo 1 SHORT", f"${entradas['short_obj1']:,.2f}")

    st.info(
        f"Tu precio de espera: ${precio_objetivo:,.2f} ({diferencia_pct}% vs precio actual). "
        f"Direccion sugerida por datos: {direccion_sugerida}. "
        f"TF efectiva: {tf_efectivo}."
    )

    col_chart, col_ob = st.columns([0.7, 0.3])
    df_plot = dfs_por_tf[tf_efectivo]

    with col_chart:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=df_plot["bb_upper"],
                line=dict(color="rgba(173, 216, 230, 0.5)", width=1),
                name="BB Superior",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=df_plot["bb_lower"],
                line=dict(color="rgba(173, 216, 230, 0.5)", width=1),
                fill="tonexty",
                fillcolor="rgba(173, 216, 230, 0.08)",
                name="BB Inferior",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=df_plot["bb_mid"],
                line=dict(color="rgba(255, 255, 255, 0.4)", width=1, dash="dot"),
                name="BB Media",
            )
        )
        fig.add_trace(
            go.Candlestick(
                x=df_plot["timestamp"],
                open=df_plot["open"],
                high=df_plot["high"],
                low=df_plot["low"],
                close=df_plot["close"],
                name=symbol,
            )
        )
        fig.add_trace(go.Scatter(x=df_plot["timestamp"], y=df_plot["ema_20"], line=dict(color="#00f2fe", width=1.2), name="EMA 20"))
        fig.add_trace(go.Scatter(x=df_plot["timestamp"], y=df_plot["ema_50"], line=dict(color="#f7971e", width=1.2), name="EMA 50"))
        fig.add_trace(go.Scatter(x=df_plot["timestamp"], y=df_plot["ema_200"], line=dict(color="#c084fc", width=1.2), name="EMA 200"))

        fig.add_hline(
            y=precio_objetivo,
            line_dash="dash",
            line_color="#ffd700",
            line_width=2,
            annotation_text=f"Precio evaluado: ${precio_objetivo:,.2f}",
            annotation_position="top left",
        )
        fig.update_layout(
            title=f"{symbol} ({tf_efectivo}) con Bollinger + EMAs",
            template="plotly_dark",
            xaxis_rangeslider_visible=False,
            height=460,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig)

    with col_ob:
        fig_ob = go.Figure()
        fig_ob.add_trace(
            go.Bar(
                y=[f"${int(p):,}" for p in top_asks.index],
                x=top_asks.values,
                orientation="h",
                name="Asks",
                marker_color="#ff4b4b",
            )
        )
        fig_ob.add_trace(
            go.Bar(
                y=[f"${int(p):,}" for p in top_bids.index],
                x=top_bids.values,
                orientation="h",
                name="Bids",
                marker_color="#00cc96",
            )
        )
        fig_ob.update_layout(
            title="Pools de liquidez",
            template="plotly_dark",
            height=460,
            margin=dict(l=10, r=10, t=40, b=10),
            barmode="group",
        )
        st.plotly_chart(fig_ob)

    contexto_mtf = "\n".join(
        [
            (
                f"- {tf}: sesgo {snapshots[tf]['sesgo']}, score {snapshots[tf]['score']}, "
                f"RSI {snapshots[tf]['rsi']:.2f}, %B {snapshots[tf]['pct_b']:.1f}, "
                f"EMA20 {snapshots[tf]['ema20']:.2f}, EMA50 {snapshots[tf]['ema50']:.2f}, "
                f"DeltaVol {snapshots[tf]['delta_vol']:.2f}, CVDtrend {snapshots[tf]['cvd_trend']:.2f}, "
                f"TakerB/S {snapshots[tf]['taker_ratio']:.3f}"
            )
            for tf in temporalidades_analisis
        ]
    )

    prompt = f"""
Actua como trader institucional cuantitativo para {symbol}.
Analiza varias temporalidades al mismo tiempo y decide automaticamente si conviene LONG o SHORT.

PRECIO ACTUAL: ${precio_actual:,.2f}
PRECIO EVALUADO DEL USUARIO: ${precio_objetivo:,.2f} ({diferencia_pct}% vs actual)
SESGO GENERAL MULTI-TF: {sesgo_general}
PROBABILIDADES CUANT: LONG {prob_long}% | SHORT {prob_short}%
ACCION SUGERIDA POR MOTOR CUANT: {plan_operativo['accion']} ({direccion_sugerida})

RESUMEN MULTI-TEMPORALIDAD:
{contexto_mtf}

LIQUIDEZ Y DERIVADOS:
- Spot -> Muros compra: {liquidez['spot']['top_bids'].to_dict()}
- Spot -> Muros venta: {liquidez['spot']['top_asks'].to_dict()}
- Spot -> Ratio bids/asks: {ratio_spot}x
- Futuros -> Muros compra: {liquidez['futures']['top_bids'].to_dict()}
- Futuros -> Muros venta: {liquidez['futures']['top_asks'].to_dict()}
- Futuros -> Ratio bids/asks: {ratio_fut}x
- Lectura cruzada Spot+Futuros: confirmacion={confirmacion_orderbook}, spoofing={spoofing}
- Funding rate: {funding}%
- Open interest: {open_interest}

SUGERENCIAS TECNICAS DE ESPERA:
- Entrada LONG sugerida: ${entradas['long_espera']:,.2f} | invalidacion ${entradas['long_invalidacion']:,.2f} | objetivo1 ${entradas['long_obj1']:,.2f}
- Entrada SHORT sugerida: ${entradas['short_espera']:,.2f} | invalidacion ${entradas['short_invalidacion']:,.2f} | objetivo1 ${entradas['short_obj1']:,.2f}

FLUJO DE VOLUMEN (CVD / TAKER):
- Delta volumen actual ({tf_efectivo}): {snapshot_ref['delta_vol']:.2f}
- CVD actual ({tf_efectivo}): {snapshot_ref['cvd']:.2f}
- Tendencia CVD ultimas velas ({tf_efectivo}): {snapshot_ref['cvd_trend']:.2f}
- Taker Buy/Sell ratio ({tf_efectivo}): {snapshot_ref['taker_ratio']:.3f}

REGIMEN DE VOLATILIDAD:
- Alta volatilidad detectada: {'SI' if modo_plazo_amplio else 'NO'}
- Temporalidad inicial: {tf_inicial}
- Temporalidad efectiva para decisiones: {tf_efectivo}
- Ratio ATR: {snapshot_ref['ratio_vol']:.2f}
- Ratio BB Width: {snapshot_ref['ratio_bb']:.2f}

SENTIMIENTO:
- Fear & Greed: {fg_texto}
- Titulares: {titulares}

MACRO Y FLUJO DE INFLUYENTES:
- Riesgo macro (0-10): {contexto_macro['riesgo_macro']}
- Eventos macro relevantes: {contexto_macro['macro_eventos']}
- Titulares influyentes: {contexto_macro['titulares_influyentes']}
- Sesgo de noticias influyentes: {contexto_macro['sesgo_noticias']} (score {contexto_macro['score_noticias']})

HYBLOCK (LIQUIDACIONES APALANCADAS):
- Estado Hyblock: {hyblock_contexto['detalle']}
- Lectura/preview Hyblock: {hyblock_contexto['texto']}

INSTRUCCION DE ENFOQUE PARA EL MODELO:
- Si alta volatilidad = SI, ignora el ruido de 5m/15m y basa veredicto/niveles estrictamente en 4h, 1d y muros macro.

ALINEACION INTRADIA PARA EJECUCION:
- Sesgo 15m: {sesgo_15m}
- Sesgo 1h: {sesgo_1h}
- Sesgo 4h: {sesgo_4h}
- Alineacion 15m/1h/4h: {'SI' if tfs_alineadas else 'NO'}
- Checklist setup (0-6): {checklist_ok}
- Si NO hay alineacion o checklist < 5, prioriza esperar confirmacion y reducir riesgo.

RESPUESTA REQUERIDA:
0) Primera linea obligatoria: Confianza estimada: NN%
1) Veredicto directo con porcentaje (ej: 65% LONG vs 35% SHORT).
2) Decision final obligatoria: LONG o SHORT (solo una), con justificacion breve.
3) Si conviene entrar ya o esperar, y a que precio exacto esperar para mejor R:R.
4) Plan de invalidacion y objetivo para la direccion elegida.
4) Riesgos principales.
5) Si la confianza es menor a {umbral_confianza}%, indica explicitamente NO OPERAR TODAVIA.
"""

    with st.spinner("DeepSeek analizando..."):
        try:
            respuesta = generar_analisis_deepseek(api_key, modelo, prompt)
            st.subheader("Veredicto IA")
            st.markdown(respuesta)

            confianza_modelo = extraer_confianza_modelo(respuesta)
            if confianza_modelo is not None:
                st.metric("Confianza reportada por IA", f"{confianza_modelo}%")
                if confianza_modelo < umbral_confianza:
                    st.error("La IA reporta confianza por debajo del umbral. Recomendacion: NO OPERAR TODAVIA.")
            else:
                st.info("No se pudo extraer porcentaje de confianza desde la respuesta de IA.")
        except Exception as exc:
            st.error(f"Error al consultar DeepSeek: {exc}")

    with st.expander("Titulares recientes"):
        for item in titulares:
            st.write(f"- {item}")

    with st.expander("Macro e influyentes"):
        st.write("Eventos macro relevantes:")
        for ev in contexto_macro["macro_eventos"]:
            st.write(f"- {ev}")
        st.write("Titulares de gente/instituciones influyentes:")
        for h in contexto_macro["titulares_influyentes"]:
            st.write(f"- {h}")
else:
    st.info("Selecciona temporalidades y presiona Analizar.")
