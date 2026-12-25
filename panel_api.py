import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)

CACHE_DOSYA = Path(__file__).parent / "bist_cache.json"
CACHE_SURE_SN = 60 * 60 * 4  # 4 saat onbellek
MODEL_CACHE = {}  # (updated_at, hedef) -> (model, son_satirlar)

HISSELER = [
    "THYAO.IS", "ASELS.IS", "KCHOL.IS", "SISE.IS", "TUPRS.IS",
    "BIMAS.IS", "EREGL.IS", "AKBNK.IS", "ISCTR.IS", "YKBNK.IS",
    "SAHOL.IS", "TOASO.IS", "FROTO.IS", "TCELL.IS", "TTKOM.IS",
    "ENKAI.IS", "PGSUS.IS", "SASA.IS", "HEKTS.IS", "MGROS.IS",
]

OZELLIKLER = [
    "getiri_5g", "getiri_20g", "fark_sma20", "fark_sma50",
    "trend_yukari", "macd_fark", "rsi_14", "hacim_oran", "atr_yuzde",
]


def rsi_hesapla(seri: pd.Series, periyot: int = 14) -> pd.Series:
    fark = seri.diff()
    kazanc = fark.clip(lower=0).rolling(periyot).mean()
    kayip = (-fark.clip(upper=0)).rolling(periyot).mean()
    rs = kazanc / kayip.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr_hesapla(df: pd.DataFrame, periyot: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(periyot).mean()


def etiket_uret(highs, lows, closes, atrs, vade_gun=10, hedef_oran=0.08, atr_carpan=2.0):
    n = len(closes)
    etiket = np.full(n, np.nan)
    for i in range(n - vade_gun):
        giris, atr = closes[i], atrs[i]
        if np.isnan(giris) or np.isnan(atr) or giris <= 0 or atr <= 0:
            continue
        stop_seviye = giris - atr_carpan * atr
        hedef_seviye = giris * (1.0 + hedef_oran)
        karar_verildi = False
        for j in range(1, vade_gun + 1):
            if lows[i + j] <= stop_seviye:
                etiket[i] = 0.0
                karar_verildi = True
                break
            if highs[i + j] >= hedef_seviye:
                etiket[i] = 1.0
                karar_verildi = True
                break
        if not karar_verildi:
            son_k = closes[i + vade_gun]
            etiket[i] = 1.0 if (not np.isnan(son_k) and son_k >= hedef_seviye) else 0.0
    return etiket


def veri_hazirla(df: pd.DataFrame, vade_gun=10, hedef_oran=0.08) -> pd.DataFrame:
    kapanis = df["Close"]
    hacim = df["Volume"]
    sma20 = kapanis.rolling(20).mean()
    sma50 = kapanis.rolling(50).mean()
    ema12 = kapanis.ewm(span=12, adjust=False).mean()
    ema26 = kapanis.ewm(span=26, adjust=False).mean()
    atr14 = atr_hesapla(df, 14)

    out = pd.DataFrame(index=df.index)
    out["kapanis"] = kapanis
    out["getiri_5g"] = kapanis.pct_change(5)
    out["getiri_20g"] = kapanis.pct_change(20)
    out["fark_sma20"] = (kapanis - sma20) / sma20
    out["fark_sma50"] = (kapanis - sma50) / sma50
    out["trend_yukari"] = (kapanis > sma50).astype(int)
    out["macd_fark"] = (ema12 - ema26) / kapanis
    out["rsi_14"] = rsi_hesapla(kapanis, 14)
    out["hacim_oran"] = hacim / hacim.rolling(20).mean().replace(0, np.nan)
    out["atr_14"] = atr14
    out["atr_yuzde"] = atr14 / kapanis
    out["etiket"] = etiket_uret(
        df["High"].to_numpy(dtype=float),
        df["Low"].to_numpy(dtype=float),
        kapanis.to_numpy(dtype=float),
        atr14.to_numpy(dtype=float),
        vade_gun=vade_gun,
        hedef_oran=hedef_oran,
    )
    return out


def _df_duzlestir(df: pd.DataFrame, sembol: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        nlevels = df.columns.nlevels
        lvl0 = set(df.columns.get_level_values(0))
        if sembol in lvl0:
            df = df[sembol]
        elif nlevels > 1 and sembol in set(df.columns.get_level_values(1)):
            df = df.xs(sembol, axis=1, level=1)
        else:
            df.columns = df.columns.get_level_values(0)
    return df.copy()


def ham_veri_cek(zorla_yenile: bool = False):
    if not zorla_yenile and CACHE_DOSYA.exists():
        age = time.time() - CACHE_DOSYA.stat().st_mtime
        if age < CACHE_SURE_SN:
            try:
                return json.loads(CACHE_DOSYA.read_text(encoding="utf-8"))
            except Exception:
                pass

    tum_semboller = ["XU100.IS"] + HISSELER
    toplu = yf.download(
        tum_semboller,
        period="1y",
        interval="1d",
        group_by="ticker",
        progress=False,
        auto_adjust=True,
        threads=False,
    )

    xu_df = _df_duzlestir(toplu, "XU100.IS").dropna(subset=["Close"])
    if xu_df.empty or len(xu_df) < 55:
        xu_tek = yf.download("XU100.IS", period="1y", interval="1d", progress=False, auto_adjust=True)
        xu_df = _df_duzlestir(xu_tek, "XU100.IS").dropna(subset=["Close"])

    xu_k = xu_df["Close"]
    xu_sma50 = xu_k.rolling(50).mean().iloc[-1]
    xu_trend = bool(xu_k.iloc[-1] > xu_sma50)
    xu_fark = float((xu_k.iloc[-1] - xu_sma50) / xu_sma50 * 100)

    hisse_verisi = {}
    for sembol in HISSELER:
        try:
            df = _df_duzlestir(toplu, sembol).dropna(subset=["Close", "High", "Low"])
            if len(df) < 80:
                tek = yf.download(sembol, period="1y", interval="1d", progress=False, auto_adjust=True)
                df = _df_duzlestir(tek, sembol).dropna(subset=["Close", "High", "Low"])
            if len(df) < 80:
                continue
            hisse_verisi[sembol] = {
                "index": [d.strftime("%Y-%m-%d") for d in df.index],
                "Open": df["Open"].fillna(df["Close"]).round(4).tolist(),
                "High": df["High"].round(4).tolist(),
                "Low": df["Low"].round(4).tolist(),
                "Close": df["Close"].round(4).tolist(),
                "Volume": df["Volume"].fillna(0).tolist(),
            }
        except Exception as e:
            print(f"[UYARI] {sembol} atlandi: {e}")

    if not hisse_verisi:
        raise RuntimeError("Hicbir hisse verisi cekilemedi.")

    paket = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "xu_trend": xu_trend,
        "xu_fark_sma50": round(xu_fark, 2),
        "hisseler": hisse_verisi,
    }
    CACHE_DOSYA.write_text(json.dumps(paket), encoding="utf-8")
    MODEL_CACHE.clear()
    return paket

   

def model_getir_veya_egit(paket: dict, hedef: float):
    anahtar = (paket["updated_at"], round(hedef, 4))
    if anahtar in MODEL_CACHE:
        return MODEL_CACHE[anahtar]

    egitim_parcalari = []
    son_satirlar = {}

    for sembol, d in paket["hisseler"].items():
        idx = pd.to_datetime(d["index"])
        df = pd.DataFrame({
            "Open": d["Open"], "High": d["High"], "Low": d["Low"],
            "Close": d["Close"], "Volume": d["Volume"],
        }, index=idx)
        hazir = veri_hazirla(df, vade_gun=10, hedef_oran=hedef)
        temiz_son = hazir.dropna(subset=OZELLIKLER + ["atr_14", "kapanis"])
        if temiz_son.empty:
            continue
        son_satirlar[sembol] = temiz_son.iloc[-1]
        egitim_parcalari.append(hazir.dropna(subset=OZELLIKLER + ["etiket"]))

    full_train = pd.concat(egitim_parcalari, ignore_index=True)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=150, max_depth=6, min_samples_leaf=15, random_state=42, n_jobs=-1
        )),
    ])
    model.fit(full_train[OZELLIKLER], full_train["etiket"])
    MODEL_CACHE[anahtar] = (model, son_satirlar)
    return model, son_satirlar


@app.route("/api/tarama")
def api_tarama():
    butce = float(request.args.get("butce", 100_000))
    risk = float(request.args.get("risk", 0.015))
    min_olasilik = float(request.args.get("min_olasilik", 60))
    hedef = float(request.args.get("hedef", 0.08))
    tum_piyasa = request.args.get("tum_piyasa", "0") == "1"
    yenile = request.args.get("yenile", "0") == "1"

    paket = ham_veri_cek(zorla_yenile=yenile)
    xu_trend = paket["xu_trend"]
    model, son_satirlar = model_getir_veya_egit(paket, hedef)

    kayitlar = []
    for sembol, r in son_satirlar.items():
        fiyat = float(r["kapanis"])
        atr = float(r["atr_14"])
        rsi = float(r["rsi_14"])
        hacim = float(r["hacim_oran"]) if not np.isnan(r["hacim_oran"]) else 1.0
        trend_ok = int(r["trend_yukari"]) == 1
        olasilik = float(model.predict_proba(pd.DataFrame([r[OZELLIKLER]]))[0][1]) * 100.0

        stop_fiyat = max(0.01, fiyat - 2.0 * atr)
        hedef_fiyat = fiyat * (1.0 + hedef)
        stop_mesafe = max(0.01, fiyat - stop_fiyat)

        risk_lot = int((butce * risk) // stop_mesafe)
        butce_lot = int((butce * 0.25) // fiyat)
        lot = max(0, min(risk_lot, butce_lot))
        tutar_tl = lot * fiyat
        gercek_zarar_tl = lot * stop_mesafe
        gercek_risk_yuzde = (gercek_zarar_tl / butce * 100.0) if butce > 0 else 0.0
        butce_pay_yuzde = (tutar_tl / butce * 100.0) if butce > 0 else 0.0

        skor = olasilik + (8.0 if trend_ok else -10.0) + min(hacim, 2.0) * 4.0 - (12.0 if rsi > 72 else 0.0)

        piyasa_uygun = True if tum_piyasa else xu_trend
        if piyasa_uygun and trend_ok and rsi < 72 and olasilik >= min_olasilik and lot > 0:
            karar = "AL"
        elif olasilik >= (min_olasilik - 15) and rsi < 75:
            karar = "IZLE"
        else:
            karar = "PAS GEC"

        kayitlar.append({
            "hisse": sembol.replace(".IS", ""),
            "karar": karar,
            "skor": round(skor, 1),
            "ai_olasilik": round(olasilik, 1),
            "fiyat": round(fiyat, 2),
            "hedef": round(hedef_fiyat, 2),
            "stop": round(stop_fiyat, 2),
            "rsi": round(rsi, 1),
            "hacim_oran": round(hacim, 2),
            "trend_yukari": trend_ok,
            "lot": lot,
            "tutar_tl": round(tutar_tl, 0),
            "butce_pay_yuzde": round(butce_pay_yuzde, 1),
            "gercek_zarar_tl": round(gercek_zarar_tl, 0),
            "gercek_risk_yuzde": round(gercek_risk_yuzde, 2),
            "beklenen_kazanc_tl": round(lot * (hedef_fiyat - fiyat), 0),
        })

    karar_oncelik = {"AL": 2, "IZLE": 1, "PAS GEC": 0}
    kayitlar.sort(
        key=lambda x: (
            -karar_oncelik.get(x["karar"], 0),
            x["gercek_risk_yuzde"],
            -x["skor"],
            -x["ai_olasilik"],
        )
    )
    en_mantikli = next((x for x in kayitlar if x["lot"] > 0), kayitlar[0] if kayitlar else None)

    return jsonify({
        "updated_at": paket["updated_at"],
        "xu_trend": xu_trend,
        "xu_fark_sma50": paket["xu_fark_sma50"],
        "butce": butce,
        "risk_hedef_yuzde": round(risk * 100, 2),
        "en_mantikli": en_mantikli,
        "hisseler": kayitlar,
    })


if __name__ == "__main__":
    print("BIST Karar API calisiyor: http://127.0.0.1:5050")
    app.run(host="127.0.0.1", port=5050, debug=False)