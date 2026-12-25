import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def etiket_uret(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, atrs: np.ndarray,
                vade_gun: int = 10, hedef_oran: float = 0.08, atr_carpan: float = 2.0) -> np.ndarray:
    n = len(closes)
    etiket = np.full(n, np.nan)

    for i in range(n - vade_gun):
        giris = closes[i]
        atr = atrs[i]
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
            son_kapanis = closes[i + vade_gun]
            etiket[i] = 1.0 if (not np.isnan(son_kapanis) and son_kapanis >= hedef_seviye) else 0.0

    return etiket


def veri_hazirla(df: pd.DataFrame, vade_gun: int = 10, hedef_oran: float = 0.08) -> pd.DataFrame:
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
        highs=df["High"].to_numpy(dtype=float),
        lows=df["Low"].to_numpy(dtype=float),
        closes=kapanis.to_numpy(dtype=float),
        atrs=atr14.to_numpy(dtype=float),
        vade_gun=vade_gun,
        hedef_oran=hedef_oran,
    )
    return out


def karar_motoru(butce_tl: float = 100_000.0, risk_oran: float = 0.015, min_olasilik: float = 60.0,
                 hedef_oran: float = 0.08, tum_piyasa: bool = False):
    xu100 = yf.download("XU100.IS", period="2y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(xu100.columns, pd.MultiIndex):
        xu100.columns = xu100.columns.get_level_values(0)
    xu_kapanis = xu100["Close"].dropna()
    xu_trend = bool(xu_kapanis.iloc[-1] > xu_kapanis.rolling(50).mean().iloc[-1])

    egitim_parcalari = []
    son_satirlar = {}

    for sembol in HISSELER:
        df = yf.download(sembol, period="2y", interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty or len(df) < 120:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        hazir = veri_hazirla(df, vade_gun=10, hedef_oran=hedef_oran)
        son_satirlar[sembol] = hazir.dropna(subset=OZELLIKLER + ["atr_14", "kapanis"]).iloc[-1]
        egitim_parcalari.append(hazir.dropna(subset=OZELLIKLER + ["etiket"]))

    full_train = pd.concat(egitim_parcalari, ignore_index=True)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=15,
            random_state=42,
            n_jobs=1,
        )),
    ])
    model.fit(full_train[OZELLIKLER], full_train["etiket"])

    satirlar = []
    for sembol, r in son_satirlar.items():
        fiyat = float(r["kapanis"])
        atr = float(r["atr_14"])
        rsi = float(r["rsi_14"])
        hacim = float(r["hacim_oran"])
        trend_ok = int(r["trend_yukari"]) == 1
        olasilik = float(model.predict_proba(pd.DataFrame([r[OZELLIKLER]]))[0][1]) * 100.0

        stop_fiyat = max(0.01, fiyat - 2.0 * atr)
        hedef_fiyat = fiyat * (1.0 + hedef_oran)
        stop_mesafe = max(0.01, fiyat - stop_fiyat)

        # Risk bazli lot + tek hisseye max %25 butce siniri
        risk_lot = int((butce_tl * risk_oran) // stop_mesafe)
        butce_lot = int((butce_tl * 0.25) // fiyat)
        lot = max(0, min(risk_lot, butce_lot))
        tutar_tl = lot * fiyat

        # Bileşik skor: AI olasiligi + trend ve hacim destegi
        skor = olasilik + (8.0 if trend_ok else -10.0) + min(hacim, 2.0) * 4.0 - (12.0 if rsi > 72 else 0.0)

        piyasa_uygun = True if tum_piyasa else xu_trend
        if piyasa_uygun and trend_ok and rsi < 72 and olasilik >= min_olasilik and lot > 0:
            karar = "AL"
        elif olasilik >= (min_olasilik - 5) and rsi < 75:
            karar = "IZLE"
        else:
            karar = "PAS GEC"

        satirlar.append({
            "Hisse": sembol.replace(".IS", ""),
            "Karar": karar,
            "Skor": round(skor, 1),
            "AI_%": round(olasilik, 1),
            "Fiyat": round(fiyat, 2),
            "Hedef": round(hedef_fiyat, 2),
            "Stop": round(stop_fiyat, 2),
            "Lot": lot,
            "Tutar_TL": round(tutar_tl, 0),
        })

    tablo = pd.DataFrame(satirlar).sort_values(by=["Skor", "AI_%"], ascending=[False, False]).reset_index(drop=True)

    print(f"\nXU100 Genel Trend (Fiyat > SMA50): {'YUKARI (Pozitif)' if xu_trend else 'ZAYIF / DUSUS'}")
    if not xu_trend and not tum_piyasa:
        print("Not: Endeks zayif oldugu icin sistem varsayilan olarak temkinli duruyor. Zorlamak istersen '--tum-piyasa' ekleyebilirsin.")

    al_listesi = tablo[tablo["Karar"] == "AL"]
    print("\n=== BUGUN ONERILEN YATIRIM ADAYLARI (AL) ===")
    if al_listesi.empty:
        print("Bugun tum sartlari saglayan net 'AL' sinyali cikmadi. En yuksek puanli 'IZLE' adaylari asagida:")
        print(tablo[tablo["Karar"] == "IZLE"].head(5).to_string(index=False))
    else:
        for _, row in al_listesi.head(5).iterrows():
            print(
                f"-> {row['Hisse']}: {int(row['Lot'])} lot (~{row['Tutar_TL']:,.0f} TL) | "
                f"Fiyat: {row['Fiyat']:.2f} TL | Hedef: {row['Hedef']:.2f} TL | "
                f"Stop: {row['Stop']:.2f} TL | AI: %{row['AI_']:.1f} (Skor: {row['Skor']})"
            )

    print("\n=== TUM HISSE KARAR TABLOSU ===")
    print(tablo.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BIST Yapay Zeka Yatirim Karar Araci")
    parser.add_argument("--butce", type=float, default=100_000.0, help="Toplam butce (TL)")
    parser.add_argument("--risk", type=float, default=0.015, help="Islem basi max risk (0.015 = %%1.5)")
    parser.add_argument("--min-olasilik", type=float, default=60.0, help="Minimum AI olasiligi (%%)")
    parser.add_argument("--hedef", type=float, default=0.08, help="Hedef getiri orani (0.08 = %%8)")
    parser.add_argument("--tum-piyasa", action="store_true", help="XU100 dususte olsa bile hisse bazli firsatlari gosterir")
    args = parser.parse_args()

    karar_motoru(
        butce_tl=args.butce,
        risk_oran=args.risk,
        min_olasilik=args.min_olasilik,
        hedef_oran=args.hedef,
        tum_piyasa=args.tum_piyasa,
    )