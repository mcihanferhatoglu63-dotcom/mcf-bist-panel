import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf


def atr_hesapla(df: pd.DataFrame, periyot: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(periyot).mean()


def etiket_ozeti(hisse: str = "THYAO.IS", hedef_oran: float = 0.08, atr_carpan: float = 2.0, vade_gun: int = 10):
    df = yf.download(hisse, period="1y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    kapanis = df["Close"]
    atr = atr_hesapla(df, 14)

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = kapanis.to_numpy(dtype=float)
    atrs = atr.to_numpy(dtype=float)

    n = len(closes)
    etiket = np.full(n, np.nan)
    stop_sayisi = 0
    hedef_sayisi = 0

    for i in range(n - vade_gun):
        giris = closes[i]
        a = atrs[i]
        if np.isnan(giris) or np.isnan(a) or giris <= 0 or a <= 0:
            continue

        stop_seviye = giris - atr_carpan * a
        hedef_seviye = giris * (1.0 + hedef_oran)
        karar_verildi = False

        for j in range(1, vade_gun + 1):
            if lows[i + j] <= stop_seviye:
                etiket[i] = 0.0
                stop_sayisi += 1
                karar_verildi = True
                break
            if highs[i + j] >= hedef_seviye:
                etiket[i] = 1.0
                hedef_sayisi += 1
                karar_verildi = True
                break

        if not karar_verildi:
            son_kapanis = closes[i + vade_gun]
            etiket[i] = 1.0 if (not np.isnan(son_kapanis) and son_kapanis >= hedef_seviye) else 0.0

    son_fiyat = float(closes[-1])
    son_atr = float(atrs[-1])
    stop_mesafe = atr_carpan * son_atr
    butce_tl = 100_000.0
    risk_tl = butce_tl * 0.015
    risk_lot = int(risk_tl // stop_mesafe) if stop_mesafe > 0 else 0
    butce_lot = int((butce_tl * 0.25) // son_fiyat)
    lot = max(0, min(risk_lot, butce_lot))

    gecerli = etiket[~np.isnan(etiket)]
    basari_orani = (gecerli.mean() * 100.0) if len(gecerli) > 0 else 0.0

    print(f"=== {hisse} | Hedef: %{hedef_oran*100:.0f} | ATR Carpan: {atr_carpan} ===")
    print(f"Etiketli Gun: {len(gecerli)} | Basari (1) Orani: %{basari_orani:.1f}")
    print(f"Oncelikli Stop: {stop_sayisi} | Oncelikli Hedef: {hedef_sayisi}")
    print(f"Son Fiyat: {son_fiyat:.2f} | ATR: {son_atr:.2f} | Stop Mesafe: {stop_mesafe:.2f}")
    print(f"Risk Lot: {risk_lot} | Butce Lot: {butce_lot} | Secilen Lot: {lot} (~{lot*son_fiyat:,.0f} TL)\n")


if __name__ == "__main__":
    etiket_ozeti("THYAO.IS", hedef_oran=0.08, atr_carpan=2.0)
    etiket_ozeti("THYAO.IS", hedef_oran=0.05, atr_carpan=2.0)
    etiket_ozeti("THYAO.IS", hedef_oran=0.05, atr_carpan=1.5)