import os
import io
import time
import warnings
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")


def get_nifty500_symbols():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    urls = [
        "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://raw.githubusercontent.com/kprohith/nse-stock-data/master/ind_nifty500list.csv",
    ]
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200 and "Symbol" in r.text:
                df = pd.read_csv(io.StringIO(r.text))
                symbols = [f"{s.strip()}.NS" for s in df["Symbol"].dropna()]
                print(f"✅ कुल {len(symbols)} NIFTY 500 स्टॉक्स लोड हुए।")
                return symbols
        except Exception as e:
            print(f"⚠️ सोर्स से लिस्ट नहीं मिली ({url}): {e}")
    return []


def check_fundamentals(ticker_symbol, min_roe=15.0, max_de=0.5):
    try:
        info = yf.Ticker(ticker_symbol).info
        if not info:
            return False, None, None, "Unknown"

        roe_raw = info.get("returnOnEquity")
        de_raw = info.get("debtToEquity")
        sector = info.get("sector", "Unknown")

        roe_pct = round(roe_raw * 100, 2) if roe_raw is not None else None
        de_ratio = round(de_raw / 100, 2) if de_raw is not None else None

        if roe_pct is None or roe_pct < min_roe:
            return False, roe_pct, de_ratio, sector

        if sector != "Financial Services" and de_ratio is not None:
            if de_ratio > max_de:
                return False, roe_pct, de_ratio, sector

        return True, roe_pct, de_ratio, sector
    except Exception:
        return False, None, None, "Unknown"


def run_screener():
    ist = timezone(timedelta(hours=5, minutes=30))
    today_ist = datetime.now(ist).strftime("%d-%b-%Y %I:%M %p")
    print(f"🚀 स्क्रीनर शुरू हो रहा है: {today_ist} IST")

    symbols = get_nifty500_symbols()
    if not symbols:
        print("❌ ERROR: NIFTY 500 स्टॉक लिस्ट डाउनलोड नहीं हो सकी।")
        return

    tech_candidates = []
    batch_size = 50  # 50-50 स्टॉक्स के बैच में डाउनलोड

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        print(f"⏳ बैच {i // batch_size + 1}/{(len(symbols) - 1) // batch_size + 1} स्कैन हो रहा है...")
        try:
            data = yf.download(
                batch,
                period="6mo",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"⚠️ बैच डाउनलोड एरर: {e}")
            continue

        for sym in batch:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if sym not in data.columns.get_level_values(0):
                        continue
                    df = data[sym].dropna().copy()
                else:
                    df = data.dropna().copy()

                if len(df) < 60:
                    continue

                df["SMA_44"] = df["Close"].rolling(window=44).mean()
                df["Vol_Avg_20"] = df["Volume"].rolling(window=20).mean()

                curr = df.iloc[-1]
                prev = df.iloc[-2]

                sma44_now = float(df["SMA_44"].iloc[-1])
                sma44_3d = float(df["SMA_44"].iloc[-4])
                sma44_7d = float(df["SMA_44"].iloc[-8])

                close_p = float(curr["Close"])
                open_p = float(curr["Open"])
                high_p = float(curr["High"])
                low_p = float(curr["Low"])
                vol_now = float(curr["Volume"])
                vol_avg = float(curr["Vol_Avg_20"])

                if close_p < 50 or vol_avg < 100000:
                    continue

                # Siddharth Bhanushali 44 SMA Swing Rules (2-10 Days)
                is_rising_44 = (sma44_now > sma44_3d) and (sma44_3d > sma44_7d)
                is_green_candle = (close_p > open_p) and (close_p >= float(prev["Close"]))
                dist_pct = ((low_p - sma44_now) / sma44_now) * 100
                is_support_bounce = (-1.5 <= dist_pct <= 1.5) and (close_p > sma44_now)

                if is_rising_44 and is_green_candle and is_support_bounce:
                    entry = round(high_p * 1.001, 2)
                    sl = round(low_p * 0.995, 2)
                    risk = round(entry - sl, 2)
                    risk_pct = round((risk / entry) * 100, 2)

                    if risk <= 0 or risk_pct > 5.0:
                        continue

                    vol_ratio = round(vol_now / vol_avg, 2)

                    tech_candidates.append(
                        {
                            "Symbol_Full": sym,
                            "Stock": sym.replace(".NS", ""),
                            "Candle Date": df.index[-1].strftime("%Y-%m-%d"),
                            "Close (₹)": round(close_p, 2),
                            "44 SMA (₹)": round(sma44_now, 2),
                            "Volume (x)": vol_ratio,
                            "Entry Above (₹)": entry,
                            "Stop Loss (₹)": sl,
                            "Risk (%)": risk_pct,
                            "Target 1:2 (₹)": round(entry + risk * 2, 2),
                            "Target 1:3 (₹)": round(entry + risk * 3, 2),
                        }
                    )
            except Exception:
                continue

        time.sleep(1)

    print(f"🔎 टेक्निकल शर्तों पर {len(tech_candidates)} स्टॉक्स मिले। अब ROE (>15%) और Debt-to-Equity (<0.5) जांचा जा रहा है...")

    final_results = []
    for item in tech_candidates:
        passed, roe_val, de_val, sector = check_fundamentals(
            item["Symbol_Full"], min_roe=15.0, max_de=0.5
        )
        if passed:
            del item["Symbol_Full"]
            item["Sector"] = sector
            item["ROE (%)"] = roe_val
            item["Debt/Equity"] = de_val if de_val is not None else "N/A"
            final_results.append(item)
        time.sleep(0.3)

    os.makedirs("reports", exist_ok=True)
    fname = f"reports/Swing_44SMA_ROE_{datetime.now(ist).strftime('%Y-%m-%d')}.xlsx"

    if final_results:
        res_df = (
            pd.DataFrame(final_results)
            .sort_values(by="Volume (x)", ascending=False)
            .reset_index(drop=True)
        )

        with pd.ExcelWriter(fname, engine="openpyxl") as writer:
            res_df.to_excel(writer, index=False, sheet_name="44SMA_Swing_Setups")
            ws = writer.sheets["44SMA_Swing_Setups"]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = (
                    max(len(str(c.value)) for c in col) + 4
                )

        print(f"\n🎯 कुल {len(res_df)} स्टॉक्स मिले! Excel रिपोर्ट सेव की गई: {fname}")
        print(res_df.to_string(index=False))
    else:
        empty_df = pd.DataFrame(
            [{"Message": f"आज ({today_ist}) 44 SMA + ROE सेटअप पर कोई स्टॉक नहीं मिला।"}]
        )
        empty_df.to_excel(fname, index=False)
        print(f"\nℹ️ आज ({today_ist}) सभी शर्तों पर 0 स्टॉक्स मिले।")


if __name__ == "__main__":
    run_screener()
