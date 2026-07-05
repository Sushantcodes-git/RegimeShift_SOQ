import pandas as pd
import yfinance as yf

from src.config import (
    START_DATE,
    END_DATE,
    REGIME_TICKER,
    PORTFOLIO_TICKERS,
    VIX_TICKER
)


class DataLoader:

    def download_data(self):

        tickers = [REGIME_TICKER]

        tickers.extend(PORTFOLIO_TICKERS.values())

        tickers.append(VIX_TICKER)

        print("Downloading market data...\n")

        data = yf.download(
            tickers,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=True
        )
    def load_csv(self, file_path):

        print(f"Loading data from {file_path}")

        data = pd.read_csv(
            file_path,
            header=[0,1],
            index_col=0,
            parse_dates=True
        )

        return data


def extract_close_prices(data):

    close = pd.DataFrame()

    close["MARKET"] = data["Close"][REGIME_TICKER]

    for name, ticker in PORTFOLIO_TICKERS.items():
        close[name] = data["Close"][ticker]

    close["VIX"] = data["Close"][VIX_TICKER]

    return close