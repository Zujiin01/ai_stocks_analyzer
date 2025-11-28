# -*- coding: utf-8 -*-
"""
AI Stock Portfolio Analyzer

Analyse de portefeuille d'actions utilisant l'IA pour générer des insights
et optimiser les allocations de portefeuille.

Original notebook: https://colab.research.google.com/drive/1Oj49xu6f4_b758acjAlpbdcL4Jt4fvCA
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize
from pypfopt import risk_models, expected_returns, BlackLittermanModel, EfficientFrontier, black_litterman
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Charger les variables d'environnement depuis le fichier .env
load_dotenv()

# Configuration de l'API OpenAI
def get_api_key():
    """Récupère la clé API OpenAI depuis les variables d'environnement."""
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY non trouvée. "
            "Veuillez créer un fichier .env avec votre clé API OpenAI. "
            "Consultez le README.md pour plus d'informations."
        )
    return api_key

# Initialiser la clé API
api_key = get_api_key()

# Configuration de l'analyse
ASSETS = [
    "Apple (AAPL)",
    "Amazon (AMZN)",
    "Bitcoin (BTC-USD)",
    "Alphabet (GOOGL)",
    "Meta (META)",
    "Microsoft (MSFT)",
    "Nvidia (NVDA)",
    "S&P 500 index (SPY)",
    "Tesla (TSLA)"
]

START_YEAR = 2022
END_YEAR = 2023
START_DATE = '2022-01-01'
END_DATE = '2023-12-31'

TICKERS = ['AAPL', 'AMZN', 'BTC-USD', 'GOOGL', 'META', 'MSFT', 'NVDA', 'SPY', 'TSLA']
TICKERS.sort()

# Initialiser le LLM
llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=api_key
)


def output(prompt_text):
    """
    Invoke le LLM et retourne la réponse.
    
    Args:
        prompt_text (str): Le prompt à envoyer au LLM
        
    Returns:
        str: La réponse du LLM
    """
    response = llm.invoke(prompt_text)
    return response.content


def plot_rsi(ticker, start_date, end_date, window=14):
    """
    Calcule et affiche le RSI (Relative Strength Index) pour un ticker.
    
    Args:
        ticker (str): Symbole du ticker
        start_date (str): Date de début (format 'YYYY-MM-DD')
        end_date (str): Date de fin (format 'YYYY-MM-DD')
        window (int): Fenêtre de calcul du RSI (défaut: 14)
    """
    stock = yf.Ticker(ticker)
    data = stock.history(start=start_date, end=end_date)
    
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    plt.figure(figsize=(10, 5))
    plt.plot(data.index, rsi, label='RSI', color='purple')
    plt.axhline(70, color='red', linestyle='--', label='Overbought (70)')
    plt.axhline(30, color='green', linestyle='--', label='Oversold (30)')
    plt.title(f'RSI de {ticker}')
    plt.xlabel('Date')
    plt.ylabel('RSI')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_bollinger_bands(ticker, start_date, end_date, window=20):
    """
    Calcule et affiche les Bandes de Bollinger pour un ticker.
    
    Args:
        ticker (str): Symbole du ticker
        start_date (str): Date de début (format 'YYYY-MM-DD')
        end_date (str): Date de fin (format 'YYYY-MM-DD')
        window (int): Fenêtre de calcul (défaut: 20)
    """
    stock = yf.Ticker(ticker)
    data = stock.history(start=start_date, end=end_date)
    
    data['Middle Band'] = data['Close'].rolling(window=window).mean()
    data['Upper Band'] = data['Middle Band'] + 2 * data['Close'].rolling(window=window).std()
    data['Lower Band'] = data['Middle Band'] - 2 * data['Close'].rolling(window=window).std()
    
    plt.figure(figsize=(10, 5))
    plt.plot(data.index, data['Close'], label='Prix de clôture')
    plt.plot(data.index, data['Middle Band'], label='Bande médiane', color='blue')
    plt.plot(data.index, data['Upper Band'], label='Bande supérieure', color='red')
    plt.plot(data.index, data['Lower Band'], label='Bande inférieure', color='green')
    plt.title(f'Bandes de Bollinger de {ticker}')
    plt.xlabel('Date')
    plt.ylabel('Prix')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_pe_ratios(tickers, start_date, end_date):
    """
    Affiche les ratios P/E (Price-to-Earnings) pour une liste de tickers.
    
    Args:
        tickers (list): Liste des symboles de tickers
        start_date (str): Date de début (format 'YYYY-MM-DD')
        end_date (str): Date de fin (format 'YYYY-MM-DD')
    """
    plt.figure(figsize=(12, 6))
    
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        try:
            data = stock.history(start=start_date, end=end_date)
            eps = stock.info.get('trailingEps')
            
            if eps is None or eps == 0:
                print(f"Attention: EPS pour {ticker} non disponible ou nul. Ratio P/E non calculable.")
                continue
            
            pe_ratio = data['Close'] / eps
            plt.plot(data.index, pe_ratio, label=f'{ticker} Ratio P/E')
            
        except KeyError as e:
            print(f"Erreur lors de la récupération des données pour {ticker}: {e}")
        except Exception as e:
            print(f"Une erreur s'est produite avec le ticker {ticker}: {e}")
    
    plt.title('Ratios P/E des actions sélectionnées')
    plt.xlabel('Date')
    plt.ylabel('Ratio P/E')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_beta_comparison(tickers, start_date, end_date):
    """
    Affiche une comparaison des valeurs Beta pour une liste de tickers.
    
    Args:
        tickers (list): Liste des symboles de tickers
        start_date (str): Date de début (format 'YYYY-MM-DD')
        end_date (str): Date de fin (format 'YYYY-MM-DD')
    """
    betas = {}
    
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        try:
            data = stock.history(start=start_date, end=end_date)
            beta = stock.info.get('beta')
            
            if beta is None:
                print(f"Attention: Beta pour {ticker} non disponible.")
                continue
            
            betas[ticker] = beta
            
        except KeyError as e:
            print(f"Erreur lors de la récupération des données pour {ticker}: {e}")
        except Exception as e:
            print(f"Une erreur s'est produite avec le ticker {ticker}: {e}")
    
    plt.figure(figsize=(10, 5))
    plt.bar(betas.keys(), betas.values(), color='blue')
    plt.title('Comparaison Beta des actions sélectionnées')
    plt.xlabel('Ticker')
    plt.ylabel('Beta')
    plt.xticks(rotation=45)
    plt.grid(True, axis='y')
    plt.show()


def plot_macd(tickers, start_date, end_date):
    """
    Affiche le MACD (Moving Average Convergence Divergence) pour une liste de tickers.
    
    Args:
        tickers (list): Liste des symboles de tickers
        start_date (str): Date de début (format 'YYYY-MM-DD')
        end_date (str): Date de fin (format 'YYYY-MM-DD')
    """
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        data = stock.history(start=start_date, end=end_date)
        
        ema_12 = data['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = data['Close'].ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, adjust=False).mean()
        
        plt.figure(figsize=(14, 7))
        plt.plot(data.index, macd, label=f'{ticker} MACD')
        plt.plot(data.index, signal, label=f'{ticker} Ligne de signal')
        plt.title(f'MACD et Ligne de signal de {ticker}')
        plt.xlabel('Date')
        plt.ylabel('MACD')
        plt.legend()
        plt.grid(True)
        plt.show()


def calculate_kpis(tickers, start_date, end_date):
    """
    Calcule les KPIs principaux (RSI, Bollinger Bands, P/E Ratio, Beta, MACD) 
    pour une liste de tickers.
    
    Args:
        tickers (list): Liste des symboles de tickers
        start_date (str): Date de début (format 'YYYY-MM-DD')
        end_date (str): Date de fin (format 'YYYY-MM-DD')
        
    Returns:
        dict: Dictionnaire contenant les KPIs pour chaque ticker
    """
    kpi_data = {}
    
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        data = stock.history(start=start_date, end=end_date)
        kpi_data[ticker] = {}
        
        # Calcul du RSI
        window = 14
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        kpi_data[ticker]['RSI'] = rsi
        
        # Calcul des Bandes de Bollinger
        window = 20
        middle_band = data['Close'].rolling(window=window).mean()
        upper_band = middle_band + 2 * data['Close'].rolling(window=window).std()
        lower_band = middle_band - 2 * data['Close'].rolling(window=window).std()
        kpi_data[ticker]['Bollinger Bands'] = {
            'Middle Band': middle_band,
            'Upper Band': upper_band,
            'Lower Band': lower_band
        }
        
        # Calcul du Ratio P/E
        try:
            eps = stock.info.get('trailingEps')
            if eps and eps != 0:
                pe_ratio = data['Close'] / eps
                kpi_data[ticker]['P/E Ratio'] = pe_ratio
            else:
                kpi_data[ticker]['P/E Ratio'] = None
        except Exception as e:
            kpi_data[ticker]['P/E Ratio'] = None
            print(f"Une erreur s'est produite avec le ticker {ticker} Ratio P/E: {e}")
        
        # Calcul du Beta
        try:
            beta = stock.info.get('beta')
            kpi_data[ticker]['Beta'] = beta
        except Exception as e:
            kpi_data[ticker]['Beta'] = None
            print(f"Une erreur s'est produite avec le ticker {ticker} Beta: {e}")
        
        # Calcul du MACD
        ema_12 = data['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = data['Close'].ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, adjust=False).mean()
        kpi_data[ticker]['MACD'] = {
            'MACD': macd,
            'Signal Line': signal
        }
    
    return kpi_data


def portfolio_performance(weights, mean_returns, cov_matrix):
    """
    Calcule la performance du portefeuille (rendement et écart-type).
    
    Args:
        weights (np.array): Poids du portefeuille
        mean_returns (pd.Series): Rendements moyens
        cov_matrix (pd.DataFrame): Matrice de covariance
        
    Returns:
        tuple: (rendement, écart-type)
    """
    returns = np.sum(mean_returns * weights)
    std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return returns, std


def negative_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    """
    Calcule le ratio de Sharpe négatif (pour minimisation).
    
    Args:
        weights (np.array): Poids du portefeuille
        mean_returns (pd.Series): Rendements moyens
        cov_matrix (pd.DataFrame): Matrice de covariance
        risk_free_rate (float): Taux sans risque
        
    Returns:
        float: Ratio de Sharpe négatif
    """
    p_returns, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(p_returns - risk_free_rate) / p_std


def max_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate):
    """
    Optimise le portefeuille pour maximiser le ratio de Sharpe.
    
    Args:
        mean_returns (pd.Series): Rendements moyens
        cov_matrix (pd.DataFrame): Matrice de covariance
        risk_free_rate (float): Taux sans risque
        
    Returns:
        scipy.optimize.OptimizeResult: Résultat de l'optimisation
    """
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix, risk_free_rate)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for asset in range(num_assets))
    result = minimize(
        negative_sharpe_ratio,
        num_assets * [1. / num_assets,],
        args=args,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )
    return result


def main():
    """Fonction principale pour exécuter l'analyse complète."""
    
    print("=" * 60)
    print("Analyseur de Portefeuille d'Actions avec IA")
    print("=" * 60)
    
    # Télécharger les données
    print("\n1. Téléchargement des données...")
    data = yf.download(TICKERS, start=START_DATE, end=END_DATE)
    print(f"Données téléchargées: {data.shape}")
    
    # Calculer les KPIs
    print("\n2. Calcul des KPIs...")
    kpi_data = calculate_kpis(TICKERS, START_DATE, END_DATE)
    print("KPIs calculés avec succès")
    
    # Analyse avec l'IA
    print("\n3. Analyse avec l'IA...")
    prompt = f"""Lis ces données {kpi_data} et fournis un résumé exécutif avec des recommandations"""
    try:
        analysis = output(prompt)
        print("\nRésumé exécutif:")
        print(analysis)
    except Exception as e:
        print(f"Erreur lors de l'analyse IA: {e}")
    
    # Optimisation du portefeuille (MPT)
    print("\n4. Optimisation du portefeuille (Modern Portfolio Theory)...")
    returns = data['Close'].pct_change(fill_method=None).dropna()
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    risk_free_rate = 0.04
    
    optimal_portfolio = max_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate)
    optimal_weights = optimal_portfolio.x
    weights_dict = {TICKERS[i]: round(optimal_weights[i], 2) for i in range(len(TICKERS))}
    
    print("\nAllocation optimale du portefeuille:")
    for ticker, weight in weights_dict.items():
        print(f"  {ticker}: {weight:.2%}")
    
    # Modèle Black-Litterman
    print("\n5. Application du modèle Black-Litterman...")
    df = yf.download(TICKERS, start=START_DATE, end=END_DATE)['Close']
    mu = expected_returns.mean_historical_return(df)
    S = risk_models.sample_cov(df)
    
    # Capitalisation boursière
    mcap = {}
    for ticker in TICKERS:
        stock = yf.Ticker(ticker)
        try:
            mcap[ticker] = stock.info['marketCap']
        except KeyError:
            mcap[ticker] = None
    
    mcap['SPY'] = 45000000000000
    
    # Croyances: Microsoft surperforme Google de 5%
    Q = np.array([0.05])
    P = np.zeros((1, len(TICKERS)))
    P[0, TICKERS.index('MSFT')] = 1
    P[0, TICKERS.index('GOOGL')] = -1
    
    risk_free_rate_bl = 0.001
    market_prices = df["SPY"]
    delta = black_litterman.market_implied_risk_aversion(market_prices)
    market_prior = black_litterman.market_implied_prior_returns(mcap, delta, S, risk_free_rate_bl)
    
    bl = BlackLittermanModel(
        S,
        Q=Q,
        P=P,
        pi=market_prior,
        market_weights=market_prior,
        risk_free_rate=risk_free_rate_bl
    )
    
    bl_returns = bl.bl_returns()
    bl_cov = bl.bl_cov()
    
    ef = EfficientFrontier(bl_returns, bl_cov)
    weights = ef.max_sharpe(risk_free_rate=risk_free_rate_bl)
    cleaned_weights = ef.clean_weights()
    
    print("\nAllocation optimale (Black-Litterman):")
    for ticker, weight in cleaned_weights.items():
        print(f"  {ticker}: {weight:.2%}")
    
    print("\nPerformance du portefeuille:")
    ef.portfolio_performance(verbose=True)
    
    print("\n" + "=" * 60)
    print("Analyse terminée!")
    print("=" * 60)


if __name__ == "__main__":
    main()
