# AI Stock Portfolio Analyzer

Analyseur de portefeuille d'actions utilisant l'intelligence artificielle pour générer des insights et optimiser les allocations de portefeuille.

## 🚀 Fonctionnalités

- 📊 **Calcul de KPIs financiers** : RSI, Bollinger Bands, P/E Ratio, Beta, MACD
- 🤖 **Analyse intelligente** : Utilisation d'OpenAI GPT-4 pour générer des insights
- 📈 **Optimisation de portefeuille** : Modern Portfolio Theory (MPT)
- 🎯 **Modèle Black-Litterman** : Optimisation avancée avec croyances personnalisées
- 📉 **Visualisations** : Graphiques des indicateurs techniques

## 📋 Prérequis

- Python 3.8 ou supérieur
- Clé API OpenAI ([obtenir une clé](https://platform.openai.com/api-keys))

## 🔧 Installation

1. **Clonez le repository** :
```bash
git clone <votre-repo-url>
cd aistocksanalyzer
```

2. **Créez un environnement virtuel** (recommandé) :
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

3. **Installez les dépendances** :
```bash
pip install -r requirements.txt
```

4. **Configurez votre clé API** :
   - Copiez le fichier `.env.example` vers `.env`
   - Éditez `.env` et ajoutez votre clé API OpenAI :
   ```
   OPENAI_API_KEY=votre_cle_api_ici
   ```

## 💻 Utilisation

Exécutez le script principal :
```bash
python ai_for_stock_portfolio_.py
```

Le script effectuera :
1. Le téléchargement des données de marché
2. Le calcul des KPIs pour chaque actif
3. L'analyse avec l'IA pour générer un résumé exécutif
4. L'optimisation du portefeuille avec MPT
5. L'application du modèle Black-Litterman

## 📁 Structure du projet

```
aistocksanalyzer/
├── ai_for_stock_portfolio_.py  # Script principal
├── requirements.txt             # Dépendances Python
├── .env.example                 # Exemple de fichier de configuration
├── .gitignore                   # Fichiers à ignorer par Git
└── README.md                    # Documentation
```

## ⚙️ Configuration

Vous pouvez modifier les paramètres suivants dans le script :

- `ASSETS` : Liste des actifs à analyser
- `START_YEAR` / `END_YEAR` : Période d'analyse
- `TICKERS` : Symboles des tickers à analyser
- `risk_free_rate` : Taux sans risque pour l'optimisation

## 🔒 Sécurité

⚠️ **Important** : Ne commitez jamais votre fichier `.env` contenant votre clé API. Il est déjà inclus dans `.gitignore` pour votre sécurité.

## 📚 Technologies utilisées

- **yfinance** : Téléchargement des données de marché
- **pandas / numpy** : Traitement des données
- **matplotlib** : Visualisations
- **scipy** : Optimisation mathématique
- **PyPortfolioOpt** : Optimisation de portefeuille
- **langchain-openai** : Intégration avec OpenAI GPT-4
- **python-dotenv** : Gestion des variables d'environnement

## 📝 Notes

- Le script utilise des données historiques de Yahoo Finance
- Les calculs de KPIs peuvent prendre quelques minutes selon le nombre d'actifs
- L'utilisation de l'API OpenAI génère des coûts selon votre plan

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une issue ou une pull request.

## 📄 Licence

Ce projet est fourni tel quel, sans garantie.

## 👤 Auteur

Généré à partir d'un notebook Colab original.

