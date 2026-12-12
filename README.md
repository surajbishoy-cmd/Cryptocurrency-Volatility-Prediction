# Cryptocurrency Volatility Prediction

### Machine Learning-Based Cryptocurrency Volatility Forecasting

## 1. Project Overview

This project uses machine learning to predict cryptocurrency volatility based on historical market data. It analyzes historical cryptocurrency prices, trading volume, and market capitalization to identify patterns and estimate future volatility.

The project uses a Random Forest Regression model and provides an interactive web application developed using Streamlit.

## 2. Objectives

- Analyze historical cryptocurrency market data.
- Perform data cleaning and exploratory data analysis.
- Engineer meaningful features for volatility prediction.
- Train and optimize a machine learning model.
- Evaluate model performance using regression metrics.
- Develop an interactive web application for market analytics and volatility prediction.

## 3. Dataset Description

The dataset contains approximately:

- 72,946 historical records.
- 56 cryptocurrencies.
- Historical data covering approximately 2013–2022.

Important columns include:
- Timestamp and date
- Cryptocurrency name
- Open, High, Low and Close prices
- Trading volume
- Market capitalization

## 4. Data Preprocessing

The preprocessing steps include:

- Removing unnecessary index columns.
- Checking duplicate records.
- Handling invalid OHLC values.
- Identifying zero values in market data.
- Replacing invalid zero values with missing values where appropriate.
- Sorting records by cryptocurrency and date.

## 5. Feature Engineering

The following features were created:

- Daily Return
- Absolute Return
- 7-Day Rolling Volatility
- 14-Day Rolling Volatility
- 7-Day Moving Average
- 14-Day Moving Average
- Price Range Percentage
- Volume
- Market Capitalization
- Volume-to-Market-Capitalization Ratio

The target variable is the standard deviation of the next seven available return observations for each cryptocurrency.

## 6. Machine Learning Model

**Algorithm:** Random Forest Regression

Hyperparameter tuning was performed using RandomizedSearchCV with TimeSeriesSplit cross-validation and purging of overlapping target windows.

Best hyperparameters:

- Number of estimators: 251
- Maximum depth: 20
- Maximum features: sqrt
- Minimum samples per leaf: 4
- Minimum samples to split: 9

The trained model is saved as:

`best_crypto_volatility_model.pkl`

## 7. Model Evaluation

Final test-set performance:

| Metric | Result |
|---|---:|
| MAE | 0.02426 |
| MSE | 0.001964 |
| RMSE | 0.04431 |
| R² Score | 0.18557 |

## 8. Web Application

The interactive Streamlit application is implemented in `app1.py`.

It contains four main sections:

1. **Overview:** Project statistics, model performance and feature importance.
2. **Market Analytics:** Historical cryptocurrency prices, volatility trends and market statistics.
3. **Volatility Prediction:** Cryptocurrency selection and model-based volatility prediction.
4. **About Project:** Project information, technologies and limitations.

The interface uses a dark theme and sidebar navigation.

## 9. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## 10. Project Structure

```text
cyptocurrency volatility prediction/
│
├── app1.py
├── app.py
├── best_crypto_volatility_model.pkl
├── requirements.txt
├── README.md
│
├── data/
│   ├── dataset.csv
│   ├── cleaned_crypto_data.csv
│   └── feature_engineered_crypto_data.csv
│
├── notebook/
│   ├── 01_Crypto_Volatility_Prediction.ipynb
│   ├── 02_Crypto_EDA.ipynb
│   └── 03_Feature_Engineering_and_Modeling.ipynb
│
├── visualizations/
│
└── documentation/
    ├── HLD.pdf
    ├── LLD.pdf
    └── Project_Architecture.png
```

## 11. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit application

```bash
python -m streamlit run app1.py
```

### Step 3: Open the local URL

Streamlit will display a local URL in the terminal. Open it in your browser.

## 12. Limitations

- Predictions are based on historical market data, not a live market feed.
- The dataset covers a historical period and may not represent current market conditions.
- Cryptocurrency markets are highly unpredictable.
- The model provides a volatility estimate, not a cryptocurrency price prediction or investment recommendation.

## 13. Conclusion

This project demonstrates the application of machine learning techniques to cryptocurrency volatility forecasting. It combines data preprocessing, exploratory analysis, feature engineering, time-series-aware model validation, Random Forest regression, and an interactive Streamlit dashboard.

The project provides an analytical platform for exploring historical cryptocurrency market behavior and estimating future volatility.