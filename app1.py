
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CryptoVision | Analytics",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1a, #10172a);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #0b1120;
    border-right: 1px solid #26324b;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #c4b5fd;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
}

.metric-card {
    background: linear-gradient(135deg, #17233c, #202b49);
    border: 1px solid #344563;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 24px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6d28d9, #4338ca);
    color: white;
    border: none;
}

div[data-baseweb="select"] > div {
    background-color: #17233c;
    border-color: #344563;
}

[data-testid="stMetric"] {
    background: #17233c;
    border: 1px solid #344563;
    padding: 16px;
    border-radius: 12px;
}

hr {
    border-color: #26324b;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("best_crypto_volatility_model.pkl")


@st.cache_data
def load_data():
    data = pd.read_csv(
        "data/feature_engineered_crypto_data.csv"
    )

    data["date"] = pd.to_datetime(data["date"])

    return data


# ==========================================
# 4. MODEL FEATURES
# ==========================================

features = [
    "daily_return",
    "absolute_return",
    "volatility_7d",
    "volatility_14d",
    "moving_avg_7d",
    "moving_avg_14d",
    "price_range_pct",
    "volume",
    "marketCap",
    "volume_marketcap_ratio"
]


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    """
    <h1 style='color:#a78bfa; font-size:27px;'>
        ₿ CryptoVision
    </h1>
    <p style='color:#94a3b8; font-size:13px;'>
        Cryptocurrency Intelligence Platform
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Market Analytics",
        "Volatility Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <p style='color:#94a3b8; font-size:12px;'>
    MACHINE LEARNING MODEL
    </p>
    <h4 style='color:#a78bfa;'>Random Forest Regressor</h4>
    <p style='color:#94a3b8; font-size:12px;'>
    Historical Data Based Prediction
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 6. MAIN APPLICATION
# ==========================================

try:

    model = load_model()
    df = load_data()

    crypto_list = sorted(
        df["crypto_name"].dropna().unique()
    )

    # Extract Random Forest from pipeline
    rf_model = model.named_steps["model"]

    # Feature importance
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": rf_model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=True
    )

    # ======================================
    # PAGE 1: OVERVIEW
    # ======================================

    if page == "Overview":

        st.markdown(
            "<div class='main-title'>Dashboard Overview</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div class='subtitle'>"
            "Monitor cryptocurrency markets and machine learning performance."
            "</div>",
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Cryptocurrencies</div>
                    <div class="metric-value">{len(crypto_list)}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Historical Records</div>
                    <div class="metric-value">{len(df):,}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                """
                <div class="metric-card">
                    <div class="metric-label">ML Algorithm</div>
                    <div class="metric-value" style="font-size:21px;">
                        Random Forest
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            "<div class='section-title'>Model Performance</div>",
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("MAE", "0.024259")
        c2.metric("RMSE", "0.044313")
        c3.metric("R² Score", "0.185572")

        st.caption(
            "Metrics calculated on the unseen test dataset."
        )

        st.markdown("---")

        st.markdown(
            "<div class='section-title'>Feature Importance</div>",
            unsafe_allow_html=True
        )

        st.bar_chart(
            importance_df.set_index("Feature"),
            horizontal=True
        )

        st.info(
            "Navigate to Market Analytics to explore historical "
            "price and volatility trends, or open Volatility "
            "Prediction to generate a prediction."
        )

    # ======================================
    # PAGE 2: MARKET ANALYTICS
    # ======================================

    elif page == "Market Analytics":

        st.markdown(
            "<div class='main-title'>Market Analytics</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div class='subtitle'>"
            "Explore historical cryptocurrency market behaviour."
            "</div>",
            unsafe_allow_html=True
        )

        selected_crypto = st.selectbox(
            "Select Cryptocurrency",
            crypto_list
        )

        crypto_data = df[
            df["crypto_name"] == selected_crypto
        ].sort_values("date")

        latest_row = crypto_data.iloc[-1]

        st.caption(
            "Latest available historical date: "
            + latest_row["date"].strftime("%Y-%m-%d")
        )

        st.markdown(
            "<div class='section-title'>Historical Price Trend</div>",
            unsafe_allow_html=True
        )

        price_data = crypto_data.set_index("date")["close"]

        st.line_chart(price_data)

        st.markdown(
            "<div class='section-title'>Historical Volatility Trend</div>",
            unsafe_allow_html=True
        )

        volatility_data = crypto_data.set_index("date")[
            "volatility_7d"
        ]

        st.line_chart(volatility_data)

        st.markdown(
            "<div class='section-title'>Market Information</div>",
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Latest Closing Price",
            f"{latest_row['close']:,.6f}"
        )

        c2.metric(
            "Trading Volume",
            f"{latest_row['volume']:,.2f}"
        )

        c3.metric(
            "Market Capitalization",
            f"{latest_row['marketCap']:,.2f}"
        )

    # ======================================
    # PAGE 3: VOLATILITY PREDICTION
    # ======================================

    elif page == "Volatility Prediction":

        st.markdown(
            "<div class='main-title'>Volatility Prediction</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div class='subtitle'>"
            "Estimate future cryptocurrency volatility using "
            "your trained Random Forest model."
            "</div>",
            unsafe_allow_html=True
        )

        selected_crypto = st.selectbox(
            "Choose Cryptocurrency",
            crypto_list,
            key="prediction_crypto"
        )

        crypto_data = df[
            df["crypto_name"] == selected_crypto
        ].sort_values("date")

        latest_row = crypto_data.iloc[-1]

        st.markdown(
            "<div class='metric-card'>"
            "<div class='metric-label'>Selected Cryptocurrency</div>"
            f"<div class='metric-value'>{selected_crypto}</div>"
            "</div>",
            unsafe_allow_html=True
        )

        st.write("")

        st.write(
            "Latest available historical date:",
            latest_row["date"].strftime("%Y-%m-%d")
        )

        if st.button("Predict Future Volatility"):

            input_data = pd.DataFrame(
                [latest_row[features].to_dict()],
                columns=features
            )

            prediction_log = model.predict(input_data)[0]

            prediction = np.expm1(prediction_log)

            st.success("Prediction completed successfully!")

            st.metric(
                "Predicted Future 7-Observation Volatility",
                f"{prediction:.6f}"
            )

            st.caption(
                "This estimates volatility over the next seven "
                "available return observations, not necessarily "
                "seven calendar days. It is based on historical "
                "data and is not a live market forecast."
            )

    # ======================================
    # PAGE 4: ABOUT PROJECT
    # ======================================

    elif page == "About Project":

        st.markdown(
            "<div class='main-title'>About CryptoVision</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div class='subtitle'>"
            "Machine Learning Based Cryptocurrency Volatility Forecasting"
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown("### Project Overview")

        st.write(
            "This project uses historical cryptocurrency market data "
            "and machine learning techniques to estimate future "
            "market volatility."
        )

        st.markdown("### Technologies Used")

        st.write(
            "- Python 3.11\n"
            "- Pandas and NumPy\n"
            "- Scikit-learn\n"
            "- Random Forest Regression\n"
            "- Streamlit\n"
            "- Joblib\n"
            "- Matplotlib and Seaborn"
        )

        st.markdown("### Model Information")

        st.write(
            "Algorithm: Random Forest Regressor"
        )

        st.write(
            "Evaluation: MAE, MSE, RMSE and R²"
        )

        st.write(
            "Dataset: Historical records covering 56 cryptocurrencies."
        )

        st.markdown("### Disclaimer")

        st.info(
            "This application is an educational machine learning "
            "project. Predictions are based on historical data and "
            "should not be considered financial advice or a guarantee "
            "of future market behaviour."
        )


except Exception as e:

    st.error(f"Application error: {e}")


# ==========================================
# 7. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style='text-align:center; color:#64748b; font-size:12px;'>
        CryptoVision | Cryptocurrency Volatility Prediction<br>
        Powered by Python, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)

