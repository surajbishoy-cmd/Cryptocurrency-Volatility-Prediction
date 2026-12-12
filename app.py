
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Cryptocurrency Volatility Prediction",
    page_icon="₿",
    layout="wide"
)

st.title("₿ Cryptocurrency Volatility Prediction")

st.write(
    "Predict future cryptocurrency volatility "
    "using historical market data and Machine Learning."
)


# ==========================================
# 2. LOAD MODEL AND DATASET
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
# 3. MAIN APPLICATION
# ==========================================

try:

    model = load_model()
    df = load_data()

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

    # ======================================
    # 4. MODEL PERFORMANCE METRICS
    # ======================================

    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "MAE",
            "0.024259"
        )

    with col2:
        st.metric(
            "RMSE",
            "0.044313"
        )

    with col3:
        st.metric(
            "R² Score",
            "0.185572"
        )

    st.caption(
        "Metrics calculated using the unseen test dataset."
    )

    st.divider()

    # ======================================
    # 5. FEATURE IMPORTANCE
    # ======================================

    st.subheader("Feature Importance")

    # Extract Random Forest from the trained pipeline
    rf_model = model.named_steps["model"]

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": rf_model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=True
    )

    st.bar_chart(
        importance_df.set_index("Feature")
    )

    st.divider()

    # ======================================
    # 6. CRYPTOCURRENCY SELECTION
    # ======================================

    st.subheader("Select Cryptocurrency")

    crypto_list = sorted(
        df["crypto_name"].dropna().unique()
    )

    selected_crypto = st.selectbox(
        "Choose a cryptocurrency",
        crypto_list
    )

    crypto_data = df[
        df["crypto_name"] == selected_crypto
    ].sort_values("date")

    latest_row = crypto_data.iloc[-1]

    st.write(
        "Latest available historical date:",
        latest_row["date"].strftime("%Y-%m-%d")
    )

    # ======================================
    # 7. HISTORICAL PRICE CHART
    # ======================================

    st.subheader("Historical Price Trend")

    price_chart_data = crypto_data.set_index(
        "date"
    )["close"]

    st.line_chart(price_chart_data)

    st.divider()

    # ======================================
    # 8. HISTORICAL VOLATILITY CHART
    # ======================================

    st.subheader("Historical Volatility Trend")

    volatility_chart_data = crypto_data.set_index(
        "date"
    )["volatility_7d"]

    st.line_chart(volatility_chart_data)

    st.divider()

    # ======================================
    # 9. VOLATILITY PREDICTION
    # ======================================

    st.subheader("Predict Future Volatility")

    if st.button(
        "Predict Volatility",
        type="primary"
    ):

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
            "This prediction estimates volatility over the "
            "next 7 available return observations, not "
            "necessarily 7 calendar days. It is based on "
            "historical data and is not a live market forecast."
        )

except Exception as e:

    st.error(f"Application error: {e}")


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Cryptocurrency Volatility Prediction | "
    "Machine Learning Project | Random Forest Regression"
)
