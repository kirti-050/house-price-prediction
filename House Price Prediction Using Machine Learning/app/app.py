import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------

st.set_page_config(
    page_title="AI-Powered House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

# -------------------------------------------------------
# CACHE MODELS
# -------------------------------------------------------

@st.cache_resource
def load_models():

    BASE_DIR = Path(__file__).resolve().parent.parent

    linear_model = joblib.load(
        BASE_DIR / "models" / "house_price_model.pkl"
    )

    rf_model = joblib.load(
        BASE_DIR / "models" / "random_forest_model.pkl"
    )

    feature_names = joblib.load(
        BASE_DIR / "models" / "feature_names.pkl"
    )

    metrics = joblib.load(
        BASE_DIR / "models" / "metrics.pkl"
    )

    return linear_model, rf_model, feature_names, metrics


linear_model, rf_model, feature_names, metrics = load_models()

# -------------------------------------------------------
# TITLE
# -------------------------------------------------------

st.title("🏡 AI-Powered House Price Prediction System")

st.markdown("""
Predict residential property prices using Machine Learning.

This application compares predictions from **Linear Regression** and **Random Forest Regression**.
""")

st.divider()

# -------------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------------

st.subheader("📊 Model Performance")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Linear Regression R²",
        f"{metrics['Linear Regression']['R2']:.3f}"
    )

with c2:
    st.metric(
        "Random Forest R²",
        f"{metrics['Random Forest']['R2']:.3f}"
    )

with c3:
    best = max(
        metrics,
        key=lambda x: metrics[x]["R2"]
    )

    st.metric(
        "Higher R2 (this split)", best
    )

st.caption(
    "Note: R² scores above are from a single train/test split. Cross-validation shows both models perform comparably overall."
)

st.divider()

# -------------------------------------------------------
# PROPERTY DETAILS
# -------------------------------------------------------

st.header("🏠 Property Details")

left, right = st.columns(2)

with left:

    area = st.number_input(
        "Area (sq ft)",
        min_value=1000,
        max_value=20000,
        value=5000
    )

    bedrooms = st.selectbox(
        "Bedrooms",
        [1,2,3,4,5,6],
        index=2
    )

    bathrooms = st.selectbox(
        "Bathrooms",
        [1,2,3,4],
        index=1
    )

with right:

    stories = st.selectbox(
        "Stories",
        [1,2,3,4],
        index=1
    )

    parking = st.selectbox(
        "Parking",
        [0,1,2,3],
        index=1
    )

    furnishing = st.radio(
        "Furnishing Status",
        (
            "furnished",
            "semi-furnished",
            "unfurnished"
        )
    )

st.divider()

# -------------------------------------------------------
# ADDITIONAL FEATURES
# -------------------------------------------------------

st.subheader("Additional Features")

c1, c2, c3 = st.columns(3)

with c1:

    mainroad = st.checkbox("Main Road")

    guestroom = st.checkbox("Guest Room")

with c2:

    basement = st.checkbox("Basement")

    hotwaterheating = st.checkbox("Hot Water Heating")

with c3:

    airconditioning = st.checkbox("Air Conditioning")

    prefarea = st.checkbox("Preferred Area")

st.divider()

predict_button = st.button(
    "🔮 Predict House Price",
    use_container_width=True
)

# -------------------------------------------------------
# PREDICTION
# -------------------------------------------------------

if predict_button:

    if area <= 0:

        st.error("Area must be greater than zero.")

    else:

        input_data = {

            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "parking": parking,

            "mainroad_yes": int(mainroad),
            "guestroom_yes": int(guestroom),
            "basement_yes": int(basement),
            "hotwaterheating_yes": int(hotwaterheating),
            "airconditioning_yes": int(airconditioning),
            "prefarea_yes": int(prefarea),
        }

        for col in feature_names:
            if col.startswith("furnishingstatus_"):
                input_data[col] = 1 if col == f"furnishingstatus_{furnishing}" else 0

        # ---------------------------------------
        # CREATE DATAFRAME
        # ---------------------------------------

        input_df = pd.DataFrame([input_data])

        input_df = input_df.reindex(
            columns=feature_names,
            fill_value=0
        )

        # ---------------------------------------
        # PREDICTIONS
        # ---------------------------------------

        with st.spinner("Predicting House Price..."):

            lr_prediction = linear_model.predict(input_df)[0]

            rf_prediction = rf_model.predict(input_df)[0]

        st.success("Prediction Completed Successfully!")

        st.divider()

        # ---------------------------------------
        # PREDICTIONS
        # ---------------------------------------

        st.header("🏠 Predicted House Prices")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Linear Regression",
                f"₹{lr_prediction:,.0f}"
            )

        with col2:

            st.metric(
                "Random Forest",
                f"₹{rf_prediction:,.0f}"
            )

        # ---------------------------------------
        # DIFFERENCE
        # ---------------------------------------

        difference = abs(
            lr_prediction - rf_prediction
        )

        st.info(
            f"Difference between both models: ₹{difference:,.0f}"
        )

        st.divider()

        # ---------------------------------------
        # MODEL COMPARISON
        # ---------------------------------------

        st.header("🏆 Model Comparison")

        c1, c2, c3 = st.columns(3)

        with c1:

            st.write("### Linear Regression")
            
            st.write(
                f"R² : {metrics['Linear Regression']['R2']:.3f}"
            )
            
            st.write(
                f"MAE : ₹{metrics['Linear Regression']['MAE']:,.0f}"
            )
            
            st.write(
                f"RMSE : ₹{metrics['Linear Regression']['RMSE']:,.0f}"
            )

        with c2:

            st.write("### Random Forest")

            st.write(
                f"R² : {metrics['Random Forest']['R2']:.3f}"
            )

            st.write(
                f"MAE : ₹{metrics['Random Forest']['MAE']:,.0f}"
            )

            st.write(
                f"RMSE : ₹{metrics['Random Forest']['RMSE']:,.0f}"
            )

        with c3:

            recommended = max(
                metrics,
                key=lambda x: metrics[x]["R2"]
            )

            st.metric(
                "Recommended",
                recommended
            )

        # ---------------------------------------
        # WHY RECOMMENDED
        # ---------------------------------------

        st.info(

            f"""
**About the models above**

Both models perform comparably on this dataset (R² ≈ 0.63 under cross-validation).
{recommended} scored marginally higher in this particular comparison, but the gap is
small enough that either model's prediction can reasonably be trusted.
"""
        )

        st.divider()

        # ---------------------------------------
        # HOUSE CATEGORY
        # ---------------------------------------

        final_prediction = (
            lr_prediction
            if recommended == "Linear Regression"
            else rf_prediction
        )

        st.header("📈 Property Category")

        if final_prediction >= 10000000:

            st.success(
                "🏡 Luxury Property"
            )

        elif final_prediction >= 6000000:

            st.info(
                "🏠 Premium Property"
            )

        else:

            st.warning(
                "🏘️ Standard Property"
            )

# -------------------------------------------------------
# ABOUT PROJECT
# -------------------------------------------------------

st.divider()

with st.expander("ℹ️ About This Project"):

    st.markdown("""
## 🏡 AI-Powered House Price Prediction System

This project predicts residential house prices using Machine Learning.

### 📊 Models Used

- Linear Regression
- Random Forest Regression

### ⚙️ Technologies

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Joblib

### 📌 Features Used

- Area
- Bedrooms
- Bathrooms
- Stories
- Parking
- Main Road
- Guest Room
- Basement
- Hot Water Heating
- Air Conditioning
- Preferred Area
- Furnishing Status

### 🎯 Objective

To estimate house prices based on different property characteristics and compare predictions from multiple machine learning models.
""")

# -------------------------------------------------------
# FOOTER
# -------------------------------------------------------

st.divider()

st.caption(
    "Built by Kirti Srivastava | AI & Data Science Portfolio Project"
)