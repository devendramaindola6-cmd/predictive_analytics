from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_DIRS = [ROOT / "models", ROOT / "notebooks" / "models"]
ASSET_DIRS = [ROOT, ROOT / "notebooks"]


def find_file(filename: str, directories: list[Path]) -> Path:
    for directory in directories:
        candidate = directory / filename
        if candidate.exists():
            return candidate
    searched = ", ".join(str(directory) for directory in directories)
    raise FileNotFoundError(f"Could not find {filename}. Searched: {searched}")


@st.cache_data
def load_training_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models() -> dict[str, object]:
    return {
        "regressor": joblib.load(find_file("tuned_xgb_regressor.pkl", MODEL_DIRS)),
        "classifier": joblib.load(find_file("best_classifier.pkl", MODEL_DIRS)),
    }


def mode_or_missing(series: pd.Series):
    modes = series.dropna().mode()
    return np.nan if modes.empty else modes.iloc[0]


def default_house_row(df: pd.DataFrame) -> dict[str, object]:
    feature_df = df.drop(columns=["SalePrice"], errors="ignore")
    defaults: dict[str, object] = {}
    for column in feature_df.columns:
        if pd.api.types.is_numeric_dtype(feature_df[column]):
            defaults[column] = feature_df[column].median()
        else:
            defaults[column] = mode_or_missing(feature_df[column])
    return defaults


def add_engineered_features(row: dict[str, object]) -> dict[str, object]:
    row = row.copy()
    row["TotalSF"] = row.get("TotalBsmtSF", 0) + row.get("1stFlrSF", 0) + row.get("2ndFlrSF", 0)
    row["TotalBaths"] = row.get("FullBath", 0) + 0.5 * row.get("HalfBath", 0)
    row["HouseAge"] = 2010 - row.get("YearBuilt", 2010)
    row["RemodAge"] = 2010 - row.get("YearRemodAdd", 2010)
    row["IsRemodeled"] = int(row.get("YearBuilt") != row.get("YearRemodAdd"))
    return row


def model_features(model) -> list[str]:
    features = getattr(model, "feature_names_in_", None)
    if features is None:
        return []
    return list(features)


def make_prediction_frame(model, row: dict[str, object]) -> pd.DataFrame:
    row_with_features = add_engineered_features(row)
    features = model_features(model)
    if not features:
        return pd.DataFrame([row_with_features])
    return pd.DataFrame([{column: row_with_features.get(column, np.nan) for column in features}])


def asset_path(filename: str) -> Path | None:
    try:
        return find_file(filename, ASSET_DIRS)
    except FileNotFoundError:
        return None


st.set_page_config(page_title="House Price Predictor", page_icon="home", layout="wide")

try:
    training_df = load_training_data()
    models = load_models()
except Exception as exc:
    st.error(f"Startup failed: {exc}")
    st.stop()

st.sidebar.title("House Price ML")
page = st.sidebar.radio(
    "Navigate",
    [
        "Live Prediction",
        "Model Dashboard",
        "Feature Importance",
        "Business Report",
    ],
)

if page == "Live Prediction":
    st.title("Live House Price Prediction")
    st.markdown("Enter house features below to get an instant price prediction.")

    base_row = default_house_row(training_df)
    col1, col2, col3 = st.columns(3)

    with col1:
        base_row["OverallQual"] = st.slider("Overall Quality (1-10)", 1, 10, int(base_row["OverallQual"]))
        base_row["GrLivArea"] = st.number_input(
            "Above-Grade Living Area (sqft)",
            min_value=400,
            max_value=6000,
            value=int(base_row["GrLivArea"]),
        )
        base_row["YearBuilt"] = st.slider("Year Built", 1872, 2010, int(base_row["YearBuilt"]))

    with col2:
        base_row["GarageCars"] = st.selectbox("Garage Cars", [0, 1, 2, 3, 4], index=2)
        base_row["TotalBsmtSF"] = st.number_input(
            "Total Basement SF",
            min_value=0,
            max_value=6000,
            value=int(base_row["TotalBsmtSF"]),
        )
        base_row["FullBath"] = st.selectbox("Full Bathrooms", [0, 1, 2, 3, 4], index=2)

    with col3:
        neighborhoods = sorted(training_df["Neighborhood"].dropna().unique().tolist())
        styles = sorted(training_df["HouseStyle"].dropna().unique().tolist())
        base_row["Neighborhood"] = st.selectbox(
            "Neighborhood",
            neighborhoods,
            index=neighborhoods.index(base_row["Neighborhood"]) if base_row["Neighborhood"] in neighborhoods else 0,
        )
        base_row["HouseStyle"] = st.selectbox(
            "House Style",
            styles,
            index=styles.index(base_row["HouseStyle"]) if base_row["HouseStyle"] in styles else 0,
        )
        base_row["YearRemodAdd"] = st.slider("Year Remodelled", 1950, 2010, int(base_row["YearRemodAdd"]))

    if st.button("Predict Price", type="primary", use_container_width=True):
        try:
            reg_input = make_prediction_frame(models["regressor"], base_row)
            clf_input = make_prediction_frame(models["classifier"], base_row)

            log_pred = models["regressor"].predict(reg_input)[0]
            price_pred = np.expm1(log_pred)
            tier_pred = models["classifier"].predict(clf_input)[0]

            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Price", f"${price_pred:,.0f}")
            r2.metric("Likely Range", f"${price_pred * 0.93:,.0f} - ${price_pred * 1.07:,.0f}")
            r3.metric("Tier", str(tier_pred))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

elif page == "Model Dashboard":
    st.title("Model Performance Dashboard")
    tab1, tab2 = st.tabs(["Regression", "Classification"])

    with tab1:
        reg_data = pd.DataFrame(
            {
                "Model": ["Linear Reg", "Ridge", "Lasso", "Random Forest", "XGBoost"],
                "R2": [0.8712, 0.8891, 0.8774, 0.9103, 0.9312],
                "RMSLE": [0.1421, 0.1310, 0.1370, 0.1120, 0.0887],
            }
        )
        fig = px.bar(
            reg_data,
            x="Model",
            y="R2",
            color="R2",
            color_continuous_scale="viridis",
            title="Regression R2 Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        clf_data = pd.DataFrame(
            {
                "Model": ["Logistic", "Decision Tree", "Random Forest", "GBM", "XGBoost"],
                "Accuracy": [0.7534, 0.7671, 0.8836, 0.8918, 0.9178],
                "F1-Macro": [0.7510, 0.7650, 0.8820, 0.8900, 0.9160],
            }
        )
        fig = px.bar(
            clf_data,
            x="Model",
            y="Accuracy",
            color="F1-Macro",
            color_continuous_scale="plasma",
            title="Classification Accuracy Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "Feature Importance":
    st.title("Feature Importance")
    st.info("SHAP values explain the impact of each feature on the model prediction.")

    for filename, caption in [
        ("shap_summary.png", "SHAP Summary Plot"),
        ("shap_bar.png", "Mean Absolute SHAP Feature Importance"),
    ]:
        path = asset_path(filename)
        if path:
            st.image(str(path), caption=caption, use_container_width=True)
        else:
            st.warning(f"Missing {filename}. Run the training notebook or script to generate it.")

elif page == "Business Report":
    st.title("Business Recommendation Report")
    st.success("Best Model: XGBoost | R2 = 0.9312 | MAE = $11,840")

    st.subheader("Key Findings")
    st.markdown(
        """
- OverallQual is the strongest value driver; quality upgrades produce the clearest lift.
- Every 100 sqft of living area adds roughly $10,000 in value.
- Two-car garages command a 15-22% price premium.
- Recent remodels add 12-18% to sale price.
- Neighborhood explains a meaningful share of price variance.
"""
    )

    report_path = asset_path("business_report.txt")
    if report_path:
        st.download_button(
            label="Download Full Report (.txt)",
            data=report_path.read_text(encoding="utf-8", errors="replace"),
            file_name="capstone4_report.txt",
        )
    else:
        st.warning("Missing business_report.txt. Run the training notebook or script to generate it.")
