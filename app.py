import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="CO2 Emissions Prediction",
    page_icon="🌍",
    layout="wide",
)

model = joblib.load("co2_model.pkl")

st.title("🌍 CO₂ Emissions Prediction App")
st.write(
    "This app predicts CO₂ emissions using GDP, population, primary energy consumption, "
    "and energy per capita."
)

st.sidebar.header("Input Features")

gdp_billion = st.sidebar.number_input(
    "GDP (Billion USD)",
    min_value=0.0,
    value=450.0,
    step=10.0,
)

gdp = gdp_billion * 1e9

population_million = st.sidebar.number_input(
    "Population (Million people)",
    min_value=0.0,
    value=112.0,
    step=1.0,
)

population = population_million * 1e6


primary_energy_consumption = st.sidebar.number_input(
    "Primary Energy Consumption (TWh)",
    min_value=0.0,
    value=12000.0,
    step=100.0,
)

energy_per_capita = st.sidebar.number_input(
    "Energy per Capita (kWh/person)",
    min_value=0.0,
    value=1500.0,
    step=10.0,
)


input_data = pd.DataFrame(
    {
        "gdp": [gdp],
        "population": [population],
        "primary_energy_consumption": [primary_energy_consumption],
        "energy_per_capita": [energy_per_capita],
    }
)

# ONE BUTTON ONLY
predict_button = st.sidebar.button("Predict CO₂ Emissions")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Input Data")
    st.dataframe(input_data)

with col2:
    st.subheader("Prediction Result")

    if predict_button:
        prediction = model.predict(input_data)[0]
        prediction_gt = prediction / 1000

        st.metric(
            label="Predicted CO₂ Emissions (Gigatonnes)",
            value=f"{prediction_gt:.2f} Gigatonnes",
        )
    else:
        st.info("Enter values in the sidebar and click Predict.")

st.divider()

st.subheader("Project Visualizations")

visuals = [
    ("Global CO₂ Emissions Over Time", "visuals/global_co2_trend.png"),
    ("Top 10 CO₂ Emitting Countries", "visuals/top_emitters.png"),
    ("CO₂ Emissions vs GDP", "visuals/co2_vs_gdp.png"),
    ("CO₂ Emissions vs Energy Consumption", "visuals/co2_vs_energy.png"),
    ("Correlation Heatmap", "visuals/correlation_heatmap.png"),
    ("Actual vs Predicted CO₂ Emissions", "visuals/model_predictions.png"),
    ("Feature Importance", "visuals/feature_importance.png"),
]

for title, path in visuals:
    st.markdown(f"### {title}")
    st.image(path, use_container_width=True)

st.divider()

st.caption(
    "Dataset: Our World in Data CO₂ dataset | Model: Random Forest Regressor"
)