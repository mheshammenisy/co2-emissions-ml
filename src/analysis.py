import os
import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

DATA_PATH = "data/owid_co2_data.csv"

VISUALS_DIR = "visuals"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100

SELECTED_COLUMNS = [
    "country",
    "year",
    "population",
    "gdp",
    "co2",
    "energy_per_capita",
    "primary_energy_consumption",
]


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    df = df[SELECTED_COLUMNS].copy()

    df = df.dropna(subset=["co2", "gdp", "population"])
    df = df[df["year"] >= 1960]
    df = df[df["country"] != "World"]

    return df


def save_global_co2_trend(df):
    global_co2 = df.groupby("year")["co2"].sum().reset_index()

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=global_co2, x="year", y="co2")

    plt.title("Global CO2 Emissions Over Time")
    plt.xlabel("Year")
    plt.ylabel("CO2 Emissions")
    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/global_co2_trend.png")
    plt.close()


def save_top_emitters_chart(df):
    top_emitters = (
        df.groupby("country")["co2"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    top_emitters.plot(kind="bar")

    plt.title("Top 10 CO2 Emitting Countries")
    plt.xlabel("Country")
    plt.ylabel("Total CO2 Emissions")
    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/top_emitters.png")
    plt.close()


def save_co2_vs_gdp_chart(df):
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="gdp",
        y="co2",
        alpha=0.6,
    )

    plt.title("CO2 Emissions vs GDP")
    plt.xlabel("GDP")
    plt.ylabel("CO2 Emissions")
    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/co2_vs_gdp.png")
    plt.close()


def save_co2_vs_energy_chart(df):
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="primary_energy_consumption",
        y="co2",
        alpha=0.6,
    )

    plt.title("CO2 Emissions vs Energy Consumption")
    plt.xlabel("Primary Energy Consumption")
    plt.ylabel("CO2 Emissions")
    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/co2_vs_energy.png")
    plt.close()

def save_correlation_heatmap(df):
    corr = df[[
        "co2",
        "gdp",
        "population",
        "energy_per_capita",
        "primary_energy_consumption"
    ]].corr()

    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm")

    plt.title("Correlation Matrix")
    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/correlation_heatmap.png")
    plt.close()

def train_model(df):
    ml_df = df.dropna(
        subset=[
            "co2",
            "gdp",
            "population",
            "primary_energy_consumption",
            "energy_per_capita",
        ]
    )

    features = [
        "gdp",
        "population",
        "primary_energy_consumption",
        "energy_per_capita",
    ]

    X = ml_df[features]
    y = ml_df["co2"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    return model, y_test, predictions, r2, mae

def save_feature_importance(model, features):


    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": importance
    }).sort_values(by="importance", ascending=False)

    plt.figure(figsize=(8,6))

    plt.bar(importance_df["feature"], importance_df["importance"])

    plt.title("Feature Importance in CO2 Prediction Model")
    plt.xlabel("Feature")
    plt.ylabel("Importance")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/feature_importance.png")
    plt.close()

def save_model_predictions_chart(y_test, predictions):
    plt.figure(figsize=(10, 6))

    plt.scatter(y_test, predictions, alpha=0.6)

    plt.xlabel("Actual CO2 Emissions")
    plt.ylabel("Predicted CO2 Emissions")
    plt.title("Actual vs Predicted CO2 Emissions")
    plt.tight_layout()

    plt.savefig(f"{VISUALS_DIR}/model_predictions.png")
    plt.close()


def main():
    os.makedirs(VISUALS_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    df = clean_data(df)

    save_global_co2_trend(df)
    save_top_emitters_chart(df)
    save_co2_vs_gdp_chart(df)
    save_co2_vs_energy_chart(df)
    save_correlation_heatmap(df)

    model, y_test, predictions, r2, mae = train_model(df)
    features = [
        "gdp",
        "population",
        "primary_energy_consumption",
        "energy_per_capita",
    ]

    save_feature_importance(model, features)
    joblib.dump(model, "co2_model.pkl")
    save_model_predictions_chart(y_test, predictions)

    logging.basicConfig(level=logging.INFO)
    logging.info("Model Performance")
    logging.info(f"R2 Score: {r2:.3f}")
    logging.info(f"Mean Absolute Error: {mae:.2f}")

    print("\nVisuals saved successfully.")


if __name__ == "__main__":
    main()