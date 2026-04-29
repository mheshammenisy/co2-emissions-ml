import joblib
import pandas as pd

# load trained model
model = joblib.load("co2_model.pkl")

# example input data
data = {
    "gdp": [500000000000],
    "population": [80000000],
    "primary_energy_consumption": [15000],
    "energy_per_capita": [180]
}

df = pd.DataFrame(data)

prediction = model.predict(df)

print("Predicted CO2 emissions:")
print(prediction[0])