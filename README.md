# CO₂ Emissions Prediction with Machine Learning

This project analyzes global CO₂ emissions and builds a machine learning model to predict emissions based on economic and energy indicators.

## Dataset
Source: **Our World in Data – CO₂ and Greenhouse Gas Emissions dataset**

Variables used for modeling:

- GDP
- Population
- Primary energy consumption
- Energy per capita
- CO₂ emissions (target variable)

CO₂ emissions are measured in **million tonnes per year**.

---
## Live Demo

Interactive Streamlit app:  
https://co2-emissions-ml-ajtcsjrfa3sc2ga6nang9p.streamlit.app/
---

# Project Workflow

1. Data loading and cleaning  
2. Exploratory Data Analysis (EDA)  
3. Visualization of global CO₂ trends  
4. Machine learning model training  
5. Model evaluation  
6. Feature importance analysis  
7. Interactive prediction dashboard using Streamlit  

---

# Visualizations

The project generates several visual insights:

- Global CO₂ emissions trend
- Top 10 emitting countries
- CO₂ vs GDP relationship
- CO₂ vs energy consumption
- Correlation heatmap
- Model predictions vs actual values
- Feature importance

All figures are stored in the **visuals/** folder.

---
## Key Visuals

### Global CO₂ Emissions Trend
![Global CO2 Trend](visuals/global_co2_trend.png)

### Correlation Heatmap
![Correlation Heatmap](visuals/correlation_heatmap.png)

### Feature Importance
![Feature Importance](visuals/feature_importance.png)
---

# Machine Learning Model

Model used: **Random Forest Regressor**

Performance:

- **R² Score:** ≈ 0.995  
- **Mean Absolute Error:** ≈ 11.22  

The trained model is saved as:
co2_model.pkl


---

# Streamlit App

An interactive dashboard allows users to predict CO₂ emissions by adjusting economic and energy indicators.

Input features:

- GDP (USD)
- Population
- Primary energy consumption (TWh)
- Energy per capita (kWh per person)

The app loads the trained model and returns predicted emissions in **Gigatonnes (Gt)**.

---

# Model Limitations

The model predicts CO₂ emissions primarily using **energy consumption and economic indicators**.  

However, real-world emissions are also strongly influenced by the **energy mix**, meaning the share of energy coming from:

- Coal
- Oil
- Natural gas
- Renewable energy

For example, two countries with similar energy consumption can produce very different CO₂ emissions depending on whether their energy system relies heavily on **coal** or on **renewable energy sources**.

Because the current model does not explicitly include **energy mix variables** (such as renewable share or fossil fuel composition), predictions may **overestimate emissions for countries with cleaner energy systems**.

Future improvements could include adding variables such as:

- renewable energy share
- coal / oil / gas consumption
- carbon intensity of energy production

to improve prediction accuracy.

---

# Run the Project

Install dependencies:
pip install -r requirements.txt


Run analysis:
python src/analysis.py

Run the Streamlit app:
streamlit run app.py


---

# Project Structure
co2-emissions-ml
│
├── app.py
├── predict.py
├── co2_model.pkl
├── requirements.txt
│
├── data
│ └── owid_co2_data.csv
│
├── src
│ └── analysis.py
│
└── visuals


---

# Technologies Used

- Python
- Pandas
- Scikit-learn
- Seaborn
- Matplotlib
- Streamlit

A manual validation test using Egypt’s 2022 energy consumption showed that correct unit conversion is critical. After converting 4.006 quadrillion BTU to approximately 1174 TWh, the model predicted around 0.28 Gt CO₂, close to Egypt’s real annual emissions.
=======

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

Dataset source: Our World in Data. Please refer to their data license and citation requirements when reusing the dataset.
