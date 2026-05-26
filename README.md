# ValueX: AI-Powered Smart Home Pricing App

ValueX is an end-to-end Machine Learning web application designed to predict residential property prices in major Indian cities. By analyzing raw housing datasets from multiple urban hubs, ValueX performs comprehensive data cleaning, outlier treatment, feature engineering, and predictive modeling using state-of-the-art algorithms.

The project features a sleek, interactive **Streamlit dashboard** that provides two distinct zones:
1. **Price Prediction Portal:** Instantly predict property value with dynamic confidence scores.
2. **Market Trends & Insights:** Deep dive into city price averages and ML feature importances.

---

## 🌟 Key Features

- **End-to-End Pipeline:** Automated data merging, preprocessing, outlier filtering, model training, and web serving.
- **Robust Outlier Treatment:** Uses IQR thresholds customized for heavy-tailed real estate markets to keep predictions stable.
- **Dynamic Confidence Engine:** Generates city-specific baseline confidence scores derived from actual model errors (MAPE) with real-time adjustments based on extreme inputs.
- **Explainable AI:** Dynamic visualization of feature importances derived directly from the trained ensemble model.

---

## 🏗️ Project Architecture

```
├── Bangalore.csv, Chennai.csv...   # Raw real estate city data
├── cleaned_real_estate_data.csv    # Merged & cleaned master dataset
├── preprocess.py                  # Cleaning, feature engineering, imputation
├── model_training.py              # Model selection & log-space training
├── app.py                         # Interactive Streamlit dashboard
├── best_model.pkl                 # Best performing ML model artifact
├── categorical_encoders.pkl       # LabelEncoder mapping artifacts
├── numerical_scaler.pkl           # StandardScaler scaling artifact
├── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation
```

---

## 📊 Preprocessing & Feature Engineering

1. **Automatic Merger:** Combines location-wise city CSVs into a single dataframe while preserving regional identity.
2. **Imputation & Cleanup:** Filters out columns missing more than 50% of records. Replaces hidden sentinel missing values (e.g., encoded as `9` in amenities) with column medians or modes.
3. **Outlier Filtering:** Leverages log-transformed Price and Area metrics with a wide IQR (IQR × 2.0) multiplier to eliminate statistical anomalies without losing premium market representation.
4. **Engineered Features:** 
   - `Balcony`: Approximated binary indicator derived from bedroom distribution.
   - `Building Age`: Synthesized based on resale history and property condition.

---

## 📈 Model Performance & Comparison

To ensure high-precision pricing, multiple regression models were trained in log-space (`np.log1p`) to mitigate standard error growth across varying property scales.

### Model Evaluation Summary:
| Machine Learning Model | RMSE (₹) | MAE (₹) | R² Score |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | 10,821,377.38 | 5,456,760.58 | 0.0132 |
| **Decision Tree Regressor** | 10,460,871.03 | 4,892,401.63 | 0.0778 |
| **XGBoost Regressor** | 9,892,375.51 | 4,554,343.18 | 0.1753 |
| **Random Forest Regressor 🏆** | **9,798,171.15** | **4,545,421.90** | **0.1910** |

*Note: The **Random Forest Regressor** outperformed all other models and is packaged as the active prediction engine.*

### Per-City Real-World Accuracy (MAPE):
- **Hyderabad:** 16.2% error (**83.8% Ideal Confidence**) — Highly consistent.
- **Bangalore:** 31.9% error (**68.1% Ideal Confidence**) — Moderately consistent.
- **Delhi:** 32.7% error (**67.3% Ideal Confidence**) — Moderately consistent.
- **Chennai:** 33.3% error (**66.7% Ideal Confidence**) — Moderately consistent.
- **Kolkata:** 46.8% error (**53.2% Ideal Confidence**) — Wide price spread.
- **Mumbai:** 51.2% error (**48.8% Ideal Confidence**) — Heavy luxury/budget split.

---

## 🚀 Installation & Usage

### 1. Set Up Environment
Create a Python virtual environment and activate it:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
Install all required libraries listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Run Preprocessing & Training (Optional)
If you want to re-clean the dataset and retrain the models:
```bash
python preprocess.py
python model_training.py
```

### 4. Run the Streamlit Web Application
Launch the local web dashboard:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser to interact with the application!
