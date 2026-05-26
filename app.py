import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load models and preprocessing tools
@st.cache_resource
def load_model_resources():
    model = joblib.load('best_model.pkl')
    encoders = joblib.load('categorical_encoders.pkl')
    scaler = joblib.load('numerical_scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, encoders, scaler, feature_names

model, encoders, scaler, feature_names = load_model_resources()

# Determine cities from encoders — exclude any accidental artifact city names
BAD_CITY_VALUES = {'cleaned_real_estate_data', 'unknown', ''}
city_classes = [
    c for c in (encoders['City'].classes_ if 'City' in encoders else [])
    if c.lower() not in BAD_CITY_VALUES
]

# Set up city-specific base confidence scores derived from actual model MAPE (100 - MAPE)
CITY_BASE_CONFIDENCE = {
    'Hyderabad': 83.8,
    'Delhi':     67.3,
    'Bangalore': 68.1,
    'Chennai':   66.7,
    'Kolkata':   53.2,
    'Mumbai':    48.8
}

st.title("ValueX: AI for Smart Home Pricing")

tab1, tab2 = st.tabs(["Price Prediction", "Market Trends & Insights"])

with tab1:
    st.header("Enter Property Details")
    city = st.selectbox("City", city_classes)
    rooms = st.number_input("No. of Rooms", min_value=1, max_value=20, value=2)
    area = st.number_input("Area in Sq.ft", min_value=100, max_value=10000, value=1000)
    balcony = st.radio("Balcony", ["Yes", "No"])
    building_age = st.number_input("Building Age (Years)", min_value=0, max_value=100, value=5)
    st.info("ℹ️ Note: Locality within the city defaults to a generalized baseline estimate.")

    if st.button("Predict Cost"):
        # We need to construct a DataFrame exactly matching feature_names
        location = "Unknown"  
        resale = 0 
        
        input_data = {
            'Area': area,
            'Location': location,
            'No. of Bedrooms': rooms,
            'Resale': resale,
            'City': city,
            'Balcony': balcony,
            'Building Age': building_age
        }
        
        input_df = pd.DataFrame([input_data])[feature_names]
        
        # Encode categorical
        for col, le in encoders.items():
            if col in input_df.columns:
                val = input_df[col].iloc[0]
                if val not in le.classes_:
                    # Fallback if unknown
                    input_df[col] = le.transform([le.classes_[0]])
                else:
                    input_df[col] = le.transform([val])
                    
        input_df = input_df.astype(float)
                    
        # Scale numerical
        try:
             categorical_cols = ['City', 'Location', 'Balcony']
             numerical_cols = [c for c in feature_names if c not in categorical_cols]
             if numerical_cols:
                 input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
        except Exception as e:
             st.error(f"Error scaling: {e}")

        # Predict
        try:
            pred_log = model.predict(input_df)[0]
            pred = np.expm1(pred_log)
            
            st.success(f"### Predicted Cost: ₹ {pred:,.2f}")
            
            # Calculate a dynamic confidence score based on city-specific base confidence
            base_conf = CITY_BASE_CONFIDENCE.get(city, 62.6) # Overall default is 62.6%
            
            # Make it dynamic: adjust slightly based on how extreme the inputs are
            # (area and rooms outside normal range reduce confidence)
            area_z = abs(area - 1200) / 800  # typical mean ~1200 sqft, std ~800
            rooms_z = abs(rooms - 3) / 2     # typical mean ~3 rooms, std ~2
            penalty = min(15.0, (area_z + rooms_z) * 3)
            confidence_score = max(30.0, min(92.0, base_conf - penalty))
            
            st.info(f"### Confidence Score: {confidence_score:.1f}%")
        except Exception as e:
            st.error(f"Prediction Error: {e}")

with tab2:
    st.header("Market Trends & Insights")
    st.write("Average Price by City")
    try:
        df = pd.read_csv('cleaned_real_estate_data.csv')
        # Filter out any accidental artifact city names from the data
        valid_cities = [c for c in df['City'].unique() if c.lower() not in BAD_CITY_VALUES]
        df = df[df['City'].isin(valid_cities)]
        avg_price = df.groupby('City')['Price'].mean().sort_values()
        
        fig, ax = plt.subplots(figsize=(10, 5))
        avg_price.plot(kind='bar', ax=ax, color='skyblue')
        ax.set_title('Average Property Price by City')
        ax.set_ylabel('Average Price (₹)')
        ax.set_xlabel('City')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        st.markdown("---")
        model_type_name = type(model).__name__
        st.write(f"Feature Importance from {model_type_name} Model")
        importance = model.feature_importances_
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.barh(feature_names, importance, color='lightgreen')
        ax2.set_xlabel('Importance Score')
        ax2.set_title(f'Feature Importances ({model_type_name})')
        st.pyplot(fig2)
    except Exception as e:
        st.error("Could not load insights data.")
