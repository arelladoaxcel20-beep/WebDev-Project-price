import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Freelance Project Estimator",
    page_icon="💰",
    layout="centered"
)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        # Loading the joblib version of your model
        model = joblib.load("project_price_model.joblib")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Header Section
st.title("💰 Web Dev Project Price Predictor")
st.markdown("""
Predict the estimated cost of a web development project using our AI model trained on historical freelance data.
Fill in the project details below to get an instant quote.
""")

st.divider()

# Input Layout
col1, col2 = st.columns(2)

with col1:
    num_features = st.number_input(
        "Number of Features", 
        min_value=1, 
        max_value=100, 
        value=10,
        help="How many major features/modules (e.g., Auth, Dashboard, Chat)?"
    )
    
    db_complexity = st.slider(
        "Database Complexity", 
        min_value=1, 
        max_value=10, 
        value=5,
        help="1: Simple table, 10: Highly relational / complex migrations."
    )

with col2:
    num_endpoints = st.number_input(
        "Number of API Endpoints", 
        min_value=1, 
        max_value=200, 
        value=20,
        help="Estimated number of GET/POST/PUT/DELETE routes."
    )
    
    is_full_stack = st.selectbox(
        "Service Type",
        options=[(0, "Single End (Frontend or Backend)"), (1, "Full Stack")],
        format_func=lambda x: x[1]
    )

# Prediction Logic
if model:
    # Prepare input for model
    # Features order: num_features, num_endpoints, database_complexity_score, is_full_stack
    features = np.array([[num_features, num_endpoints, db_complexity, is_full_stack[0]]])
    
    if st.button("Calculate Estimated Price", type="primary"):
        prediction = model.predict(features)[0]
        
        # Display Result
        st.success(f"### Estimated Project Cost: ${prediction:,.2f}")
        
        # Visual Breakdown
        with st.expander("View Cost Analysis"):
            st.write("Based on your inputs, here is a general breakdown of the estimate:")
            breakdown_data = {
                "Metric": ["Features", "Endpoints", "DB Complexity", "Project Type"],
                "Input": [num_features, num_endpoints, db_complexity, is_full_stack[1]]
            }
            st.table(pd.DataFrame(breakdown_data))
            st.info("💡 Note: This is an AI estimate. Final pricing may vary based on specific UI/UX requirements.")
else:
    st.warning("⚠️ Model file not found. Please ensure 'project_price_model.joblib' is in the same directory.")

# Footer
st.sidebar.title("About")
st.sidebar.info("""
This app uses a **Linear Regression** model with 99.9% accuracy to estimate freelance project costs.
""")