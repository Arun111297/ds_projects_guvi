import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the trained model
@st.cache_resource
def load_model():
    return pickle.load(open(r"D:\Nlp\NLP_model.pkl", "rb"))

model = load_model()

st.title("🤖 ChatGPT Review Sentiment Analyzer")
st.markdown("### Predict sentiment of product reviews")

# Input form
with st.form("review_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        title = st.text_input("Review Title")
        rating = st.selectbox("Rating", [1, 2, 3, 4, 5])
        username = st.text_input("Username")
        platform = st.selectbox("Platform", ["Amazon", "Flipkart"])
        language = st.selectbox("Language", ["ar", "en", "es", "pt", "zh", "fr", "de", "hi", "ja", "ko"])
    
    with col2:
        location = st.selectbox("Location", ["Nepal", "Guinea", "Kuwait", "Uruguay", "Mayotte", "USA", "UK", "Canada", "Australia", "Germany", "India", "France", "Spain", "Italy", "Japan", "Brazil", "Mexico", "China", "Russia", "South Africa"])
        version = st.selectbox("Version", ["1.0.0", "1.2.1", "1.5.3", "2.0.0", "2.1.4", "2.3.7", "2.5.2", "3.0.0", "3.1.5", "3.2.8", "3.4.1", "3.6.5", "3.8.4", "4.0.1", "4.1.3", "4.2.3", "4.3.6", "4.5.2", "4.7.1", "5.0.0", "5.1.4", "5.2.6", "5.3.8", "5.5.1", "5.7.2", "5.8.6", "6.0.0", "6.1.2", "6.2.5", "6.4.1", "7.0.0", "7.1.3", "7.2.6", "8.0.0", "8.1.2", "9.0.0"])
        verified_purchase = st.selectbox("Verified Purchase", ["Yes", "No"])
        review = st.text_area("Review Text", height=100)
    
    submitted = st.form_submit_button("Predict Sentiment")

if submitted:
    # Prepare input data
    input_data = pd.DataFrame({
        'title': [title],
        'rating': [rating],
        'username': [username],
        'platform': [platform],
        'language': [language],
        'location': [location],
        'version': [version],
        'verified_purchase': [verified_purchase],
        'clean_review': [review]
    })
    
    # Encode categorical variables
    platform_map = {"Amazon": 0, "Flipkart": 1}
    language_map = {"ar": 0, "en": 1, "es": 2, "pt": 3, "zh": 4, "fr": 5, "de": 6, "hi": 7, "ja": 8, "ko": 9}
    location_map = {"Nepal": 0, "Guinea": 1, "Kuwait": 2, "Uruguay": 3, "Mayotte": 4, "USA": 5, "UK": 6, "Canada": 7, "Australia": 8, "Germany": 9, "India": 10, "France": 11, "Spain": 12, "Italy": 13, "Japan": 14, "Brazil": 15, "Mexico": 16, "China": 17, "Russia": 18, "South Africa": 19}
    verified_map = {"Yes": 1, "No": 0}
    
    input_data['platform'] = input_data['platform'].map(platform_map)
    input_data['language'] = input_data['language'].map(language_map)
    input_data['location'] = input_data['location'].map(location_map)
    input_data['verified_purchase'] = input_data['verified_purchase'].map(verified_map)
    
    # Encode text columns
    for col in ['title', 'username', 'clean_review']:
        input_data[col] = input_data[col].astype('category').cat.codes
    
    # Handle version separately
    input_data['version'] = input_data['version'].astype('category').cat.codes
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Display result
    st.markdown("---")
    if prediction[0] == 1:
        st.success("😊 Positive Sentiment")
    elif prediction[0] == 0:
        st.error("😞 Negative Sentiment")
    else:
        st.info("😐 Neutral Sentiment")