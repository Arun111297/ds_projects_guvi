# 🤖 ChatGPT Review Sentiment Analyzer

A machine learning-powered web application that analyzes sentiment of product reviews using Natural Language Processing (NLP) techniques.

## 📋 Features

- **Sentiment Analysis**: Predicts positive, negative, or neutral sentiment from review text
- **Multi-platform Support**: Works with Amazon and Flipkart reviews
- **Multi-language Support**: Supports 10+ languages (English, Arabic, Spanish, etc.)
- **Interactive Web Interface**: User-friendly Streamlit web application
- **Real-time Predictions**: Instant sentiment analysis results

## 🛠️ Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd Nlp
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Ensure model file exists**
Make sure `NLP_model.pkl` is in the project directory.

## 🚀 Usage

1. **Run the Streamlit app**
```bash
streamlit run streamlit_app.py
```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Fill in the form** with review details:
   - Review Title
   - Rating (1-5 stars)
   - Username
   - Platform (Amazon/Flipkart)
   - Language
   - Location
   - Version
   - Verified Purchase status
   - Review Text

4. **Click "Predict Sentiment"** to get results

## 🧪 Testing

### Test Case 1: Positive Review
```
Title: Great product
Rating: 5
Username: testuser
Platform: Amazon
Language: en
Location: USA
Version: 5.0.0
Verified Purchase: Yes
Review Text: This product is amazing! I love it so much. Highly recommended.
Expected: 😊 Positive Sentiment
```

### Test Case 2: Negative Review
```
Title: Terrible experience
Rating: 1
Username: unhappyuser
Platform: Flipkart
Language: en
Location: India
Version: 4.0.1
Verified Purchase: Yes
Review Text: Worst product ever. Complete waste of money. Do not buy this.
Expected: 😞 Negative Sentiment
```

### Test Case 3: Neutral Review
```
Title: Average product
Rating: 3
Username: normaluser
Platform: Amazon
Language: en
Location: UK
Version: 6.0.0
Verified Purchase: No
Review Text: The product is okay. Nothing special but does the job.
Expected: 😐 Neutral Sentiment
```

## 📁 Project Structure

```
Nlp/
├── streamlit_app.py          # Main Streamlit application
├── chatgpt.ipynb            # Jupyter notebook for model training
├── NLP_model.pkl            # Trained machine learning model
├── requirements.txt         # Python dependencies
├── README.md               # Project documentation
└── chatgpt_style_reviews_datasets.xlsx  # Training dataset
```

## 🔧 Technical Details

- **Framework**: Streamlit
- **ML Library**: Scikit-learn
- **Data Processing**: Pandas, NumPy
- **NLP**: NLTK
- **Model**: Random Forest Classifier (or similar)
- **Features**: Title, Rating, Platform, Language, Location, Version, Verified Purchase, Review Text

## 📊 Model Performance

The model was trained on 250 ChatGPT-style reviews with various features and achieves reliable sentiment classification across different platforms and languages.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License.