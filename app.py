import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# पेज सेटअप
st.set_page_config(page_title="Customer Churn AI Predictor", page_icon="📊", layout="centered")

st.title("📊 Customer Churn Prediction System")
st.markdown("कंपनीचे ग्राहक सेवा सोडून जाण्याची (Churn) शक्यता तपासणारे **Machine Learning** वेब-ॲप.")
st.markdown("---")

# १. मॉडेल ट्रेनिंग फंक्शन
@st.cache_resource
def train_churn_model():
    np.random.seed(42)
    n_samples = 1000
    
    # ग्राहकांचा ऐतिहासिक डेटा तयार करणे
    tenure = np.random.randint(1, 72, n_samples)
    monthly_charges = np.random.uniform(20.0, 120.0, n_samples)
    support_calls = np.random.randint(0, 10, n_samples)
    contract_type = np.random.choice([0, 1, 2], n_samples) # 0: Month-to-month, 1: One year, 2: Two year
    
    # लॉजिकल पॅटर्ननुसार Churn ठरवणे
    churn_prob = (
        (monthly_charges > 80).astype(int) * 0.3 +
        (support_calls > 4).astype(int) * 0.35 +
        (contract_type == 0).astype(int) * 0.25 +
        (tenure < 12).astype(int) * 0.2
    )
    churn = (churn_prob + np.random.normal(0, 0.15, n_samples) > 0.55).astype(int)
    
    df = pd.DataFrame({
        'Tenure_Months': tenure,
        'Monthly_Charges': monthly_charges,
        'Support_Calls': support_calls,
        'Contract_Type': contract_type,
        'Churn': churn
    })
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    
    return model, acc

model, model_accuracy = train_churn_model()

# साइडबारमध्ये मॉडेलची माहिती दाखवणे
st.sidebar.header("⚙️ Model Specifications")
st.sidebar.info(f"**Algorithm:** Random Forest Classifier\n\n**Model Accuracy:** {model_accuracy*100:.1f}%")
st.sidebar.markdown("Developed by **Somnath Gadekar**\n\n*(AI & ML Solutions)*")

# २. युजर इनपुट फॉर्म
st.subheader("👤 ग्राहकाची माहिती भरा (Enter Customer Details)")

col1, col2 = st.columns(2)

with col1:
    tenure_input = st.slider("कंपनीसोबतचा कालावधी (महिने)", min_value=1, max_value=72, value=12)
    monthly_input = st.number_input("मासिक बिल रक्कम ($ / ₹)", min_value=10.0, max_value=200.0, value=75.0, step=5.0)

with col2:
    calls_input = st.slider("कस्टमर केअरला केलेले तक्रार कॉल्स", min_value=0, max_value=10, value=2)
    contract_label = st.selectbox("करार प्रकार (Contract Type)", ["Month-to-Month (मासिक)", "One Year (१ वर्ष)", "Two Year (२ वर्षे)"])

contract_map = {"Month-to-Month (मासिक)": 0, "One Year (१ वर्ष)": 1, "Two Year (२ वर्षे)": 2}
contract_val = contract_map[contract_label]

# ३. प्रेडिक्शन बटण आणि निकाल
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🔍 ग्राहक राहणार की जाणार? (Predict Churn)", use_container_width=True):
    input_data = pd.DataFrame({
        'Tenure_Months': [tenure_input],
        'Monthly_Charges': [monthly_input],
        'Support_Calls': [calls_input],
        'Contract_Type': [contract_val]
    })
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100
    
    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ **उच्च धोका (High Churn Risk): {probability:.1f}% शक्यता**")
        st.write("हा ग्राहक कंपनीची सेवा सोडून जाण्याची दाट शक्यता आहे.")
        st.info("💡 **बिझनेस उपाय (Recommendation):** या ग्राहकाला तात्काळ १०-१५% सवलत (Discount) किंवा विशेष लॉयल्टी ऑफर द्या.")
    else:
        st.success(f"✅ **सुरक्षित ग्राहक (Low Churn Risk): {100 - probability:.1f}% विश्वासार्हता**")
        st.write("हा ग्राहक कंपनीच्या सेवेवर समाधानी असून तो सोडून जाण्याची शक्यता खूप कमी आहे.")
