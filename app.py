# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")
st.title("Loan Approval Predictor — Logistic Regression")
st.write("Manual input ya CSV upload se loan approval predict karein (Approve = 0, Reject = 1).")

# Load artifacts (model + scaler)
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_artifacts()

features = ['age', 'income', 'loan_amount', 'credit_score', 'employment_years', 'num_defaults']

option = st.sidebar.selectbox("Input method", ["Manual Input", "CSV Upload"])

if option == "Manual Input":
    st.subheader("Applicant Details")
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    income = st.number_input("Annual Income", min_value=1000, max_value=10_000_000, value=60000)
    loan_amount = st.number_input("Loan Amount", min_value=500, max_value=5_000_000, value=20000)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=680)
    employment_years = st.number_input("Employment Years", min_value=0, max_value=50, value=5)
    num_defaults = st.number_input("Number of Past Defaults", min_value=0, max_value=20, value=0)

    if st.button("Predict"):
        X = np.array([[age, income, loan_amount, credit_score, employment_years, num_defaults]])
        Xs = scaler.transform(X)
        prob = model.predict_proba(Xs)[0,1]
        pred = model.predict(Xs)[0]
        label = "Reject (High Risk)" if pred == 1 else "Approve (Low Risk)"
        st.success(f"Prediction: {label}")
        st.write(f"Probability of rejection/default: {prob:.2%}")

        # Show coefficients contribution (interpretable insight)
        coefs = model.coef_[0]
        contrib = (Xs[0] * coefs)
        contrib_df = pd.DataFrame({"feature": features, "contribution": contrib})
        st.write("Approx. feature contributions (scaled * coef):")
        st.table(contrib_df)

else:
    st.subheader("Upload CSV for batch predictions")
    st.write("CSV must contain columns: " + ", ".join(features) + " (optional: 'target')")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        missing = [f for f in features if f not in df.columns]
        if missing:
            st.error(f"CSV missing columns: {missing}")
        else:
            X = df[features]
            Xs = scaler.transform(X)
            preds = model.predict(Xs)
            probs = model.predict_proba(Xs)[:,1]
            df["predicted"] = preds
            df["prob_reject"] = probs
            st.write("Predictions (first 10 rows):")
            st.dataframe(df.head(10))

            if 'target' in df.columns:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                acc = accuracy_score(df['target'], preds)
                prec = precision_score(df['target'], preds, zero_division=0)
                rec = recall_score(df['target'], preds, zero_division=0)
                f1 = f1_score(df['target'], preds, zero_division=0)
                try:
                    auc = roc_auc_score(df['target'], probs)
                except:
                    auc = None
                st.write(f"Metrics on uploaded CSV — Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")
                if auc is not None:
                    st.write(f"AUC: {auc:.3f}")

            csv_out = df.to_csv(index=False).encode('utf-8')
            st.download_button("Download predictions CSV", data=csv_out, file_name="predictions.csv", mime="text/csv")