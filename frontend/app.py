
import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Defaults (must match the defaults in main.py)
DEFAULT_CONTRACT = "Month-to-month"
DEFAULT_INTERNET = "Fiber optic"
DEFAULT_PAYMENT = "Electronic check"
CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["DSL", "Fiber optic", "No"]
PAYMENTS = ["Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"]

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")
st.title("📉 Customer Churn Predictor")
st.caption("Fill in the two required fields (*). The optional details already have default values.")

with st.form("churn_form"):
    st.subheader("Required")
    c1, c2 = st.columns(2)
    tenure = c1.number_input("Tenure (months) *", min_value=0, max_value=120, value=12, step=1)
    monthly = c2.number_input("Monthly Charges ($) *", min_value=0.0, value=70.0, step=1.0)

    with st.container():
        o1, o2 = st.columns(2)
        contract = o1.selectbox("Contract", CONTRACTS, index=CONTRACTS.index(DEFAULT_CONTRACT))
        internet = o1.selectbox("Internet Service", INTERNET, index=INTERNET.index(DEFAULT_INTERNET))
        payment = o2.selectbox("Payment Method", PAYMENTS, index=PAYMENTS.index(DEFAULT_PAYMENT))
        total = o2.number_input(
            "Total Charges ($)", min_value=0.0, value=None, step=10.0,
            placeholder="Auto: Tenure × Monthly Charges",
            help="Leave empty to calculate it automatically as Tenure × Monthly Charges.",
        )

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    payload = {
        "tenure": int(tenure),
        "MonthlyCharges": float(monthly),
        "Contract": contract,
        "InternetService": internet,
        "PaymentMethod": payment,
    }
    if total is not None:  # left empty -> the API calculates it
        payload["TotalCharges"] = float(total)

    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Start it with: uvicorn main:app --reload")
    except requests.exceptions.HTTPError:
        st.error(f"The API rejected the request: {resp.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {e}")
    else:
        prob = result["churn_probability"]
        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Churn Probability", f"{prob:.1%}")
        m2.metric("Risk Level", result["risk_level"])
        st.progress(min(max(prob, 0.0), 1.0))

        if result["prediction"] == "Churn":
            st.error("⚠️ This customer is likely to churn. Consider a retention offer, "
                     "e.g. a longer-term contract or an automatic payment plan.")
        else:
            st.success("✅ This customer is likely to stay.")

        with st.expander("Values used for this prediction"):
            st.json(result["inputs_used"])