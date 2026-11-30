import streamlit as st
import requests


# ==========================================
# 1. CONFIGURATION
# ==========================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="centered",
)


# ==========================================
# 2. API STATUS - SIDEBAR
# ==========================================

st.sidebar.title("API Status")

try:
    response = requests.get(
        f"{API_URL}/docs",
        timeout=3,
    )

    if response.status_code == 200:
        st.sidebar.success("🟢 API Connected")
    else:
        st.sidebar.error("🔴 API Unavailable")

except requests.exceptions.RequestException:
    st.sidebar.error("🔴 API Disconnected")


# ==========================================
# 3. PAGE TITLE
# ==========================================

st.title("🏦 Customer Churn Prediction")

st.write(
    "This application predicts whether a bank customer "
    "is likely to leave the bank."
)

st.write("Enter the customer's information below.")


# ==========================================
# 4. CUSTOMER FORM
# ==========================================

with st.form("prediction_form"):

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=650,
    )

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"],
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35,
    )

    tenure = st.number_input(
        "Tenure (Years)",
        min_value=0,
        max_value=10,
        value=5,
    )

    balance = st.number_input(
        "Account Balance",
        min_value=0.0,
        value=75000.0,
    )

    num_of_products = st.number_input(
        "Number of Products",
        min_value=1,
        max_value=4,
        value=2,
    )

    has_credit_card = st.selectbox(
        "Has Credit Card?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    is_active_member = st.selectbox(
        "Is Active Member?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=60000.0,
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
    )


# ==========================================
# 5. SEND DATA TO FASTAPI
# ==========================================

if submitted:

    customer_data = {
        "CreditScore": credit_score,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": has_credit_card,
        "IsActiveMember": is_active_member,
        "EstimatedSalary": estimated_salary,
    }

    try:
        with st.spinner("Predicting customer churn..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=10,
            )

        if response.status_code == 200:

            result = response.json()

            prediction = result["prediction"]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "⚠️ The customer is likely to leave the bank."
                )
                st.metric(
                    "Churn Prediction",
                    "Yes",
                )

            else:
                st.success(
                    "✅ The customer is likely to stay with the bank."
                )
                st.metric(
                    "Churn Prediction",
                    "No",
                )

        elif response.status_code == 422:
            st.error(
                "Invalid customer data. Please check your inputs."
            )

        elif response.status_code == 500:
            st.error(
                "Internal API error. Please try again."
            )

        else:
            st.error(
                f"API Error: HTTP {response.status_code}"
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Please make sure the API is running on port 8000."
        )

    except requests.exceptions.Timeout:
        st.error(
            "The API took too long to respond."
        )

    except (ValueError, KeyError, TypeError):
        st.error(
            "Invalid response received from the API."
        )

    except requests.exceptions.RequestException:
        st.error(
            "An error occurred while communicating with the API."
        )
