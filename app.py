import streamlit as st
import pandas as pd
import joblib
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
h1 {
    color: #17365D;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
    height: 45px;
    width: 100%;
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# LOAD TRAINED MODEL
MODEL_PATH = "model/churn_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
feature_columns = bundle["feature_columns"]


# SIDEBAR
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Customer Prediction",
        "Model Information",
        "Dataset Analytics"
    ]
)


# HOME PAGE
if page == "Home":

    st.title("📊 Customer Churn Prediction System")

    st.write("""
    Welcome to our Machine Learning application.

    This system predicts whether a customer is likely
    to leave a company's services using historical data.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", bundle["model_name"])

    col2.metric(
        "Model F1 Score",
        f"{bundle['f1_score']:.2%}"
    )

    col3.metric(
        "Total Features",
        len(feature_columns)
    )

    st.success("Machine Learning model loaded successfully!")

    st.info("Select Customer Prediction from the sidebar.")


# CUSTOMER PREDICTION PAGE
elif page == "Customer Prediction":

    st.title("👤 Customer Churn Prediction")

    st.write("Enter the customer information below.")

    with st.form("customer_form"):

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submit = st.form_submit_button(
            "Predict Customer Churn"
        )

    if submit:

        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }

        input_df = pd.DataFrame([customer])

        # Match training columns and their order
        input_df = input_df[feature_columns]

        # Generate prediction
        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        classes = list(model.classes_)

        churn_index = classes.index("Yes")

        churn_probability = probabilities[churn_index]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == "Yes":
                st.error("⚠️ Customer is likely to churn")
            else:
                st.success("✅ Customer is likely to stay")

        with col2:

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2%}"
            )

        st.progress(float(churn_probability))

        if prediction == "Yes":

            st.warning(
                "The model predicts this customer may leave. "
                "Consider reviewing their service experience."
            )

        else:

            st.info(
                "The model predicts this customer is likely to stay."
            )


# MODEL INFORMATION PAGE
elif page == "Model Information":

    st.title("🤖 Machine Learning Model Information")

    st.write("Selected Algorithm:")

    st.success(bundle["model_name"])

    st.metric(
        "Test F1 Score",
        f"{bundle['f1_score']:.2%}"
    )

    st.write("Features used by the model:")

    st.write(feature_columns)


# DATASET ANALYTICS PAGE
elif page == "Dataset Analytics":

    st.title("📈 Customer Dataset Analytics")

    DATA_PATH = "dataset/cleaned_customer_churn.csv"

    if os.path.exists(DATA_PATH):

        df = pd.read_csv(DATA_PATH)

        churn_count = (
            df["Churn"].astype(str).str.strip() == "Yes"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Customers", len(df))

        col2.metric("Customers Left", int(churn_count))

        col3.metric(
            "Churn Rate",
            f"{churn_count / len(df) * 100:.2f}%"
        )

        st.subheader("Customer Churn Distribution")

        st.bar_chart(df["Churn"].value_counts())

        st.subheader("Contract Distribution")

        st.bar_chart(df["Contract"].value_counts())

        st.subheader("Customer Data Preview")

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

    else:

        st.error("Cleaned dataset not found. Please check the dataset folder.")