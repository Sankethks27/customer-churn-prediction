"""
Customer Churn Prediction Dashboard.

Interactive Streamlit application for:

- Single customer churn prediction
- Batch customer churn prediction
- Risk segmentation
- Customer retention recommendations
- Independent model performance analysis
"""

import pandas as pd
import streamlit as st

from app.prediction import (
    load_model,
    predict_single,
    predict_batch
)

from app.utilities import (
    MODELS_DIR,
    IMAGES_DIR,
    load_metadata,
    load_input_schema,
    get_risk_color
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="Customer Churn Prediction",

    page_icon="📊",

    layout="wide",

    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD APPLICATION RESOURCES
# ==========================================

@st.cache_resource
def get_model():
    """Load model once and reuse it."""

    return load_model()


try:

    model = get_model()

    metadata = load_metadata()

    schema = load_input_schema()

except Exception as error:

    st.error(
        "Application initialization failed."
    )

    st.error(str(error))

    st.stop()


MODEL_NAME = metadata["model_name"]

THRESHOLD = float(
    metadata["classification_threshold"]
)

EXPECTED_FEATURES = metadata["feature_names"]

TEST_METRICS = metadata["test_metrics"]


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 Churn Analytics")

st.sidebar.caption(
    "Machine Learning Portfolio Project"
)

page = st.sidebar.radio(

    "Navigation",

    [

        "🏠 Home",

        "👤 Single Prediction",

        "📁 Batch Prediction",

        "📈 Model Performance",

        "ℹ️ About Project"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write(
    f"**Model:** {MODEL_NAME}"
)

st.sidebar.write(
    f"**Threshold:** {THRESHOLD:.3f}"
)

st.sidebar.write(
    f"**Features:** {len(EXPECTED_FEATURES)}"
)

st.sidebar.success("Model loaded successfully")

st.sidebar.caption(
    "Educational portfolio demonstration"
)


# ==========================================
# DISPLAY LABELS
# ==========================================

FEATURE_LABELS = {

    "gender": "Gender",

    "SeniorCitizen": "Senior Citizen",

    "Partner": "Has Partner",

    "Dependents": "Has Dependents",

    "tenure": "Tenure (Months)",

    "PhoneService": "Phone Service",

    "MultipleLines": "Multiple Lines",

    "InternetService": "Internet Service",

    "OnlineSecurity": "Online Security",

    "OnlineBackup": "Online Backup",

    "DeviceProtection": "Device Protection",

    "TechSupport": "Technical Support",

    "StreamingTV": "Streaming TV",

    "StreamingMovies": "Streaming Movies",

    "Contract": "Contract Type",

    "PaperlessBilling": "Paperless Billing",

    "PaymentMethod": "Payment Method",

    "MonthlyCharges": "Monthly Charges ($)",

    "TotalCharges": "Total Charges ($)"
}


# ==========================================
# CUSTOMER INPUT WIDGET
# ==========================================

def customer_widget(feature):
    """Create an input widget from training schema."""

    feature_schema = schema[feature]

    label = FEATURE_LABELS.get(
        feature,
        feature
    )

    if feature == "SeniorCitizen":

        return st.selectbox(

            label,

            options=[0, 1],

            format_func=lambda value: (

                "Yes" if value == 1 else "No"
            ),

            key=feature
        )

    if feature_schema["type"] == "categorical":

        options = feature_schema["options"]

        default = feature_schema["default"]

        return st.selectbox(

            label,

            options=options,

            index=options.index(default),

            key=feature
        )

    if feature_schema["integer"]:

        return st.number_input(

            label,

            min_value=0,

            value=max(

                0,

                int(round(feature_schema["default"]))
            ),

            step=1,

            key=feature
        )

    return st.number_input(

        label,

        min_value=0.0,

        value=max(

            0.0,

            float(feature_schema["default"])
        ),

        step=1.0,

        format="%.2f",

        key=feature
    )


# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.title("Customer Churn Prediction")

    st.subheader(
        "Machine Learning for Customer Retention"
    )

    st.write(
        """
        This application identifies customers
        who may be at risk of leaving a
        telecommunications service provider.

        It uses a trained machine learning
        pipeline to generate churn probabilities,
        risk categories and retention suggestions.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Test ROC-AUC",

        f"{TEST_METRICS['ROC_AUC']:.3f}"
    )

    col2.metric(

        "Test Recall",

        f"{TEST_METRICS['Recall']:.1%}"
    )

    col3.metric(

        "Test F1 Score",

        f"{TEST_METRICS['F1_Score']:.3f}"
    )

    col4.metric(

        "Testing Customers",

        metadata["testing_customers"]
    )

    st.divider()

    st.subheader("Application Capabilities")

    st.markdown(
        """
        - Individual customer churn prediction
        - Batch CSV prediction
        - Probability-based risk segmentation
        - Retention recommendations
        - Independent model performance analysis
        - Downloadable prediction results
        """
    )

    st.info(
        "Select Single Prediction or Batch Prediction "
        "from the sidebar to get started."
    )


# ==========================================
# SINGLE PREDICTION PAGE
# ==========================================

elif page == "👤 Single Prediction":

    st.title("Individual Customer Prediction")

    st.write(
        "Enter customer information to estimate "
        "the likelihood of churn."
    )

    customer_data = {}

    groups = {

        "Customer Information": [

            "gender",

            "SeniorCitizen",

            "Partner",

            "Dependents",

            "tenure"
        ],

        "Services and Subscriptions": [

            "PhoneService",

            "MultipleLines",

            "InternetService",

            "OnlineSecurity",

            "OnlineBackup",

            "DeviceProtection",

            "TechSupport",

            "StreamingTV",

            "StreamingMovies"
        ],

        "Contract and Billing": [

            "Contract",

            "PaperlessBilling",

            "PaymentMethod",

            "MonthlyCharges",

            "TotalCharges"
        ]
    }

    with st.form("customer_prediction_form"):

        for group_name, features in groups.items():

            st.subheader(group_name)

            columns = st.columns(3)

            for index, feature in enumerate(features):

                if feature in EXPECTED_FEATURES:

                    with columns[index % 3]:

                        customer_data[feature] = (

                            customer_widget(feature)
                        )

        # Include any remaining expected features
        remaining = [

            feature

            for feature in EXPECTED_FEATURES

            if feature not in customer_data
        ]

        if remaining:

            st.subheader("Additional Features")

            for feature in remaining:

                customer_data[feature] = (

                    customer_widget(feature)
                )

        submitted = st.form_submit_button(

            "Predict Customer Churn",

            type="primary",

            use_container_width=True
        )

    if submitted:

        try:

            result = predict_single(

                model,

                customer_data
            )

            probability = float(

                result["Churn_Probability"]
            )

            risk = result["Risk_Segment"]

            st.divider()

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "Churn Probability",

                f"{probability:.2%}"
            )

            col2.metric(

                "Retention Probability",

                f"{1 - probability:.2%}"
            )

            col3.metric(

                "Classification Threshold",

                f"{THRESHOLD:.2%}"
            )

            st.progress(probability)

            if result["Churn_Prediction"] == 1:

                st.warning(
                    "Prediction: Likely to Churn"
                )

            else:

                st.success(
                    "Prediction: Likely to Stay"
                )

            risk_color = get_risk_color(risk)

            st.markdown(

                f"""
                <div style="
                    background-color:{risk_color};
                    padding:16px;
                    border-radius:10px;
                    color:white;
                    font-size:22px;
                    font-weight:bold;
                ">
                    Risk Category: {risk}
                </div>
                """,

                unsafe_allow_html=True
            )

            st.subheader("Retention Recommendation")

            st.info(result["Recommendation"])

            st.caption(
                "Risk categories and the classification "
                "threshold are separate decision rules. "
                "Probability estimates may not be perfectly "
                "calibrated."
            )

            result_df = pd.DataFrame([result])

            st.download_button(

                label="Download Prediction Result",

                data=result_df.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="customer_churn_prediction.csv",

                mime="text/csv"
            )

        except (ValueError, TypeError) as error:

            st.error(str(error))


# ==========================================
# BATCH PREDICTION PAGE
# ==========================================

elif page == "📁 Batch Prediction":

    st.title("Batch Customer Churn Prediction")

    st.write(
        "Upload a CSV file containing customer "
        "features to generate multiple predictions."
    )

    st.warning(
        "Use synthetic or anonymized data only "
        "in this public portfolio demonstration."
    )

    template_path = (

        MODELS_DIR / "batch_prediction_template.csv"
    )

    if template_path.exists():

        st.download_button(

            label="Download CSV Input Template",

            data=template_path.read_bytes(),

            file_name="batch_prediction_template.csv",

            mime="text/csv"
        )

    with st.expander("Required CSV Columns"):

        st.write(EXPECTED_FEATURES)

    uploaded_file = st.file_uploader(

        "Upload Customer CSV",

        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(
                uploaded_file
            )

            if len(uploaded_data) > 10000:

                st.error(
                    "Maximum supported batch size "
                    "is 10,000 customers."
                )

                st.stop()

            st.subheader("Uploaded Data Preview")

            st.dataframe(

                uploaded_data.head(10),

                use_container_width=True
            )

            st.write(
                f"Customers uploaded: {len(uploaded_data)}"
            )

            if st.button(

                "Generate Batch Predictions",

                type="primary"
            ):

                # Preserve optional customer identifiers
                prediction_input = uploaded_data.copy()

                customer_ids = None

                if "customerID" in prediction_input.columns:

                    customer_ids = (

                        prediction_input.pop("customerID")
                    )

                with st.spinner("Generating predictions..."):

                    results = predict_batch(

                        model,

                        prediction_input
                    )

                if customer_ids is not None:

                    results.insert(

                        0,

                        "customerID",

                        customer_ids.to_numpy()
                    )

                flagged_customers = int(

                    results["Churn_Prediction"].sum()
                )

                total_customers = len(results)

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(

                    "Total Customers",

                    total_customers
                )

                col2.metric(

                    "Likely to Churn",

                    flagged_customers
                )

                col3.metric(

                    "Likely to Stay",

                    total_customers - flagged_customers
                )

                col4.metric(

                    "Average Churn Probability",

                    f"{results['Churn_Probability'].mean():.1%}"
                )

                st.subheader("Customer Risk Distribution")

                risk_counts = (

                    results["Risk_Segment"]

                    .value_counts()

                    .reindex(

                        [

                            "Low Risk",

                            "Medium Risk",

                            "High Risk",

                            "Very High Risk"
                        ],

                        fill_value=0
                    )
                )

                st.bar_chart(risk_counts)

                st.subheader("Prediction Results")

                results = results.sort_values(

                    "Churn_Probability",

                    ascending=False
                )

                st.dataframe(

                    results,

                    use_container_width=True
                )

                st.download_button(

                    label="Download Batch Predictions",

                    data=results.to_csv(

                        index=False

                    ).encode("utf-8"),

                    file_name="batch_churn_predictions.csv",

                    mime="text/csv"
                )

                st.success(
                    "Batch predictions completed successfully."
                )

        except (ValueError, TypeError) as error:

            st.error(str(error))


# ==========================================
# MODEL PERFORMANCE PAGE
# ==========================================

elif page == "📈 Model Performance":

    st.title("Final Model Performance")

    st.write(
        "Results obtained from the independent "
        "held-out testing dataset during Day 8."
    )

    st.subheader(MODEL_NAME)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Accuracy",

        f"{TEST_METRICS['Accuracy']:.2%}"
    )

    col2.metric(

        "Precision",

        f"{TEST_METRICS['Precision']:.2%}"
    )

    col3.metric(

        "Recall",

        f"{TEST_METRICS['Recall']:.2%}"
    )

    col4.metric(

        "F1 Score",

        f"{TEST_METRICS['F1_Score']:.3f}"
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(

        "ROC-AUC",

        f"{TEST_METRICS['ROC_AUC']:.3f}"
    )

    col6.metric(

        "Average Precision",

        f"{TEST_METRICS['Average_Precision']:.3f}"
    )

    col7.metric(

        "Specificity",

        f"{TEST_METRICS['Specificity']:.2%}"
    )

    col8.metric(

        "Brier Score",

        f"{TEST_METRICS['Brier_Score']:.3f}"
    )

    st.divider()

    chart_files = {

        "Confusion Matrix":
            "68_final_test_confusion_matrix.png",

        "ROC Curve":
            "70_final_test_roc_curve.png",

        "Precision-Recall Curve":
            "71_final_test_precision_recall_curve.png",

        "Probability Calibration":
            "74_final_model_calibration_curve.png",

        "Feature Importance":
            "75_final_model_feature_importance.png",

        "Customer Risk Segmentation":
            "76_customer_risk_segment_distribution.png",

        "Lift Analysis":
            "78_customer_churn_decile_lift.png",

        "Cumulative Gains":
            "79_customer_churn_cumulative_gains.png"
    }

    chart_choice = st.selectbox(

        "Select Model Visualization",

        list(chart_files.keys())
    )

    chart_path = (

        IMAGES_DIR / chart_files[chart_choice]
    )

    if chart_path.exists():

        st.image(

            str(chart_path),

            caption=chart_choice,

            use_container_width=True
        )

    else:

        st.warning(
            "Visualization file is unavailable."
        )

    with st.expander("Detailed Model Metrics"):

        metrics_df = pd.DataFrame(

            TEST_METRICS.items(),

            columns=["Metric", "Value"]
        )

        st.dataframe(

            metrics_df,

            use_container_width=True
        )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.title("About the Project")

    st.subheader("Business Problem")

    st.write(
        """
        Customer churn occurs when customers
        discontinue a company's services.

        Identifying potentially high-risk customers
        can help businesses prioritize customer
        engagement and retention reviews.
        """
    )

    st.subheader("Project Methodology")

    st.markdown(
        """
        1. Data Understanding
        2. Data Cleaning
        3. Exploratory Data Analysis
        4. Feature Engineering
        5. Logistic Regression
        6. Advanced Classification
        7. Hyperparameter Tuning
        8. Independent Model Evaluation
        9. Application Development and Deployment
        10. Portfolio Preparation
        """
    )

    st.subheader("Technology Stack")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "Matplotlib | Seaborn | Joblib | Streamlit | Git"
    )

    st.subheader("Risk Segmentation")

    risk_table = pd.DataFrame({

        "Risk Category": [

            "Low Risk",

            "Medium Risk",

            "High Risk",

            "Very High Risk"
        ],

        "Probability Range": [

            "Below 25%",

            "25% to below 50%",

            "50% to below 75%",

            "75% and above"
        ]
    })

    st.dataframe(

        risk_table,

        hide_index=True,

        use_container_width=True
    )

    st.subheader("Project Limitations")

    st.markdown(
        """
        - Model performance may change over time.
        - Predictions are not guaranteed outcomes.
        - Feature importance does not establish causation.
        - Risk categories are illustrative business rules.
        - Retention recommendations require controlled testing.
        - Production use requires security, privacy,
          fairness and operational validation.
        """
    )

    st.info(
        "This application is intended for educational "
        "and portfolio demonstration purposes."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(

    "Customer Churn Prediction | "

    "End-to-End Data Science Project | "

    "Built with Python and Streamlit"
)