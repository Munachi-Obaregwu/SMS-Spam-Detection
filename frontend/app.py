import os
import requests
import streamlit as st

# PAGE CONFIGURATION
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="wide"
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

# CUSTOM STYLING
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        color: #888888;
        margin-top: 5px;
        margin-bottom: 25px;
    }

    .result-label {
        font-size: 1.1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# MODEL RESULT DISPLAY
def display_model_result(model_name, result):
    prediction = result["prediction"]

    with st.container(border=True):

        st.subheader(model_name)

        if prediction == "SPAM":
            st.error("🚨 SPAM")
        else:
            st.success("✅ HAM (Legitimate message)")

        if "probability" in result:
            ham_probability = result["probability"]["HAM"] * 100
            spam_probability = result["probability"]["SPAM"] * 100

            st.write("**Prediction probabilities**")

            st.write(f"HAM: {ham_probability:.2f}%")
            st.progress(ham_probability / 100)

            st.write(f"SPAM: {spam_probability:.2f}%")
            st.progress(spam_probability / 100)

        elif "decision_score" in result:
            st.write("**Decision score**")

            st.metric(
                label="SVM score",
                value=f"{result['decision_score']:.4f}"
            )


# HEADER
st.markdown(
    '<h1 class="main-title">📩 SMS Spam Detector</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Compare predictions from six machine learning models.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# MESSAGE INPUT
st.subheader("Analyse an SMS message")

with st.form("sms_form"):

    message = st.text_area(
        "Enter your message",
        placeholder="Paste or type your SMS message here...",
        height=150,
        max_chars=10000
    )

    submitted = st.form_submit_button(
        "🔍 Analyse Message",
        type="primary",
        use_container_width=True
    )


# ANALYSIS
if submitted:
    if not message.strip():
        st.warning("Please enter a message before analysing.")

    else:
        try:
            with st.spinner("Analysing your message..."):
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"message": message},
                    timeout=120
                )

                response.raise_for_status()

                data = response.json()

            st.session_state["analysis_results"] = data

        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the backend. "
                "Make sure your FastAPI server is running."
            )

        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. Please try again."
            )

        except requests.exceptions.HTTPError:
            st.error(
                f"Backend error: HTTP {response.status_code}"
            )

        except requests.exceptions.RequestException as e:
            st.error(f"Request error: {e}")

        except (KeyError, TypeError, ValueError):
            st.error(
                "The backend returned an unexpected response."
            )


# RESULTS DASHBOARD
if "analysis_results" in st.session_state:
    data = st.session_state["analysis_results"]
    results = data["results"]

    predictions = [
        result["prediction"]
        for result in results.values()
    ]

    spam_count = predictions.count("SPAM")
    ham_count = predictions.count("HAM")

    st.divider()

    st.header("Analysis Results")

    st.write("**Analysed message:**")
    st.info(data["message"])

    # Summary metrics
    st.subheader("Prediction Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total models",
        len(results)
    )

    col2.metric(
        "Predicted SPAM",
        spam_count
    )

    col3.metric(
        "Predicted HAM",
        ham_count
    )

    st.caption(
        "These figures show the individual model predictions, "
        "not a combined prediction."
    )

    st.divider()

    # Individual model results
    st.subheader("Individual Model Predictions")

    model_names = list(results.keys())

    for i in range(0, len(model_names), 2):
        col1, col2 = st.columns(2)

        with col1:
            model_name = model_names[i]

            display_model_result(
                model_name,
                results[model_name]
            )

        if i + 1 < len(model_names):
            with col2:
                model_name = model_names[i + 1]

                display_model_result(
                    model_name,
                    results[model_name]
                )

    st.divider()

    if st.button("🗑️ Clear Results"):
        del st.session_state["analysis_results"]
        st.rerun()


# FOOTER
st.divider()

st.caption(
    "SMS Spam Detector | Machine Learning Project"
)