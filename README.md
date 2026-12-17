# SMS Spam Detection

A machine learning and deep learning application that classifies SMS messages as either **HAM** (legitimate) or **SPAM**.

The project compares six models through an interactive application, allowing users to examine their individual predictions.

## Overview

The project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository.

It explores traditional machine learning algorithms and a deep learning approach to text classification. The trained models are exposed through a FastAPI backend, while a Streamlit frontend provides the user interface.

## Models

The application compares six models:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Weighted Logistic Regression
4. Support Vector Machine (SVM)
5. Weighted Support Vector Machine
6. Weighted Bidirectional LSTM (Bi-LSTM)

The weighted models use class weighting to address the imbalance between HAM and SPAM messages.

The weighted Bi-LSTM contains approximately **2.21 million trainable parameters**.

## Dataset

The dataset is obtained from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

The messages are labelled as:
- `ham` — legitimate messages, encoded as `0`.
- `spam` — spam messages, encoded as `1`.

The data is divided into training, validation, and testing sets using stratified splitting.

| Split | Messages |
|---|---:|
| Training | 3,565 |
| Validation | 892 |
| Testing | 1,115 |
| **Total** | **5,572** |

## Test Performance

The best-performing model among the six application models was the **Weighted SVM**, achieving approximately **98.39% test accuracy**.

The Weighted Bi-LSTM achieved approximately **98.21% test accuracy**.

| Model | Test Accuracy |
|---|---:|
| Multinomial Naive Bayes | 95.43% |
| Logistic Regression | 96.95% |
| Weighted Logistic Regression | 97.85% |
| SVM | 98.30% |
| Weighted SVM | 98.39% |
| Weighted Bi-LSTM | 98.21% |

See the [Technical Documentation](docs/technical-documentation.md) for the full evaluation metrics and implementation details.

## Application Features

- Enter an SMS message for analysis.
- Compare predictions from six models.
- View HAM and SPAM probabilities where supported.
- View SVM decision scores separately.
- See a summary of how many models predicted HAM or SPAM.
- Clear previous analysis results.

The summary is a count of individual model predictions, not an ensemble prediction.

## Technologies Used

- Python
- Scikit-learn
- TensorFlow / Keras
- FastAPI
- Streamlit
- Pandas
- NumPy
- Joblib
- Requests

## Project Structure

The project uses separate components for model training, the API backend, and the user interface.

```text
sms_spam_detection/
├── backend/
│   ├── models/
│   │   ├── logistic_regression.pkl
│   │   |── multinomial_nb.pkl
|   |   |── svm_model.pkl
|   |   |── tfidf_vectorizer.pkl
|   |   |── weighted_logistic_regression.pkl
|   |   |── weighted_lstm.keras
|   |   └── weighted_svm_model.pkl
│   ├── main.py
│   └── requirements.txt
├── docs/
│   └── technical-documentation.md
├── frontend/
│   ├── app.py
│   └── requirements.txt
├── sms_spam_detection.ipynb
└── README.md
```

The Jupyter Notebook contains the model development, training, and evaluation workflow.

## Running the Application

Install the required dependencies in your Python environment, then start the backend:

```bash
uvicorn main:app --reload
```

In another terminal, start the Streamlit frontend:

```bash
streamlit run app.py
```

The frontend uses the `API_URL` environment variable to determine the backend address. If it is not set, it defaults to:

```text
http://127.0.0.1:8000
```

For deployment, configure `API_URL` to point to the deployed backend.

## Limitations

- Predictions depend on patterns learned from the training dataset.
- New or unusual spam messages may not be classified correctly.
- Model probabilities and SVM decision scores should not be interpreted as guaranteed certainty.
- The application displays individual model predictions rather than combining them into an ensemble decision.

## Author

**Obaregwu Munachi David**

Aspiring Computer Science student and AI/ML enthusiast with an interest in machine learning, deep learning, and software development.

These projects represent part of my ongoing journey in exploring artificial intelligence and building practical applications with Python.

**Areas of Interest:**
- Artificial Intelligence and Machine Learning
- Deep Learning and Neural Networks
- Software Development
- Data Science

**Email:** [My Email](mailto:mdobaregwu@gmail.com)
**LinkedIn:** [Munachi Obaregwu](https://linkedin.com/in/munachi-obaregwu)
**GitHub:** [Munachi-Obaregwu](https://github.com/Munachi-Obaregwu)