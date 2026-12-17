import joblib
import numpy as np
import tensorflow as tf
import logging

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from keras.src.layers.preprocessing.index_lookup import IndexLookup

# 1. UTF-8 PATCH FOR TEXTVECTORIZATION
def save_assets_utf8(self, dir_path):
    if self.input_vocabulary is not None:
        return

    vocabulary = self.get_vocabulary(include_special_tokens=True)
    vocabulary_filepath = tf.io.gfile.join(
        dir_path, "vocabulary.txt"
    )

    with open(vocabulary_filepath, "w", encoding="utf-8") as f:
        f.write("\n".join([str(w) for w in vocabulary]))


def load_assets_utf8(self, dir_path):
    if self.input_vocabulary is not None:
        return

    vocabulary_filepath = tf.io.gfile.join(
        dir_path, "vocabulary.txt"
    )

    with open(vocabulary_filepath, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

        while lines and lines[-1] == "":
            lines.pop()

        if tf.as_dtype(self.vocabulary_dtype) == tf.string:
            values = [str(line) for line in lines]
        else:
            values = [int(line) for line in lines]

        if self.output_mode == "tf_idf":
            idf_weights = self.idf_weights_const.numpy()
            self.set_vocabulary(values, idf_weights=idf_weights)
        else:
            self.set_vocabulary(values)


IndexLookup.save_assets = save_assets_utf8
IndexLookup.load_assets = load_assets_utf8

logger = logging.getLogger(__name__)

# 2. INITIALIZE FASTAPI
app = FastAPI(
    title="SMS Spam Detection API",
    description="An API that classifies SMS messages using six machine learning models.",
    version="1.0.0"
)

# 3. LOAD SAVED MODELS
MODEL_DIR = Path(__file__).parent / "models"

tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

models = {
    "Multinomial Naive Bayes": joblib.load(
        MODEL_DIR / "multinomial_nb.pkl"
    ),

    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.pkl"
    ),

    "Weighted Logistic Regression": joblib.load(
        MODEL_DIR / "weighted_logistic_regression.pkl"
    ),

    "SVM": joblib.load(
        MODEL_DIR / "svm_model.pkl"
    ),

    "Weighted SVM": joblib.load(
        MODEL_DIR / "weighted_svm_model.pkl"
    )
}

lstm_model = tf.keras.models.load_model(
    MODEL_DIR / "weighted_lstm.keras"
)

# 4. REQUEST VALIDATION
class SMSRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=10000,
        description="The SMS message to classify."
    )

# 5. PREDICTION FUNCTION
def get_prediction(model, vectorized_message):
    prediction = int(model.predict(vectorized_message)[0])

    result = {
        "prediction": "SPAM" if prediction == 1 else "HAM",
        "class_id": prediction
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(
            vectorized_message
        )[0]

        result["probability"] = {
            "HAM": float(probabilities[0]),
            "SPAM": float(probabilities[1])
        }

    elif hasattr(model, "decision_function"):
        score = float(
            np.ravel(
                model.decision_function(vectorized_message)
            )[0]
        )

        result["decision_score"] = score

    return result

# 6. API ENDPOINTS
@app.get("/")
def home():
    return {
        "message": "SMS Spam Detection API is running!",
        "models_loaded": len(models) + 1
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models": list(models.keys()) + ["Weighted Bi-LSTM"]
    }


@app.post("/predict")
def predict_sms(request: SMSRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid SMS message."
        )

    try:
        # Traditional ML predictions
        vectorized_message = tfidf_vectorizer.transform(
            [message]
        )

        results = {}

        for model_name, model in models.items():
            results[model_name] = get_prediction(
                model, vectorized_message
            )

        # Bi-LSTM prediction
        lstm_input = tf.constant([message], dtype=tf.string)

        lstm_prediction = lstm_model.predict(
            lstm_input,
            verbose=0
        )

        spam_probability = float(
            np.ravel(lstm_prediction)[0]
        )

        lstm_class = int(spam_probability >= 0.5)

        results["Weighted Bi-LSTM"] = {
            "prediction": (
                "SPAM" if lstm_class == 1 else "HAM"
            ),
            "class_id": lstm_class,
            "probability": {
                "HAM": 1.0 - spam_probability,
                "SPAM": spam_probability
            }
        }

        return {
            "message": message,
            "results": results
        }

    except Exception:
            logger.exception("An error occurred during sms prediction.")
    
            raise HTTPException(
                status_code=500,
                detail="Prediction failed. Please try again later."
            )
    