# SMS Spam Detection — Technical Documentation

## 1. Project Description

This project implements an SMS spam classification system using traditional machine learning algorithms and a deep learning model.

The objective is to classify a text message into one of two categories:

- **HAM (0):** A legitimate message.
- **SPAM (1):** An unwanted or fraudulent message.

The project includes model development, performance evaluation, model serialization, a FastAPI backend, and a Streamlit frontend.

Six models are made available through the application.

## 2. Dataset

### 2.1 Data Source

The dataset used is the SMS Spam Collection from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

The notebook loads the dataset from:

`spam_dataset.csv`

The source data contains a label column (`v1`) and a message column (`v2`), alongside additional empty columns that are removed during preparation.

### 2.2 Data Preparation

The notebook performs the following operations:

1. Loads the CSV file using Pandas with `latin-1` encoding.
2. Removes the unused columns.
3. Renames `v1` to `label` and `v2` to `Text`.
4. Converts the labels into numerical values.

The label encoding is:

| Original label | Encoded value |
|---|---:|
| ham | 0 |
| spam | 1 |

### 2.3 Dataset Distribution and Splitting

The dataset contains 5,572 messages.

It is divided into three subsets using stratified train-test splitting with a random state of 42.

The first split reserves 20% for testing. The remaining 80% is then split again, with 20% of that portion reserved for validation.

| Dataset | Samples | Approximate proportion |
|---|---:|---:|
| Training | 3,565 | 64% |
| Validation | 892 | 16% |
| Testing | 1,115 | 20% |
| **Total** | **5,572** | **100%** |

Stratification preserves the approximate HAM/SPAM class proportions across the three subsets.

The test set contains 966 HAM messages and 149 SPAM messages.

## 3. Text Processing

The project uses two different text-processing approaches.

### 3.1 TF-IDF Vectorisation

The traditional machine learning models use Scikit-learn's `TfidfVectorizer`.

TF-IDF (Term Frequency-Inverse Document Frequency) transforms text into numerical feature vectors.

The vectorizer is fitted using the training messages:

```python
tfidf_vector = TfidfVectorizer()

X_train_vector = tfidf_vector.fit_transform(X_train)
X_test_vector = tfidf_vector.transform(X_test)
X_val_vector = tfidf_vector.transform(X_val)
```

Fitting the vectorizer on the training data only helps prevent information from the validation and test sets from influencing the learned vocabulary and IDF values.

The fitted vectorizer is saved as:

`tfidf_vectorizer.pkl`

### 3.2 Text Vectorisation for the Bi-LSTM

The Bi-LSTM uses Keras `TextVectorization`.

The notebook calculates the approximate vocabulary size and the 95th percentile of message lengths.

The resulting configuration is:

| Parameter | Value |
|---|---:|
| Approximate vocabulary size | 15,686 |
| Maximum token setting | 15,686 |
| Sequence length | 33 |
| Embedding dimension | 128 |

The vectorization layer uses:

```python
standardize="lower_and_strip_punctuation"
output_mode="int"
output_sequence_length=33
```

The vectorizer is adapted using the training messages.

This converts each message into a fixed-length sequence of integer token IDs.

## 4. Machine Learning Models

The project compares several algorithms to examine their performance on the same classification task.

### 4.1 Multinomial Naive Bayes

Multinomial Naive Bayes serves as the baseline model.

It is trained using the TF-IDF feature vectors and is suited to text classification tasks involving word-based features.

The fitted model is saved as:

`multinomial_nb.pkl`

### 4.2 Logistic Regression

The original Logistic Regression model is configured with:

```python
LogisticRegression(max_iter=1000)
```

A second version uses balanced class weights:

```python
LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)
```

The purpose of the weighted version is to give greater importance to the minority SPAM class during training.

The models are saved as:

- `logistic_regression.pkl`
- `weighted_logistic_regression.pkl`

### 4.3 Support Vector Machine

The project uses a Support Vector Classifier with a linear kernel:

```python
svm.SVC(kernel="linear")
```

A second version uses balanced class weights:

```python
svm.SVC(
    kernel="linear",
    class_weight="balanced"
)
```

The models are saved as:

- `svm_model.pkl`
- `weighted_svm_model.pkl`

The SVM models expose decision scores through `decision_function`. These scores indicate the model's position relative to its decision boundary; they are not probabilities.

## 5. Deep Learning Model: Bidirectional LSTM

### 5.1 Architecture

The project implements a Bidirectional Long Short-Term Memory network using TensorFlow and Keras.

The architecture consists of:

1. String input layer.
2. TextVectorization layer.
3. Embedding layer.
4. First Bidirectional LSTM layer with 64 units and `return_sequences=True`.
5. Second Bidirectional LSTM layer with 64 units.
6. Dropout layer with a rate of 0.1.
7. Dense layer with 32 units and ReLU activation.
8. Output Dense layer with one unit and sigmoid activation.

The output layer produces a value between 0 and 1, representing the model's predicted SPAM probability.

A threshold of 0.5 is used to convert the output into a binary prediction.

### 5.2 Embedding Layer

The embedding layer converts token IDs into dense numerical vectors.

Its configuration uses:

- Input dimension: 15,687
- Output dimension: 128
- Initializer: Uniform

The embedding layer allows the network to learn numerical representations of words during training.

### 5.3 Original and Weighted Bi-LSTM

Two Bi-LSTM variants are trained:

- Original Bi-LSTM
- Weighted Bi-LSTM

The class weights are calculated using Scikit-learn's `compute_class_weight` with the balanced strategy.

The resulting weights are approximately:

| Class | Weight |
|---|---:|
| HAM (0) | 0.5774 |
| SPAM (1) | 3.7291 |

The weighted model assigns a higher training weight to SPAM messages because they are the minority class.

Both models use:

- Adam optimizer
- Binary crossentropy loss
- Accuracy metric
- Early stopping based on validation loss
- Patience of 2 epochs
- Restoration of the best weights

The maximum training duration is 10 epochs.

The original Bi-LSTM is evaluated in the notebook, while the weighted Bi-LSTM is the neural network model used by the application.

### 5.4 Weighted Bi-LSTM Parameters

The saved weighted Bi-LSTM has:

| Parameter | Count |
|---|---:|
| Trainable parameters | 2,209,729 |
| Non-trainable parameters | 0 |
| Optimizer parameters | 4,419,460 |
| Total reported by Keras | 6,629,189 |

The model therefore has approximately **2.21 million trainable parameters**. The larger total reported by Keras includes optimizer state.

The saved model is:

`weighted_lstm.keras`

### 5.5 Model Serialization Consideration

During model saving and loading on Windows, the Keras vocabulary assets required explicit UTF-8 handling.

The notebook applies custom `IndexLookup.save_assets` and `IndexLookup.load_assets` methods that write and read the vocabulary using UTF-8 encoding.

The weighted Bi-LSTM is then saved and loaded again to verify that the serialized model can be restored.

The corresponding vocabulary compatibility patch must be applied before loading the saved model in an environment that requires this workaround.

## 6. Model Evaluation

The models are evaluated using the held-out test set.

The evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score

For the binary classification reports, SPAM (class 1) is treated as the positive class for precision, recall, and F1-score.

### 6.1 Test Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 95.43% | 100.00% | 65.77% | 79.35% |
| Logistic Regression | 96.95% | 100.00% | 77.18% | 87.12% |
| Weighted Logistic Regression | 97.85% | 91.39% | 92.62% | 92.00% |
| SVM | 98.30% | 98.51% | 88.59% | 93.29% |
| Weighted SVM | 98.39% | 97.81% | 89.93% | 93.71% |
| Original Bi-LSTM | 97.76% | 100.00% | 83.22% | 90.84% |
| Weighted Bi-LSTM | 98.21% | 95.74% | 90.60% | 93.10% |

The original Bi-LSTM is included here because it was evaluated in the notebook, even though it is not one of the six models exposed by the application.

### 6.2 Observations

The Weighted SVM achieved the highest test accuracy among the evaluated models at approximately 98.39%.

The Weighted Bi-LSTM achieved approximately 98.21% test accuracy and a SPAM recall of approximately 90.60%.

The unweighted Multinomial Naive Bayes and Logistic Regression models achieved high precision but lower SPAM recall. This indicates that they missed a larger proportion of actual SPAM messages than some of the weighted models.

Class weighting improved the SPAM recall of both Logistic Regression and SVM in this experiment, although it also changed the balance between precision and recall.

These results illustrate why accuracy alone is not sufficient when evaluating an imbalanced classification problem.

## 7. Backend Implementation

The application uses FastAPI to expose the trained models through an HTTP API.

The backend loads the saved machine learning models, the TF-IDF vectorizer, and the weighted Bi-LSTM.

### 7.1 API Routes

The backend provides the following routes:

| Route | Purpose |
|---|---|
| `/` | Root endpoint |
| `/health` | Health-check endpoint |
| `/predict` | Message classification endpoint |

### 7.2 Prediction Workflow

The prediction endpoint accepts a message as JSON input.

The general request structure is:

```json
{
  "message": "Your SMS message goes here"
}
```

The backend processes the message using the appropriate preprocessing method:

- The five traditional machine learning models use the saved TF-IDF vectorizer.
- The weighted Bi-LSTM receives a TensorFlow string tensor.

Each model generates an independent prediction.

For the SVM models, the backend obtains a decision score rather than a probability.

The response contains the analysed message and the individual model results.

## 8. Frontend Implementation

The frontend is developed using Streamlit.

It provides an interface for submitting messages and comparing the predictions returned by the backend.

### 8.1 Main Features

- Text area for entering SMS messages.
- Maximum message length of 10,000 characters.
- Empty-message validation.
- Analysis button to submit the message.
- Individual result cards for the six models.
- Prediction probability displays where supported.
- SVM decision-score displays.
- Summary metrics for the number of HAM and SPAM predictions.
- Clear Results button.

### 8.2 Communication with the Backend

The frontend uses the Python `requests` library to send a POST request to:

`{API_URL}/predict`

The request contains the message as JSON.

The `API_URL` environment variable controls the backend address. If it is not configured, the frontend defaults to:

`http://127.0.0.1:8000`

The request uses a timeout of 120 seconds.

The frontend also handles connection errors, timeouts, HTTP errors, and unexpected responses.

### 8.3 Results Dashboard

The dashboard displays the analysed message and the individual predictions.

It calculates the number of models that predicted HAM and the number that predicted SPAM.

These counts are not an ensemble prediction. Each model operates independently, and the application does not combine their outputs into a single final classification.

For models that return probabilities, the frontend displays the HAM and SPAM values.

For SVM models, it displays the decision score separately rather than presenting it as a probability.

## 9. Saved Model and Supporting Files

The main serialized files include:

| File | Description |
|---|---|
| `multinomial_nb.pkl` | Multinomial Naive Bayes model |
| `logistic_regression.pkl` | Original Logistic Regression model |
| `weighted_logistic_regression.pkl` | Weighted Logistic Regression model |
| `svm_model.pkl` | Original SVM model |
| `weighted_svm_model.pkl` | Weighted SVM model |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `weighted_lstm.keras` | Weighted Bi-LSTM model |

The training notebook also contains the original Bi-LSTM experiment and the evaluation workflow.

## 10. Limitations

1. **Dataset representation:** The models learn from the patterns and message types represented in the training dataset. New spam techniques may not be recognised.
2. **Class imbalance:** Although class weighting is explored, the dataset remains imbalanced.
3. **Model differences:** The six models may disagree on individual messages.
4. **Probability interpretation:** Model probabilities are estimates and should not be treated as guarantees. SVM decision scores are not probabilities.
5. **No ensemble decision:** The application compares individual predictions but does not produce a combined ensemble classification.
6. **Text variation:** Unusual wording, abbreviations, spelling variations, and messages unlike those in the training data may affect predictions.

## 11. Future Improvements

Potential improvements include:

- Testing on newer and more diverse SMS datasets.
- Evaluating performance on messages collected outside the original dataset.
- Further tuning model hyperparameters.
- Exploring additional text representation techniques.
- Comparing alternative neural network architectures.
- Improving the application with additional model analysis and comparison features.

## 12. Conclusion

This project demonstrates a complete SMS spam classification workflow, from dataset preparation and model training to API development and interactive frontend integration.

It compares traditional machine learning algorithms with a Bidirectional LSTM and explores the effect of class weighting on model performance.

The Weighted SVM achieved the highest test accuracy among the evaluated models, while the Weighted Bi-LSTM also demonstrated strong performance.

The application makes these six model predictions accessible through a single interface, allowing their outputs to be examined side by side.