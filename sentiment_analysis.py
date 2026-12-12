import re
import string
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.feature_extraction.text import (
  CountVectorizer,
  TfidfVectorizer,
  ENGLISH_STOP_WORDS,
)


st.set_page_config(page_title="Emotion Classifier", page_icon="💬")
st.title("Emotion Classifier")
st.write("Train text-classification models and predict the emotion of a message.")

EMOTION_NUMBER = {
  "sadness": 0,
  "anger": 1,
  "love": 2,
  "surprise": 3,
  "fear": 4,
  "joy": 5,
}
NUMBER_EMOTION = {value: key for key, value in EMOTION_NUMBER.items()}
STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):
  """Apply the notebook's lowercase, punctuation, number, and stopword cleanup."""
  text = str(text).lower()
  text = text.translate(str.maketrans("", "", string.punctuation))
  text = "".join(char for char in text if not char.isdigit() and char.isascii())
  tokens = re.findall(r"\b\w+\b", text)
  return " ".join(token for token in tokens if token not in STOP_WORDS)


@st.cache_resource
def train_models():
  data_path = Path("train.txt")
  if not data_path.exists():
    raise FileNotFoundError("Place train.txt in the same folder as app.py.")

  df = pd.read_csv(
    data_path,
    sep=";",
    header=None,
    names=["text", "emotion"],
  )
  df = df.dropna(subset=["text", "emotion"]).drop_duplicates()
  df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
  df = df[df["emotion"].isin(EMOTION_NUMBER)].copy()

  if df.empty:
    raise ValueError("No rows with recognized emotion labels were found.")

  df["text"] = df["text"].apply(clean_text)
  df["emotion_id"] = df["emotion"].map(EMOTION_NUMBER)

  X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["emotion_id"],
    test_size=0.20,
    random_state=42,
  )

  bow_vectorizer = CountVectorizer()
  X_train_bow = bow_vectorizer.fit_transform(X_train)
  X_test_bow = bow_vectorizer.transform(X_test)

  tfidf_vectorizer = TfidfVectorizer()
  X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
  X_test_tfidf = tfidf_vectorizer.transform(X_test)

  models = {
    "Naive Bayes (Bag of Words)": (
      MultinomialNB().fit(X_train_bow, y_train),
      bow_vectorizer,
      X_test_bow,
    ),
    "Naive Bayes (TF-IDF)": (
      MultinomialNB().fit(X_train_tfidf, y_train),
      tfidf_vectorizer,
      X_test_tfidf,
    ),
    "Logistic Regression (TF-IDF)": (
      LogisticRegression(max_iter=1000).fit(X_train_tfidf, y_train),
      tfidf_vectorizer,
      X_test_tfidf,
    ),
  }

  return models, y_test


try:
  with st.spinner("Training models..."):
    models, y_test = train_models()
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
  st.error(str(error))
  st.stop()

st.subheader("Model evaluation")
scores = {
  name: accuracy_score(y_test, model.predict(X_test_features))
  for name, (model, _, X_test_features) in models.items()
}
st.dataframe(
  pd.DataFrame(
    [{"Model": name, "Accuracy": score} for name, score in scores.items()]
  ).set_index("Model"),
  use_container_width=True,
)

selected_model = st.selectbox("Choose a model", list(models))
model, vectorizer, _ = models[selected_model]

st.subheader("Predict an emotion")
message = st.text_area("Enter text", placeholder="Type a message here...")

if st.button("Predict", type="primary"):
  if not message.strip():
    st.warning("Enter some text to classify.")
  else:
    features = vectorizer.transform([clean_text(message)])
    predicted_id = int(model.predict(features)[0])
    predicted_emotion = NUMBER_EMOTION[predicted_id]

    st.success(f"Predicted emotion: **{predicted_emotion.title()}**")

    if hasattr(model, "predict_proba"):
      probabilities = model.predict_proba(features)[0]
      probability_by_id = dict(zip(model.classes_, probabilities))
      st.write("Class probabilities")
      st.bar_chart(
        pd.Series(
          {
            NUMBER_EMOTION[int(class_id)]: probability
            for class_id, probability in probability_by_id.items()
          }
        )
      )

with st.expander("View classification report"):
  report = classification_report(
    y_test,
    model.predict(models[selected_model][2]),
    labels=list(NUMBER_EMOTION),
    target_names=[NUMBER_EMOTION[i].title() for i in NUMBER_EMOTION],
    output_dict=True,
    zero_division=0,
  )
  st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)