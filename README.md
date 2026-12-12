# Sentiment-Emotion-Classifier

An interactive Streamlit app that trains text-classification models on labeled messages, compares their accuracy, and predicts the emotion of text you enter.

## Live app

**Try it here:** [[Open the deployed Streamlit app](https://sentiment-emotion-classifier-9weysmis48u8w6nendve9x.streamlit.app/)]


## Features

- Compare three machine-learning models:
  - Naive Bayes with Bag of Words
  - Naive Bayes with TF-IDF
  - Logistic Regression with TF-IDF
- View model accuracy and a classification report.
- Enter a message and get a predicted emotion.
- View class probabilities for the selected model.
- Clean text by lowercasing it, removing punctuation, numbers, and English stop words.

The classifier recognizes six labels: **sadness**, **anger**, **love**, **surprise**, **fear**, and **joy**.


## Project files

- `sentiment_analysis.py` — Streamlit app and model-training logic.
- `sentiment_analysis.ipynb` — Jupyter notebook for the project.
- `train.txt` — labeled training data used by the app.
- `requirements.txt` — Python package dependencies.
