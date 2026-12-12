# Sentiment-Emotion-Classifier

An interactive Streamlit app that trains text-classification models on labeled messages, compares their accuracy, and predicts the emotion of text you enter.

## Live app

**Try it here:** [Open the deployed Streamlit app](https://your-app-name.streamlit.app)

Replace the example URL above with your deployed Streamlit app URL.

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

## Run locally

You need Python and pip installed.

1. Clone this repository and open a terminal in the project folder.
2. (Optional) Create and activate a virtual environment in PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   streamlit run sentiment_analysis.py
   ```

Streamlit will print a local URL in the terminal; open it in your browser.

## Training data

The app reads `train.txt` from the project folder. Each row should contain the message followed by its label, separated by a semicolon:

```text
I feel wonderful today;joy
I am worried about what might happen;fear
```

Rows with missing values or labels outside the six supported emotions are excluded. The app splits the data into training and test sets, trains the models, and reports performance on the test set. Keep `train.txt` in the repository root when running or deploying the app.

Only publish training data that you have permission to share.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app and select the repository and branch.
3. Set the **Main file path** to `sentiment_analysis.py`.
4. Deploy the app. Make sure `train.txt` is included in the repository.
5. Copy the app URL and replace the example link in the **Live app** section above.

## Project files

- `sentiment_analysis.py` — Streamlit app and model-training logic.
- `sentiment_analysis.ipynb` — Jupyter notebook for the project.
- `train.txt` — labeled training data used by the app.
- `requirements.txt` — Python package dependencies.
