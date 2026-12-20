# Sentiment Studio — NLP & Machine Learning

A Flask web application that classifies text as positive, neutral or negative. It includes single-text analysis, `.txt` uploads, browser speech input (Chrome-supported browsers), per-class probability charts, CSV batch analysis with downloadable results, and a local SQLite prediction history.

## Requirements
- Python 3.10 or newer
- Internet connection for the CDN-hosted Chart.js and optional Google Fonts (the core analysis runs locally)

## Windows setup
1. Extract this ZIP.
2. Open the extracted `sentiment-analysis-pro` folder in Command Prompt or VS Code terminal.
3. Create and activate a virtual environment:

```bat
py -m venv venv
venv\Scripts\activate
```

4. Install dependencies:

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Train and evaluate the models:

```bat
python train_model.py
```

This compares Multinomial Naive Bayes and Logistic Regression using a stratified hold-out split, chooses the model with the higher macro-F1 score, and creates `sentiment_model.joblib` and `model_metrics.json`.

6. Start the web application:

```bat
python app.py
```

7. Open http://127.0.0.1:5000 in your browser. Stop the server with Ctrl+C.

## Dataset format
`dataset.csv` must contain two columns: `text` and `sentiment`. Allowed labels are `positive`, `neutral`, and `negative`. Add more varied, correctly labelled real examples to improve generalization, then rerun `python train_model.py`.

## CSV batch format
Upload a CSV with a column named `text`. The app downloads a `sentiment_results.csv` containing the input text, predicted label, confidence, and all three class probabilities.

## Important limitations
- The starter dataset is intentionally small (45 labelled examples). A hold-out evaluation on such a small dataset is highly unstable and is not evidence of production-grade accuracy.
- TF-IDF plus traditional classifiers may miss sarcasm, context, mixed emotions, slang and language-specific expressions.
- Model probability values are estimates, not guaranteed correctness or calibrated confidence.
- Speech recognition is provided by the browser and may require network access and microphone permission.
- This is an educational demonstration, not a tool for clinical, employment, financial or other high-stakes decisions.

## Project structure
```
sentiment-analysis-pro/
├── app.py
├── sentiment.py
├── train_model.py
├── dataset.csv
├── requirements.txt
├── templates/
│   ├── index.html
│   └── history.html
└── static/style.css
```
