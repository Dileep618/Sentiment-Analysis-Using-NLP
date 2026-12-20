from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'sentiment_model.joblib'

class ModelNotTrainedError(RuntimeError):
    pass

def load_model():
    if not MODEL_PATH.exists():
        raise ModelNotTrainedError('Model files are missing. Run: python train_model.py')
    return joblib.load(MODEL_PATH)

def analyse_sentiment(text, bundle=None):
    text = (text or '').strip()
    if not text:
        raise ValueError('Please enter some text to analyse.')
    bundle = bundle or load_model()
    pipeline = bundle['pipeline']
    prediction = str(pipeline.predict([text])[0]).lower()
    probabilities = pipeline.predict_proba([text])[0]
    classes = [str(c).lower() for c in pipeline.classes_]
    scores = {label: round(float(prob) * 100, 2) for label, prob in zip(classes, probabilities)}
    for label in ('positive', 'neutral', 'negative'):
        scores.setdefault(label, 0.0)
    return {'sentiment': prediction, 'confidence': scores[prediction], 'scores': scores}
