from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

BASE = Path(__file__).resolve().parent
DATA = BASE / 'dataset.csv'

def main():
    df = pd.read_csv(DATA).dropna(subset=['text', 'sentiment'])
    df['text'] = df['text'].astype(str).str.strip()
    df['sentiment'] = df['sentiment'].astype(str).str.lower().str.strip()
    df = df[(df.text != '') & df.sentiment.isin(['positive','negative','neutral'])].drop_duplicates()
    if df.sentiment.nunique() != 3 or df.sentiment.value_counts().min() < 2:
        raise SystemExit('Dataset must contain at least two examples for each of positive, neutral and negative.')
    X_train, X_test, y_train, y_test = train_test_split(df.text, df.sentiment, test_size=0.25, random_state=42, stratify=df.sentiment)
    candidates = {
      'Multinomial Naive Bayes': MultinomialNB(alpha=0.5),
      'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced')
    }
    results, fitted = [], []
    for name, estimator in candidates.items():
        pipe = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=20000, sublinear_tf=True)), ('classifier', estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average='macro', zero_division=0)
        results.append({'model': name, 'accuracy': round(float(accuracy_score(y_test,pred)),4), 'precision_macro':round(float(p),4), 'recall_macro':round(float(r),4), 'f1_macro':round(float(f),4), 'classification_report':classification_report(y_test,pred,zero_division=0,output_dict=True), 'confusion_matrix':confusion_matrix(y_test,pred,labels=['positive','neutral','negative']).tolist()})
        fitted.append((f, name, pipe))
    _, winner, best = max(fitted, key=lambda x:x[0])
    bundle={'pipeline':best, 'model_name':winner, 'labels':['positive','neutral','negative'], 'dataset_rows':int(len(df)), 'test_size':int(len(X_test))}
    joblib.dump(bundle, BASE/'sentiment_model.joblib')
    (BASE/'model_metrics.json').write_text(json.dumps({'selected_model':winner,'dataset_rows':len(df),'class_counts':df.sentiment.value_counts().to_dict(),'models':results},indent=2),encoding='utf-8')
    print(f'Training complete. Selected: {winner}. Dataset: {len(df)} rows. Test set: {len(X_test)} rows.')
    for x in results: print(f"{x['model']}: accuracy={x['accuracy']:.3f}, macro-F1={x['f1_macro']:.3f}")
    print('Saved sentiment_model.joblib and model_metrics.json')
if __name__ == '__main__': main()
