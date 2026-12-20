from pathlib import Path
import csv, io, sqlite3
from datetime import datetime
from flask import Flask, render_template, request, flash, redirect, url_for, make_response
from sentiment import analyse_sentiment, load_model, ModelNotTrainedError

BASE=Path(__file__).resolve().parent
app=Flask(__name__)
app.secret_key='change-this-secret-key-before-public-deployment'
app.config['MAX_CONTENT_LENGTH']=2*1024*1024
DB=BASE/'history.db'

def db():
    con=sqlite3.connect(DB); con.row_factory=sqlite3.Row
    con.execute('CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, sentiment TEXT NOT NULL, confidence REAL NOT NULL, created_at TEXT NOT NULL)')
    con.commit(); return con

def save_result(text, result):
    with db() as con: con.execute('INSERT INTO history(text,sentiment,confidence,created_at) VALUES(?,?,?,?)',(text,result['sentiment'],result['confidence'],datetime.now().strftime('%Y-%m-%d %H:%M:%S')))

@app.route('/', methods=['GET','POST'])
def home():
    result=None; text=''; bulk=None
    if request.method=='POST':
        try:
            upload=request.files.get('file')
            if upload and upload.filename:
                if not upload.filename.lower().endswith('.txt'): raise ValueError('Please upload a .txt file (maximum 2 MB).')
                text=upload.read().decode('utf-8-sig').strip()
            else: text=request.form.get('text','').strip()
            result=analyse_sentiment(text); save_result(text,result)
        except UnicodeDecodeError: flash('The uploaded file is not valid UTF-8 text.','error')
        except (ValueError, ModelNotTrainedError) as e: flash(str(e),'error')
    try:
        with db() as con: history=con.execute('SELECT * FROM history ORDER BY id DESC LIMIT 8').fetchall()
    except sqlite3.Error: history=[]
    metrics={}
    metrics_path=BASE/'model_metrics.json'
    if metrics_path.exists():
        import json; metrics=json.loads(metrics_path.read_text(encoding='utf-8'))
    return render_template('index.html', result=result, text=text, history=history, metrics=metrics)

@app.route('/bulk', methods=['POST'])
def bulk():
    upload=request.files.get('csv_file')
    if not upload or not upload.filename.lower().endswith('.csv'):
        flash('Choose a CSV file with a column named text.','error'); return redirect(url_for('home'))
    try:
        frame=__import__('pandas').read_csv(upload)
        if 'text' not in frame.columns: raise ValueError('CSV must contain a column named text.')
        rows=[]
        for value in frame['text'].dropna().astype(str):
            if value.strip():
                r=analyse_sentiment(value); rows.append({'text':value,'sentiment':r['sentiment'],'confidence':r['confidence'],**r['scores']}); save_result(value,r)
        if not rows: raise ValueError('No usable text rows found in the CSV.')
        out=io.StringIO(); writer=csv.DictWriter(out,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        response=make_response(out.getvalue()); response.headers['Content-Disposition']='attachment; filename=sentiment_results.csv'; response.headers['Content-Type']='text/csv; charset=utf-8'; return response
    except Exception as e: flash(f'Could not analyse CSV: {e}','error'); return redirect(url_for('home'))

@app.route('/history')
def history_page():
    with db() as con: rows=con.execute('SELECT * FROM history ORDER BY id DESC LIMIT 200').fetchall()
    return render_template('history.html',history=rows)

@app.route('/health')
def health(): return {'status':'ok','model_exists':(BASE/'sentiment_model.joblib').exists()}

if __name__=='__main__':
    try: load_model()
    except ModelNotTrainedError: print('Run python train_model.py before starting the app.')
    app.run(host='127.0.0.1',port=5000,debug=False)
