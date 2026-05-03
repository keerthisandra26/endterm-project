from flask import Flask, request, jsonify, render_template
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

app = Flask(__name__)
analyzer = SentimentIntensityAnalyzer()

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/analyze', methods=['POST'])
def analyze():
    texts = request.json.get('texts', [])

    results = []
    for t in texts:
        score = analyzer.polarity_scores(t)
        results.append({
            "text": t,
            "Score": score['compound'],
            "pos": score['pos'],
            "neu": score['neu'],
            "neg": score['neg']
        })

    df = pd.DataFrame(results)

    return jsonify(df.to_dict(orient='records'))

if __name__ == '__main__':
    app.run(debug=True)