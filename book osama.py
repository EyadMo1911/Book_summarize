from flask import Flask, request, jsonify
import nltk
import string
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from collections import Counter
import os
from werkzeug.utils import secure_filename

# NLTK setup
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Text Summarization Functions ---
def extract_text_from_book(book_path):
    with open(book_path, 'r', encoding='latin-1') as file:
        return file.read()

def split_into_sentences(text):
    return sent_tokenize(text)

def clean_text(text):
    words = text.lower().translate(str.maketrans('', '', string.punctuation)).split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

def get_sentence_scores(sentences):
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)
    tfidf_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()

    word_frequencies = Counter()
    for sentence in sentences:
        for word in sentence.split():
            word_frequencies[word] += 1

    max_freq = max(word_frequencies.values(), default=1)
    for word in word_frequencies:
        word_frequencies[word] /= max_freq

    combined_scores = []
    for i, sentence in enumerate(sentences):
        score = tfidf_scores[i] + sum(word_frequencies.get(word, 0) for word in sentence.split())
        combined_scores.append(score)

    return np.array(combined_scores)

def summarize(sentences, scores, n=5):
    top_sentence_indices = scores.argsort()[-n:][::-1]
    best_sentences = [sentences[i] for i in top_sentence_indices]
    return ' '.join(best_sentences)

# --- API Route ---
@app.route('/summarize-book', methods=['POST'])
def summarize_book():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files['file']
    sentence_count = request.form.get('sentence_count', 5)

    try:
        sentence_count = int(sentence_count)
    except ValueError:
        return jsonify({"error": "Sentence count must be an integer."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    text = extract_text_from_book(filepath)
    if not text.strip():
        return jsonify({"error": "File is empty or has no readable text."}), 400

    original_sentences = split_into_sentences(text)
    cleaned_sentences = [clean_text(sentence) for sentence in original_sentences]
    scores = get_sentence_scores(cleaned_sentences)
    summary = summarize(original_sentences, scores, sentence_count)

    return jsonify({
        "summary": summary,
        "sentence_count": len(summary.split('.'))
    })

if __name__ == '__main__':
    app.run(debug=True)
