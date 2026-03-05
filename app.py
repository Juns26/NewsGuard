from flask import Flask, render_template, request, jsonify
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import os
import requests
from bs4 import BeautifulSoup
import re
from duckduckgo_search import DDGS

app = Flask(__name__)

# Try to load custom trained transformer locally, else use a state-of-the-art pre-trained HF Model!
LOCAL_MODEL_DIR = './transformer_fake_news'
if os.path.exists(LOCAL_MODEL_DIR):
    print(f"Loading custom Fine-Tuned Local Transformer from {LOCAL_MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(LOCAL_MODEL_DIR)
    fake_news_pipeline = pipeline("text-classification", model=model, tokenizer=tokenizer, truncation=True, max_length=512)
else:
    print("No local transformer found. Initializing a pre-trained SOTA Transformer Fake News Model...")
    # Using an excellent text classification model on HF
    fake_news_pipeline = pipeline("text-classification", model="hamzab/roberta-fake-news-classification", truncation=True, max_length=512)

print("Initializing Summarization Transformer Pipeline... (Downloading fast-distilbart)")
# Use a fast distilbart variant for Summarization
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", max_length=150, truncation=True)
print("Startup Complete!")

def get_similar_news(keywords):
    try:
        ddgs = DDGS()
        results = ddgs.news(keywords[:80], max_results=3) # Limit query string length
        return [{"title": r['title'], "url": r['url'], "source": r.get('source', 'Unknown')} for r in results] if results else []
    except Exception as e:
        print(f"DuckDuckGo Error: {e}")
        return []

def extract_content(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        title = soup.title.string if soup.title else "Untitled Article"
        
        paragraphs = soup.find_all('p')
        text_content = ' '.join([p.get_text() for p in paragraphs])
        text_content = re.sub(r'\s+', ' ', text_content).strip()
        
        if len(text_content.split()) < 30:
            return None, title, "Not enough text content to analyze with a Transformer. Provide a detailed news article."
            
        return text_content, title, None
    except Exception as e:
        return None, None, str(e)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    url = data.get('url')
    
    if not url: return jsonify({'error': 'No URL Provided.'}), 400
        
    text_content, title, extract_error = extract_content(url)
    if extract_error:
         return jsonify({'error': extract_error, 'title': title}), 400
         
    # 1. Fake News Transformer Classification
    # Only supply the first block of text so memory doesn't explode. Pipelinemax_len handles this, but trimming helps speed.
    trimmed_text = " ".join(text_content.split()[:500])
    
    classification_res = fake_news_pipeline(trimmed_text)[0]
    
    # Map Labels: Custom Model vs Pre-Trained
    # mrm8488 model outputs 'LABEL_0' (Real) and 'LABEL_1' (Fake), or sometimes 'Fake' / 'Real'.
    predicted_label = str(classification_res['label']).upper()
    confidence = classification_res['score']
    
    # Normalize labels across whatever HF model operates
    if "FAKE" in predicted_label or "1" in predicted_label:
        final_prediction = "Fake"
    else:
        final_prediction = "Real"
        
    # 2. Transformer Summarization
    summary_res = summarizer(trimmed_text, min_length=30, max_length=150, do_sample=False)
    summary_text = summary_res[0]['summary_text']
        
    # 3. DuckDuckGo Alternative Headlines
    similar_news = get_similar_news(title)
        
    return jsonify({
        'result': final_prediction,
        'confidence': confidence,
        'title': title,
        'summary': summary_text,
        'word_count': len(text_content.split()),
        'related_articles': similar_news
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
