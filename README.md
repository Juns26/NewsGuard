# NewsGuard Pro: Transformer Fake News Engine

## 1. Description of the Problem and Dataset

### Problem
The spread of misinformation and fake news has profound implications on society, impacting public trust, elections, and public health. This AI project focuses on detecting false information by fully leveraging semantic neural networks. The objective is to evaluate the validity of a news article based on its contextual content and predict whether it is "Real" or "Fake". 

### Dataset
The local fine-tuning pipeline is built using the **`GonzaloA/fake_news`** dataset available on the HuggingFace Datasets Hub.
- **Preprocessing**: We dynamically tokenize text using the `DistilBERT` tokenizer which constructs attention masks and max-padding up to 256 tokens. 

## 2. Innovative Approach to Modelling & Baselines

### Proposed Model: Transformers (DistilBERT / DistilRoBERTa)
We completely bypassed traditional probabilistic ML models and upgraded straight to an attention-based SOTA Neural Network (a Transformer). By leveraging transfer learning from pre-trained language models, our classifier doesn't just look at word frequencies (like TF-IDF), but actually understands complex semantic nuances, sarcasm, and contextual phrasing indicative of misinformation.
- The web application executes a text-classification pipeline running `mrm8488/distilroberta-finetuned-fake-news-detection` on the backend instantly for insanely high verification accuracy.
- We also integrated a **second** Transformer Model (`sshleifer/distilbart-cnn-12-6`) dedicated entirely to actively **Summarizing** the news article.

### Related/Alternative Readings (DuckDuckGo integration)
Beyond classification, our solution executes real-time intelligence gathering via the DuckDuckGo Search API. It maps the semantic entity of the article and natively fetches 3 related trusted alternative news sources dynamically.

## 3. Advanced Frontend (Glassmorphism & Realtime Dashboard)
The old layout has been entirely scrapped. The new UI acts as a Next-Gen truth visualization engine powered by raw HTML/CSS/JS.
- Floating animated gradient orbs and frosted-glass panels (`backdrop-filter`) creates a futuristic look.
- Realtime loaders stream the execution state while the transformer runs its heavy multi-head attention matrices in the background.

## 4. Setup and Execution

### Requirements
```bash
pip install torch transformers duckduckgo-search scikit-learn pandas bs4 requests flask accelerate
```

### Run the Advanced Web Application
```bash
python app.py
```
This will start the Flask server locally on port `5000`. Wait for it to map the models into memory. The first run will inherently download the required transformer models directly to your machine cache (around ~600MB total).

### How to Locally Train the Custom Transformer (Optional)
If you wish to fine-tune the model locally on your own dataset sampling for your project demonstration:
```bash
python train_model.py
```
This executes the HuggingFace `Trainer` loop. This will generate a directory called `./transformer_fake_news`. If this directory is detected, the Flask web application `app.py` will dynamically transition to use your custom trained model for classification instead of the cloud-fetched ones!
