import pandas as pd
import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os

def load_data(sample_size=2000):
    print("Loading the GonzaloA/fake_news dataset from HuggingFace...")
    dataset = load_dataset('GonzaloA/fake_news')
    
    # Take a sample to keep demonstration fast. 
    # Increase sample_size for a better model but longer training times.
    df = pd.DataFrame(dataset['train']).sample(sample_size, random_state=42)
    
    # Labels: 0 = Fake, 1 = Real
    # Map to: 1 = Fake, 0 = Real for consistency
    def map_label(label):
        return 1 if label == 0 else 0
            
    df['label'] = df['label'].apply(map_label)
    df.dropna(subset=['text', 'label'], inplace=True)
    return df

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_transformer():
    print("--- Benchmark vs Transformer Mode ---")
    df = load_data(sample_size=3000) # Quick sample
    
    # Split into train/eval
    train_df = df.iloc[:2400]
    eval_df = df.iloc[2400:]
    
    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)
    
    model_name = "distilbert-base-uncased"
    print(f"Loading {model_name} tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)
        
    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_eval = eval_dataset.map(tokenize_function, batched=True)
    
    output_dir = "./transformer_fake_news"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1, # Increased epochs = better accuracy but takes longer
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        compute_metrics=compute_metrics,
    )
    
    print("Starting Fine-tuning process...")
    trainer.train()
    
    print("Evaluating Model...")
    eval_results = trainer.evaluate()
    print("Evaluation Results:", eval_results)
    
    print(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Transformer training complete! You can now use this model in the frontend app.")

if __name__ == '__main__':
    train_transformer()
