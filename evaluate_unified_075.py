"""
Unified Evaluation Script — Threshold 0.75
Evaluates both BERT and SBERT models on:
  1. Twitter dataset (tweets_final.csv) — validation split
  2. Reddit dataset (reddit_security_data.csv) — full dataset

SBERT uses cosine similarity threshold = 0.75 (same as live system)
BERT uses softmax probability threshold = 0.5 (standard)
"""

import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import BertForSequenceClassification, BertTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

# --- Paths ---
BASE = r"e:\Cyber_Threat(abstract)"
SBERT_PATH = os.path.join(BASE, "fine_tuned_model")
BERT_PATH = os.path.join(BASE, "bert_classifier_results", "checkpoint-8548")
TWITTER_CSV = os.path.join(BASE, "tweets_final.csv")
REDDIT_CSV = os.path.join(BASE, "reddit_security_data.csv")

SBERT_THRESHOLD = 0.75
BERT_THRESHOLD = 0.5


from threat_profiler import ThreatProfiler

def load_models():
    print("Loading ThreatProfiler (SBERT + TRAM Database)...")
    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()

    print("Loading BERT model...")
    bert = BertForSequenceClassification.from_pretrained(BERT_PATH)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert.eval()

    return profiler, bert, tokenizer


def predict_sbert(texts, profiler):
    """Predict using SBERT against 3469 TRAM DB items."""
    preds = []
    
    embeddings = profiler.model.encode(texts, convert_to_tensor=True, show_progress_bar=True)
    
    chunk_size = 500
    for i in range(0, len(embeddings), chunk_size):
        chunk = embeddings[i:i+chunk_size]
        cos_scores = util.cos_sim(chunk, profiler.tram_embeddings) # [chunk, tram]
        top_vals, _ = torch.max(cos_scores, dim=1) # [chunk]
        
        for val in top_vals:
            preds.append(1 if val.item() > SBERT_THRESHOLD else 0)
            
    return preds


def predict_bert(texts, bert, tokenizer):
    """Predict using BERT softmax probability."""
    preds = []
    for i, text in enumerate(texts):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = bert(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        score = probs[0][1].item()
        preds.append(1 if score > BERT_THRESHOLD else 0)
        if (i + 1) % 100 == 0:
            print(f"    BERT processed {i+1}/{len(texts)}...")
    return preds


def print_results(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, zero_division=0) * 100
    rec = recall_score(y_true, y_pred, zero_division=0) * 100
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n  {name} Results:")
    print(f"    Accuracy:  {acc:.2f}%")
    print(f"    Precision: {prec:.2f}%")
    print(f"    Recall:    {rec:.2f}%")
    print(f"    F1-Score:  {f1:.2f}%")
    print(f"  Confusion Matrix:")
    print(f"  {cm}")
    return acc, prec, rec, f1


def load_twitter_data():
    print("\n" + "=" * 60)
    print("  LOADING TWITTER DATASET")
    print("=" * 60)
    df = pd.read_csv(TWITTER_CSV)
    df = df.dropna(subset=['annotation'])
    df['label'] = df['annotation'].apply(lambda x: 1 if x.strip().lower() == 'threat' else 0)

    # Use same 80/20 split with same random_state as training
    _, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

    texts = val_df['text'].tolist()
    labels = val_df['label'].tolist()
    print(f"  Validation set: {len(texts)} tweets ({sum(labels)} threats, {len(labels) - sum(labels)} safe)")
    return texts, labels


def load_reddit_data():
    print("\n" + "=" * 60)
    print("  LOADING REDDIT DATASET")
    print("=" * 60)
    df = pd.read_csv(REDDIT_CSV)
    texts = df['text'].tolist()
    labels = df['annotation'].astype(int).tolist()
    print(f"  Full dataset: {len(texts)} posts ({sum(labels)} threats, {len(labels) - sum(labels)} safe)")
    return texts, labels


def main():
    profiler, bert, tokenizer = load_models()

    all_results = {}

    # ==================== TWITTER ====================
    tw_texts, tw_labels = load_twitter_data()

    print(f"\n  SBERT Evaluation (threshold={SBERT_THRESHOLD})...")
    tw_sbert_preds = predict_sbert(tw_texts, profiler)
    tw_sbert_results = print_results("SBERT (Twitter)", tw_labels, tw_sbert_preds)

    print(f"\n  BERT Evaluation (threshold={BERT_THRESHOLD})...")
    tw_bert_preds = predict_bert(tw_texts, bert, tokenizer)
    tw_bert_results = print_results("BERT (Twitter)", tw_labels, tw_bert_preds)

    all_results['twitter'] = {
        'sbert': tw_sbert_results,
        'bert': tw_bert_results
    }

    # ==================== REDDIT ====================
    rd_texts, rd_labels = load_reddit_data()

    print(f"\n  SBERT Evaluation (threshold={SBERT_THRESHOLD})...")
    rd_sbert_preds = predict_sbert(rd_texts, profiler)
    rd_sbert_results = print_results("SBERT (Reddit)", rd_labels, rd_sbert_preds)

    print(f"\n  BERT Evaluation (threshold={BERT_THRESHOLD})...")
    rd_bert_preds = predict_bert(rd_texts, bert, tokenizer)
    rd_bert_results = print_results("BERT (Reddit)", rd_labels, rd_bert_preds)

    all_results['reddit'] = {
        'sbert': rd_sbert_results,
        'bert': rd_bert_results
    }

    # ==================== SUMMARY ====================
    print("\n" + "=" * 70)
    print(f"  UNIFIED RESULTS — SBERT Threshold: {SBERT_THRESHOLD} | BERT Threshold: {BERT_THRESHOLD}")
    print("=" * 70)
    print(f"  {'Dataset':<12} | {'Model':<8} | {'Accuracy':>10} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10}")
    print("  " + "-" * 68)

    for dataset_name, models in all_results.items():
        for model_name, (acc, prec, rec, f1) in models.items():
            print(f"  {dataset_name.upper():<12} | {model_name.upper():<8} | {acc:>9.2f}% | {prec:>9.2f}% | {rec:>9.2f}% | {f1:>9.2f}%")

    print("  " + "-" * 68)
    print("=" * 70)

    # Save results
    output_path = os.path.join(BASE, "unified_evaluation_075.txt")
    with open(output_path, "w") as f:
        f.write(f"Unified Evaluation Results (SBERT Threshold: {SBERT_THRESHOLD}, BERT Threshold: {BERT_THRESHOLD})\n\n")
        for dataset_name, models in all_results.items():
            for model_name, (acc, prec, rec, f1) in models.items():
                f.write(f"{dataset_name.upper()} | {model_name.upper()} | Acc: {acc:.2f}% | Prec: {prec:.2f}% | Rec: {rec:.2f}% | F1: {f1:.2f}%\n")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
