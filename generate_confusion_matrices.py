import pandas as pd
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from transformers import BertTokenizer, BertForSequenceClassification
from threat_profiler import ThreatProfiler

# Configuration
INPUT_FILE = r"e:\Cyber_Threat(abstract)\reddit_security_data.csv"
TWEETS_FILE = r"e:\Cyber_Threat(abstract)\tweets_final.csv"
BERT_PATH = r"e:\Cyber_Threat(abstract)\bert_classifier_results\checkpoint-8548"
OUTPUT_DIR_BERT = r"e:\Cyber_Threat(abstract)\charts\bert"
OUTPUT_DIR_SBERT = r"e:\Cyber_Threat(abstract)\charts\sbert"

# Ensure output directories exist
os.makedirs(OUTPUT_DIR_BERT, exist_ok=True)
os.makedirs(OUTPUT_DIR_SBERT, exist_ok=True)

def plot_confusion_matrix(cm, model_name, output_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Safe', 'Threat'], yticklabels=['Safe', 'Threat'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved confusion matrix to {output_path}")
    plt.close()

def evaluate_reddit():
    print(f"\n--- Loading Reddit Data from {INPUT_FILE} ---")
    try:
        df = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Error: {e}")
        return

    # Match evaluate_unified_075.py parsing exactly
    texts = df['text'].tolist()
    y_true = df['annotation'].astype(int).tolist()
    
    evaluate_dataset(texts, y_true, "Reddit")

def evaluate_tweets():
    from sklearn.model_selection import train_test_split
    print(f"\n--- Loading Tweets Data from {TWEETS_FILE} ---")
    try:
        df = pd.read_csv(TWEETS_FILE)
        
        # Normalize column name
        if 'annotation' not in df.columns:
            for col in df.columns:
                if col.lower() == 'annotation':
                    df.rename(columns={col: 'annotation'}, inplace=True)
                    break
        
        # Drop rows with missing annotations
        df = df.dropna(subset=['text', 'annotation'])
        
        # Parse Labels (threat=1, everything else=0)
        df['label_idx'] = df['annotation'].apply(
            lambda x: 1 if str(x).strip().lower() == 'threat' else 0
        )
        
        # Use the EXACT SAME validation split as BERT training (80/20, stratified, random_state=42)
        _, val_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['label_idx']
        )
        print(f"Using validation split: {len(val_df)} samples (20% of {len(df)})")
        print(f"  Threat: {val_df['label_idx'].sum()}, Non-Threat: {len(val_df) - val_df['label_idx'].sum()}")

        texts = val_df['text'].astype(str).tolist()
        y_true = val_df['label_idx'].tolist()
        
        evaluate_dataset(texts, y_true, "Tweets")

    except Exception as e:
        print(f"Error loading Tweets CSV: {e}")
        return

def evaluate_dataset(texts, y_true, dataset_name):
    # --- 1. Evaluate SBERT ---
    print(f"\nEvaluating SBERT on {dataset_name}...")
    profiler = ThreatProfiler()
    profiler.load_data()
    # Ensure TRAM embeddings are computed
    if profiler.tram_embeddings is None:
        profiler.compute_embeddings()
    
    print("Encoding user texts...")
    tweet_embeddings = profiler.model.encode(texts, batch_size=64, convert_to_tensor=True, show_progress_bar=True)
    
    print("Matching threats against TRAM Database...")
    sbert_preds = []
    from sentence_transformers import util
    
    # Batch cosine sim?
    # util.cos_sim(batch, tram) -> [batch_size, tram_size]
    # taking max over dim 1 -> top scores
    
    print("Computing similarities...")
    # Process in chunks to avoid memory issues if large
    chunk_size = 500
    for i in range(0, len(tweet_embeddings), chunk_size):
        chunk = tweet_embeddings[i:i+chunk_size]
        cos_scores = util.cos_sim(chunk, profiler.tram_embeddings) # [chunk, tram]
        top_vals, _ = torch.max(cos_scores, dim=1) # [chunk]
        
        # Threshold 0.75
        for val in top_vals:
            sbert_preds.append(1 if val.item() > 0.75 else 0)

    cm_sbert = confusion_matrix(y_true, sbert_preds)
    plot_path = os.path.join(OUTPUT_DIR_SBERT, f"{dataset_name.lower()}_sbert_confusion_matrix.png")
    plot_confusion_matrix(cm_sbert, f"SBERT - {dataset_name}", plot_path)
    
    # --- 2. Evaluate BERT ---
    print(f"\nEvaluating BERT on {dataset_name}...")
    try:
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertForSequenceClassification.from_pretrained(BERT_PATH, num_labels=2)
        model.eval()
        
        # EXACT match to predict_bert in evaluate_unified_075.py
        bert_preds = []
        for i, text in enumerate(texts):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
            with torch.no_grad():
                outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            score = probs[0][1].item()
            bert_preds.append(1 if score > 0.5 else 0)
            if (i + 1) % 100 == 0:
                print(f"    BERT processed {i+1}/{len(texts)}...")
            
        cm_bert = confusion_matrix(y_true, bert_preds)
        plot_path = os.path.join(OUTPUT_DIR_BERT, f"{dataset_name.lower()}_bert_confusion_matrix.png")
        plot_confusion_matrix(cm_bert, f"BERT - {dataset_name}", plot_path)
        
    except Exception as e:
        print(f"Error evaluating BERT: {e}")

if __name__ == "__main__":
    evaluate_reddit()
    evaluate_tweets()
