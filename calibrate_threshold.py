import pandas as pd
from threat_profiler import ThreatProfiler
from sklearn.metrics import f1_score
import numpy as np

INPUT_FILE = r"e:\Cyber_Threat(abstract)\tweets_final.csv"

def calibrate():
    print("Loading data...")
    df = pd.read_csv(INPUT_FILE).sample(200, random_state=42) # Sample 200
    
    # Ground Truth
    y_true = df['annotation'].apply(lambda x: 1 if str(x) == 'threat' else 0).tolist()
    texts = df['text'].astype(str).tolist()
    
    print("Loading Profiler...")
    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()
    
    print("Computing embeddings...")
    embeddings = profiler.model.encode(texts, batch_size=32, convert_to_tensor=True)
    
    from sentence_transformers import util
    import torch
    
    # Calculate Max Similarity for each tweet against TRAM
    print("Matching...")
    cos_scores = util.cos_sim(embeddings, profiler.tram_embeddings)
    # cos_scores shape: [200, num_tram]
    
    # Take max score for each tweet
    max_scores, _ = torch.max(cos_scores, dim=1)
    max_scores = max_scores.cpu().numpy()
    
    # Test Thresholds
    best_f1 = 0
    best_thresh = 0
    
    print("\n--- Calibration Results ---")
    for thresh in np.arange(0.3, 0.95, 0.05):
        y_pred = [1 if score >= thresh else 0 for score in max_scores]
        f1 = f1_score(y_true, y_pred, zero_division=0)
        print(f"Threshold {thresh:.2f} -> F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            
    print(f"\nBest Threshold: {best_thresh:.2f} with F1: {best_f1:.4f}")

if __name__ == "__main__":
    calibrate()
