import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
import os
import torch

# Files
INPUT_FILE = r"e:\Cyber_Threat(abstract)\tweets_final.csv"
OUTPUT_PATH = r"e:\Cyber_Threat(abstract)\fine_tuned_model"
BASE_MODEL = 'all-MiniLM-L6-v2'

def train():
    print(f"Loading data from {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Filter relevant columns and drop NaNs
    print(f"Initial raw samples: {len(df)}")
    df = df[['text', 'annotation']].dropna()
    print(f"Samples after removing empty rows: {len(df)}")

    # Define a concept anchor
    ANCHOR_TEXT = "This is a severe cyber security threat."
    
    label_map = {'threat': 1.0} 
    
    # Prepare all examples first
    all_examples = []
    print("Preparing training examples (Pairwise Approach)...")
    for index, row in df.iterrows():
        text = str(row['text'])
        label_str = str(row['annotation']).lower()
        score = 1.0 if label_str == 'threat' else 0.1
        all_examples.append(InputExample(texts=[text, ANCHOR_TEXT], label=score))

    # Split into Train (80%) and Validation (20%)
    train_examples, val_examples = train_test_split(all_examples, test_size=0.2, random_state=42)

    # Create DataLoaders
    print(f"Training samples: {len(train_examples)}")
    print(f"Validation samples: {len(val_examples)}")
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=32)
    
    # Create Evaluator for Early Stopping / Best Model
    val_sentences1 = [ex.texts[0] for ex in val_examples]
    val_sentences2 = [ex.texts[1] for ex in val_examples]
    val_scores = [ex.label for ex in val_examples]
    
    evaluator = EmbeddingSimilarityEvaluator(val_sentences1, val_sentences2, val_scores)

    # Load Base Model
    print(f"Loading base model: {BASE_MODEL}...")
    model = SentenceTransformer(BASE_MODEL)

    # Define Loss
    train_loss = losses.CosineSimilarityLoss(model=model)

    # Train with Early Stopping (Save Best Model)
    print("Starting training (5 Epochs with Evaluation)...")
    num_epochs = 5
    
    # Evaluate once per epoch
    steps_per_epoch = len(train_dataloader)
    print(f"Evaluation steps: {steps_per_epoch} (Once per epoch)")
    
    model.fit(train_objectives=[(train_dataloader, train_loss)],
              evaluator=evaluator,
              epochs=num_epochs,
              evaluation_steps=steps_per_epoch, 
              save_best_model=True,
              output_path=OUTPUT_PATH,
              show_progress_bar=True)

    print(f"Training complete. Best model saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    train()
