import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
import pandas as pd
import os
import random

# Force strict determinism
random.seed(42)
torch.manual_seed(42)

# Configuration
# Point to the existing checkpoint, NOT the base model
EXISTING_MODEL_PATH = r"e:\Cyber_Threat(abstract)\bert_classifier_results\checkpoint-2137"
HARD_NEGATIVES_FILE = r"e:\Cyber_Threat(abstract)\hard_negatives.csv"
OUTPUT_DIR = r"e:\Cyber_Threat(abstract)\bert_classifier_results\checkpoint-refined"

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def retrain_hard_negatives():
    print(f"Loading existing fine-tuned model from {EXISTING_MODEL_PATH}...")
    
    # Load Model & Tokenizer
    model = BertForSequenceClassification.from_pretrained(EXISTING_MODEL_PATH)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Load Data
    print(f"Loading hard negatives from {HARD_NEGATIVES_FILE}...")
    df = pd.read_csv(HARD_NEGATIVES_FILE)
    
    # We duplicate the small dataset to make an "epoch" meaningful
    # This ensures the model sees these examples multiple times in one pass
    df = pd.concat([df]*5, ignore_index=True)
    
    dataset = TextDataset(df['text'].tolist(), df['label'].tolist(), tokenizer)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Training Setup
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model.to(device)
    model.train()
    
    # Use a small learning rate to avoid "Catastrophic Forgetting" of previous knowledge
    optimizer = AdamW(model.parameters(), lr=2e-5)
    
    print("\nStarting Refinement Training (5 Epochs)...")
    for epoch in range(5):
        total_loss = 0
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            optimizer.step()
            
        print(f"Epoch {epoch+1}/5 - Loss: {total_loss/len(loader):.4f}")
        
    print(f"\nSaving Refined Model to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done! logic learned: 'No Ransomware' should be Safe.")

if __name__ == "__main__":
    retrain_hard_negatives()
