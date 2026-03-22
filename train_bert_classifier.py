import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
from datasets import Dataset

# Configuration
DATA_PATH = r"e:\Cyber_Threat(abstract)\tweets_final.csv"
MODEL_NAME = "bert-base-uncased"
OUTPUT_DIR = r"e:\Cyber_Threat(abstract)\bert_classifier_results"

def load_and_prepare_data():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Map 'threat' to 1, everything else to 0
    df['label'] = df['annotation'].apply(lambda x: 1 if str(x).lower() == 'threat' else 0)
    
    # Rename for HF Trainer
    df = df.rename(columns={'text': 'text', 'label': 'label'})
    df = df[['text', 'label']]
    
    # Split
    train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    # Convert to HF Dataset
    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)
    
    return train_dataset, eval_dataset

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

def main():
    # 1. Prepare Data
    train_dataset, eval_dataset = load_and_prepare_data()
    
    # 2. Tokenize
    print(f"Loading Tokenizer ({MODEL_NAME})...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
    
    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_eval = eval_dataset.map(tokenize_function, batched=True)
    
    # 3. Load Model
    print(f"Loading Model ({MODEL_NAME})...")
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,              # Increased to 5 (Early Stopping will likely cut this short)
        per_device_train_batch_size=8,   # Keep small for laptop memory
        per_device_eval_batch_size=16,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir=f'{OUTPUT_DIR}/logs',
        logging_steps=10,
        eval_strategy="epoch",     # Evaluate every epoch (Required for Early Stopping)
        save_strategy="epoch",           # Save every epoch (Required for load_best_model_at_end)
        load_best_model_at_end=True,     # Keep the best model at the end
        metric_for_best_model="f1",      # Optimize for F1 Score (better for imbalanced/security data)
        overwrite_output_dir=False,       # Do NOT overwrite, so we can resume
    )
    
    # Check for existing checkpoints
    import os
    last_checkpoint = None
    if os.path.isdir(OUTPUT_DIR):
        all_checkpoints = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint-")]
        checkpoints = []
        for cp in all_checkpoints:
             try:
                 int(cp.split("-")[1])
                 checkpoints.append(cp)
             except (ValueError, IndexError):
                 continue

        if checkpoints:
            # Sort by number to get the latest
            checkpoints.sort(key=lambda x: int(x.split("-")[1]))
            last_checkpoint = os.path.join(OUTPUT_DIR, checkpoints[-1])
            print(f"Found existing checkpoint: {last_checkpoint}. Resuming training...")

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] # Stop if no improvement for 2 epochs
    )
    
    # 6. Train
    print("Starting Training (Max 5 Epochs, usually stops early)...")
    if last_checkpoint:
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        trainer.train()
    
    # 7. Evaluate
    print("Evaluating Best Model...")
    metrics = trainer.evaluate()
    
    print("\n" + "="*30)
    print("BERT CLASSIFIER RESULTS (Detailed)")
    print("="*30)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    # Save metrics to file
    with open("bert_metrics_output.txt", "w") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")
    print("="*30)
    print("Metrics saved to bert_metrics_output.txt")

if __name__ == "__main__":
    main()
