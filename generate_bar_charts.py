import matplotlib.pyplot as plt
import os

# Output directory
OUTPUT_DIR = r"e:\Cyber_Threat(abstract)\app\static\charts\performance"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Metrics from unified_evaluation_075.txt (Twitter dataset)
metrics = {
    'Accuracy':  {'BERT': 90.17, 'SBERT': 82.53, 'filename': 'accuracy_comparison.png'},
    'F1-Score':  {'BERT': 89.09, 'SBERT': 79.07, 'filename': 'f1_score_comparison.png'},
    'Precision': {'BERT': 94.43, 'SBERT': 91.98, 'filename': 'precision_comparison.png'},
    'Recall':    {'BERT': 84.31, 'SBERT': 69.34, 'filename': 'recall_comparison.png'},
}

# Styling
plt.style.use('dark_background')
colors = ['#ffc107', '#0dcaf0'] # BERT: Warning/Gold, SBERT: Info/Cyan

for title, data in metrics.items():
    fig, ax = plt.subplots(figsize=(5, 6))
    
    # Background color matches bootstrap bg-dark
    fig.patch.set_facecolor('#212529')
    ax.set_facecolor('#212529')
    
    models = ['BERT', 'SBERT']
    scores = [data['BERT'], data['SBERT']]
    
    bars = ax.bar(models, scores, color=colors, width=0.5)
    
    # Styling axes
    ax.set_ylim(0, 100)
    ax.set_ylabel('Score (%)', color='lightgray')
    ax.set_title(f'Model Comparison: {title}', color='white', pad=15)
    ax.tick_params(colors='lightgray')
    
    # Title & Spines
    for spine in ax.spines.values():
        spine.set_color('#495057')
        
    ax.grid(axis='y', linestyle='--', alpha=0.3, color='gray')
    
    # Add text labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom',
                    color='white', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, data['filename'])
    plt.savefig(output_path, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()

print("Successfully generated all performance bar charts.")
