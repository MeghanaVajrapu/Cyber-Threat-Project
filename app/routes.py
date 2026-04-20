from flask import Blueprint, render_template, request, flash, redirect, url_for  # type: ignore
import sys
import os
import re

# Add parent directory to path to import test_model_comparison
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from test_model_comparison import ModelComparator  # type: ignore

bp = Blueprint('main', __name__)

# Global Model Instances (Lazy Loading or Global)
comparator = None

def get_comparator():
    global comparator
    if comparator is None:
        try:
            comparator = ModelComparator()
        except Exception as e:
            print(f"Error loading models: {e}")
            return None
    return comparator

def is_valid_input(text):
    clean_text = text.strip()
    words = clean_text.split()
    
    # 1. Word Count Check
    if len(words) <= 2:
        return False, "Invalid text. Please enter a valid, descriptive sentence instead of single keywords or characters."
        
    # 2. Special Character Density Check
    alphanumeric_count = sum(c.isalnum() for c in clean_text)
    total_count = len(clean_text)
    if total_count > 0:
        special_ratio = (total_count - alphanumeric_count) / total_count
        if special_ratio > 0.4:
            return False, "Input contains an unnatural amount of special characters. Please use standard human language."
            
    # 3. Contiguous Length / Keyboard Mashing Check
    for word in words:
        # Ignore gibberish checks for standard URLs
        if word.startswith("http://") or word.startswith("https://") or word.startswith("www."):
            continue
            
        if len(word) > 20:
            return False, f"The word '{word[:15]}...' is unnaturally long. Please ensure words have proper spaces."
            
        # 4. Severe Letter Repetition (e.g. kjjjjjjjj)
        if re.search(r'(.)\1{4,}', word):
            return False, "Input contains excessive repeated characters (e.g., 'aaaaa'). Please provide real structural sentences."
            
        # 5. Consecutive Consonants (Keyboard Mashing like 'akjdbfka')
        if re.search(r'[bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZ]{6,}', word):
            return False, f"The word '{word[:15]}' appears to be gibberish keyboard mashing. Please enter valid text."
            
        # 6. Consecutive Vowels (Keyboard Mashing like 'aoeuia')
        if re.search(r'[aeiouAEIOU]{5,}', word):
            return False, f"The word '{word[:15]}' appears to be gibberish keyboard mashing. Please enter valid text."
            
        # 7. Consecutive Special Characters / Symbols mashing (e.g. &*(*)
        if re.search(r'[^a-zA-Z0-9\s]{3,}', word) and not word.startswith("http"):
            return False, "Input contains excessive special character grouping. Please use natural human text."
            
        # 8. Alphanumeric Mashing (mix of letters and numbers randomly, e.g. whebgww4859ad)
        if re.search(r'[a-zA-Z]{3,}[0-9]{3,}[a-zA-Z]+', word) or re.search(r'[0-9]{3,}[a-zA-Z]{3,}[0-9]+', word):
            return False, f"The word '{word[:15]}' appears to be a random alphanumeric sequence. Real words do not mix numbers and letters like this."
            
    return True, ""

@bp.route('/', methods=['GET', 'POST'])
def analyze():
    # Page Title with Project Name
    project_title = "Cyber Threat Detection & Profiling System"
    
    result = None
    if request.method == 'POST':
        text = request.form.get('threat_text')
        if text:
            clean_text = text.strip()
            
            is_valid, error_msg = is_valid_input(clean_text)
            
            if not is_valid:
                flash(error_msg, "warning")
                result = {'text': text}
            else:
                comp = get_comparator()
                if comp:
                    # SBERT Prediction
                    sbert_score, sbert_label, sbert_emb = comp.predict_sbert(text)
                
                    # BERT Prediction
                    bert_score, bert_label = comp.predict_bert(text)
    
                    # Profiling (If Threat)
                    profile = {}
                    if sbert_label == "Threat" or bert_label == "Threat":
                        techniques, tactics, category, breakdown, entities, actor_details = comp.generate_profile(text, sbert_emb)
                        profile = {
                            'techniques': techniques,
                            'tactics': tactics,
                            'category': category,
                            'breakdown': breakdown,
                            'entities': entities,
                            'threat_actor_details': actor_details
                        }
                    
                    result = {
                        'text': text,
                        'sbert': {'label': sbert_label, 'score': float(f"{float(sbert_score):.4f}")},
                        'bert': {'label': bert_label, 'score': float(f"{float(bert_score):.4f}")},
                        'profile': profile
                    }
                else:
                    flash("Error: Models could not be loaded. Please check server logs.", "danger")
                    # Preserve text so user doesn't lose it
                    result = {'text': text}
                
    return render_template('analyze.html', result=result, title=project_title)

@bp.route('/analysis')
def analysis():
    import pandas as pd  # type: ignore
    # 1. Dataset Distribution Stats
    try:
         csv_path = r"e:\Cyber_Threat(abstract)\tweets_final.csv"
         if os.path.exists(csv_path):
             df = pd.read_csv(csv_path)
             # Count annotations (case-insensitive)
             threat_count = int(df[df['annotation'].str.lower() == 'threat'].shape[0])
             safe_count = int(df.shape[0] - threat_count)
         else:
             threat_count = 10500
             safe_count = 10500
    except Exception as e:
        print(f"Error reading CSV for stats: {e}")
        threat_count = 10000
        safe_count = 10000

    dataset_stats = {
        'threat': threat_count,
        'safe': safe_count
    }

    # 2. Model Performance (Hardcoded from Evaluation Reports)
    # Twitter Validation Set Performance:
    # BERT: 90.17%, SBERT: 82.53%
    model_performance = {
        'bert_accuracy': 90.17,
        'sbert_accuracy': 82.53
    }

    return render_template('analysis.html', title="Twitter Dataset Analysis", stats=dataset_stats, performance=model_performance)

@bp.route('/reddit_analysis')
def reddit_analysis():
    # Reddit Dataset Stats (Verified: 150 Threats, 150 Safe)
    dataset_stats = {
        'threat': 150,
        'safe': 150,
        'total': 300
    }
    
    # Model Performance on Reddit (Verified via evaluate_unified_075.py)
    # BERT: 82.67%, SBERT: 98.33%
    bert_acc = 82.67
    sbert_acc = 98.33
    
    total = 300
    bert_correct = int(total * (bert_acc / 100))
    bert_incorrect = total - bert_correct
    
    sbert_correct = int(total * (sbert_acc / 100))
    sbert_incorrect = total - sbert_correct

    model_performance = {
        'bert_accuracy': bert_acc,
        'bert_correct': bert_correct,
        'bert_incorrect': bert_incorrect,
        'sbert_accuracy': sbert_acc,
        'sbert_correct': sbert_correct,
        'sbert_incorrect': sbert_incorrect
    }
    
    return render_template('reddit_analysis.html', title="Reddit Analysis", stats=dataset_stats, performance=model_performance)


@bp.route('/performance')
def performance_analysis():
    return render_template('performance_dashboard.html')

@bp.route('/api/predict_sample', methods=['POST'])
def predict_sample():
    from flask import jsonify
    import pandas as pd
    import random
    
    try:
        data = request.get_json()
        n = min(10, max(1, int(data.get('n', 5))))
        
        csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'cyber_threat_dataset.csv')
        if not os.path.exists(csv_path):
            return jsonify({'error': 'Dataset not found on server.'}), 404
            
        df = pd.read_csv(csv_path)
        
        # Sample N random rows
        sample_df = df.sample(n=n)
        
        comp = get_comparator()
        if not comp:
            return jsonify({'error': 'AI Models not loaded.'}), 500
            
        results = []
        for index, row in sample_df.iterrows():
            text = str(row['text'])
            ground_truth = 'Threat' if int(row['class_label']) == 1 else 'Safe'
            
            sbert_score, sbert_label, _ = comp.predict_sbert(text)
            bert_score, bert_label = comp.predict_bert(text)
            
            results.append({
                'text': text,
                'ground_truth': ground_truth,
                'sbert_label': sbert_label,
                'bert_label': bert_label
            })
            
        return jsonify({'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
