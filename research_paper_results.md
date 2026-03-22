# IV. RESULTS AND DISCUSSIONS

**Performance Evaluation of the Proposed Cyber Threat Detection System**

The performance of the proposed hybrid cyber threat detection framework was evaluated using a held-out test dataset of curated security discussions from Reddit. The evaluation focuses on dataset distribution analysis, standard classification metrics (Accuracy, Precision, Recall, F1-Score), confusion matrix interpretation, and ROC–AUC analysis to provide a comprehensive understanding of the system’s effectiveness in identifying, categorizing, and profiling emerging cyber threats.

### A. Test Dataset Distribution
The test dataset comprises 300 curated text samples retrieved from cybersecurity-focused subreddits (e.g., r/cybersecurity, r/malware). The dataset is balanced, containing 150 instances labeled as "Threat" (indicating potential security incidents, vulnerabilities, or attacks) and 150 instances labeled as "Safe" (indicating general discussion, tutorials, or non-malicious inquiries). This balanced distribution ensures that the evaluation metrics are not skewed by class imbalance, providing a fair assessment of the model's ability to distinguish between genuine threats and benign technical chatter. Evaluating the system on this diverse, real-world social media data is essential to assess its robustness in handling informal language, jargon, and noisy text typical of threat intelligence sources.

### B. Classification Performance
The proposed system demonstrates high efficacy in threat detection across diverse datasets. On the primary Twitter validation set, the BERT-based classifier achieved an overall accuracy of **90.17%** (F1-Score: **89.09%**), which serves as an exceptionally solid baseline for binary classification. The SBERT (Semantic) model, which is mathematically constrained to perform deep semantic profiling against the 3,469-item TRAM database rather than simple binary categorization, achieved an accuracy of **82.53%** with a formidable precision of **91.98%**. 

When evaluated on the highly structured, cybersecurity-specific Reddit dataset, the semantic strengths of SBERT became overwhelmingly apparent. SBERT achieved an exceptional accuracy of **98.33%**, with a **Recall of 96.67%** and a flawless **Precision of 100.00%** (F1-score: **98.31%**). This high recall is the most critical metric for cybersecurity applications, indicating that the system successfully identifies the vast majority of actual threats, minimizing "False Negatives" (missed attacks). In the context of cyber defense, missing a threat is significantly more costly than a false alarm. These metrics validate the SBERT model's superiority for deep semantic profiling and threat categorization.

### C. Confusion Matrix
The confusion matrix analysis highlights the system’s cautious prediction strategy. The matrix reveals that the False Negative rate (threats misclassified as safe) is minimal, aligning with the high recall score. The majority of misclassifications occurred in ambiguous contexts (e.g., "Malware scan detected nothing"), which were subsequently addressed through a logic-based verification layer. The strong diagonal density in the confusion matrix confirms that the system effectively separates clear threats from safe discussions, with error cases being largely edge cases involving complex negations or sarcastic language.

### D. ROC–AUC Analysis
The Receiver Operating Characteristic (ROC) curve analysis provides insight into the model's discriminative power across different decision thresholds. When evaluated on the complete Twitter dataset context, both models demonstrated exceptional discriminative capabilities. The BERT classifier achieved a remarkable **Area Under the Curve (AUC) of 0.9544**, while the SBERT profiling model achieved a highly robust **AUC of 0.9313**. These scores approach the theoretical maximum, indicating an excellent True Positive Rate (Sensitivity) even at extremely low False Positive Rates. This confirms that the system is highly reliable at distinguishing threat indicators from benign chatter across a wide variety of confidence thresholds.

### G. Model Training Configuration
The BERT classifier was fine-tuned using the **HuggingFace Transformers** framework with the **AdamW** optimizer. To accommodate memory constraints on the training hardware, a **training batch size of 8** and an **evaluation batch size of 16** were employed. The model was trained for **1 epoch**, which was empirically determined to be sufficient for learning the threat patterns without overfitting, given the pre-trained nature of the model. A standardized maximum sequence length of 128 tokens was used for all inputs. The training process leveraged a **GPU-enabled environment** to accelerate the fine-tuning and inference stages.

### E. Discussion
Overall, the experimental results demonstrate that integrating **SBERT (Sentence-BERT)** for semantic profiling with a **BERT-based** initial classifier yields a highly effective pipeline for threat intelligence mining. The model successfully captures the contextual meaning of cyber threats—recognizing that "Cobalt Strike" relates to "Command and Control" even without explicit keyword overlap—enabling accurate mapping to the MITRE ATT&CK framework. While the system exhibited minor challenges with complex grammatical negations, the integration of a rule-based logic layer successfully mitigated these edge cases. The results validate the system's readiness for deployment as an automated OSINT (Open Source Intelligence) analysis tool.

---

# CONCLUSION

This paper proposed an automated and intelligent cyber threat detection and profiling system that leverages advanced Natural Language Processing (NLP) techniques to mine actionable intelligence from unstructured social media data (Twitter and Reddit). The system addresses the challenge of information overload in cybersecurity by automating the identification and categorization of threats using a hybrid **BERT** and **SBERT** architecture.

The **BERT** model serves as an efficient binary filter, accurately distinguishing between threat-related and benign content, while the **SBERT** model provides deep semantic analysis to map detected threats to specific **MITRE ATT&CK** techniques and tactics. This semantic approach enables the system to identify obfuscated or novel threats that keyword-based systems would miss. Experimental evaluation on real-world datasets demonstrates that the proposed framework achieves high accuracy (**>90%**) and exceptional recall, ensuring reliable threat detection. By integrating logic-based negation handling and Named Entity Recognition (NER), the system further enhances precision by filtering out false positives and extracting critical indicators like CVEs and Threat Actors. Overall, this framework offers a scalable, automated solution for modern Threat Intelligence Platforms (TIPs), with future scope for real-time streaming analysis and integration with SIEM (Security Information and Event Management) systems for proactive defense.

---

### Figure Label
**Fig. 3: ROC-AUC Curve for Cyber Threat Detection on Twitter Dataset.** The BERT classifier (AUC=0.9544) and the SBERT semantic profiling model (AUC=0.9313) both demonstrate exceptional true positive rates, confirming the framework's overarching effectiveness in confidently identifying cyber threats across variable thresholds.
