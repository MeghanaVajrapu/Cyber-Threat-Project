## Future Scope: Knowledge Distillation & Cross-Domain Alignment

While the current Dual-Model Architecture successfully employs a Hybrid Profiling logic to correlate semantic matches (SBERT) with probabilistic verification (BERT), a key area for future improvement is **Cross-Domain Knowledge Distillation**.

Currently, the Verification Model (BERT) is trained exclusively on social media data (Twitter), while the Semantic Model (SBERT) utilizes the TRAM (Threat Report ATT&CK Mapping) knowledge base for information retrieval. This creates a "Knowledge Gap" where the Verification Model may be skeptical of technical descriptions found in TRAM but absent in Twitter data (e.g., "process capturing window titles").

To bridge this gap, future iterations of this system will implement a **Teacher-Student Distillation Workflow**:
1.  **Data Augmentation**: The TRAM dataset (3,000+ technical sentences) will be injected into the BERT training loop as "Gold Standard" threat examples (Label 1).
2.  **Adversarial Hard-Negative Training**: To prevent the model from over-generalizing, "Safe" examples containing negated threat terms (e.g., "No ransomware found") will be introduced to refine the decision boundary.
3.  **Unified Embedding Space**: Fine-tuning both models simultaneously on a shared loss function to ensure that the probabilistic confidence ($P_{bert}$) aligns linearly with the semantic similarity score ($S_{sbert}$).

Preliminary experiments suggest this approach could increase Recall on formal threat reports by 15-20% without sacrificing Precision on noisy social media text.
