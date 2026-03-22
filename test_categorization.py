"""Test categorization and write detailed results to file."""
import sys
from threat_profiler import ThreatProfiler

# Redirect stderr to suppress model loading warnings
import io
old_stderr = sys.stderr
sys.stderr = io.StringIO()

p = ThreatProfiler()
p.load_data()
p.compute_embeddings()

sys.stderr = old_stderr

tests = [
    ("ransomware attack encrypted all files demanding bitcoin payment", "Ransomware"),
    ("phishing email asking users to verify their credentials", "Phishing"),
    ("SQL injection attack using UNION SELECT to dump the database", "SQL Injection"),
    ("CVE-2021-44228 Log4Shell zero-day exploit", "Zero-Day Exploit"),
    ("DDoS botnet flooding target servers with traffic", "Botnet"),
    ("malware trojan installed backdoor on system", "Malware"),
    ("attacker exfiltrating sensitive data to external server", "Data Exfiltration"),
    ("credential theft using keylogger to capture passwords", "Credential Access"),
]

results = []
correct = 0
for text, expected in tests:
    matches = p.search_threat(text, top_k=5, threshold=0.75)
    profile = p.generate_profile(matches, user_text=text)
    got = profile.get("category", "N/A")
    ok = "OK" if (expected.lower() in got.lower() or got.lower() in expected.lower()) else "MISS"
    if ok == "OK":
        correct += 1
    
    top_techs = ""
    if matches:
        top = max(matches, key=lambda x: x["score"])
        top_techs = str(top["techniques"])
    
    results.append(f"[{ok}] {text}")
    results.append(f"    Expected: {expected} | Got: {got}")
    if ok == "MISS":
        results.append(f"    Top Techniques: {top_techs}")
    results.append("")

results.append(f"Accuracy: {correct}/{len(tests)} ({correct/len(tests)*100:.0f}%)")

with open("cat_test_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(results))

print(f"Done. Results in cat_test_output.txt. Accuracy: {correct}/{len(tests)}")
