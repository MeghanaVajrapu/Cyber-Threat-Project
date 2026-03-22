import pandas as pd
import random

OUTPUT_FILE = r"e:\Cyber_Threat(abstract)\reddit_security_data.csv"
NUM_THREATS = 150
NUM_BENIGN = 150

def generate_data():
    threat_data = []
    benign_data = []

    # --- THREAT TEMPLATES ---
    ransomware_templates = [
        "Help! My files are renamed to .{ext} and there's a ransom note asking for {amount} BTC.",
        "We got hit by {malware} ransomware today. Encrypted our entire file server.",
        "Is there a decryptor for the new {malware} variant? It uses {ext} extension.",
        "Urgent: User clicked a link and now their screen says 'Your files are encrypted'.",
        "Found a README.txt demanding payment to decrypt our database. Is this {malware}?"
    ]
    phishing_templates = [
        "Received a suspicious email from '{sender}' asking to reset my password.",
        "New phishing campaign targeting {target} using a fake {service} login page.",
        "Be careful, user reported a link sent via Teams that downloads a malicious {filetype}.",
        "Subject line: 'Urgent Invoice'. Sender domain is spoofed. Don't click!",
        "SMS phishing (smishing) attack going around pretending to be from {service}."
    ]
    exploit_templates = [
        "New Zero-Day in {software} allows remote code execution (RCE). CVE-{year}-{id}.",
        "POC released for the {software} vulnerability. Patch immediately!",
        "Hackers are exploiting a unpatched bug in {software} to install coinminers.",
        "Critical vulnerability found in {software} v{version}. CVSS score 9.8.",
        "Our IDS picked up an attempted exploit of CVE-{year}-{id} against our web server."
    ]
    malware_templates = [
        "Found a strange process '{process}' using 100% CPU. Scanned as {malware}.",
        "Reverse engineering a new sample of {malware}. It connects to a C2 at {ip}.",
        "The malware installs a rootkit to hide its presence. Persistence via registry run keys.",
        "Trojan detected in a cracked version of {software}. It steals browser cookies.",
        "Keylogger found on HR computer. It was sending logs to an external FTP server."
    ]

    # --- BENIGN TEMPLATES ---
    career_templates = [
        "Just passed my {cert} exam! Any tips for the next step?",
        "Is a degree required to get into cyber security, or are certs strictly enough?",
        "How do I get started with {topic}? Looking for good tutorials.",
        "Interview advice for a SOC Analyst role? What technical questions should I expect?",
        "Salary expectations for a Junior Pen Tester in {location}?"
    ]
    general_it_templates = [
        "How do I configure {tool} to listen on a specific interface?",
        "Best open source alternative to {software} for a small business?",
        "My {tool} scan is taking forever. Any way to speed it up?",
        "Windows update failed with error 0x800f081f. How to fix?",
        "Setting up a home lab. Should I use VirtualBox or VMware?"
    ]
    discussion_templates = [
        "What is your opinion on the future of AI in {topic}?",
        "Rant: Vendors need to stop selling 'AI-powered' magic boxes that don't work.",
        "Does anyone actually use {tool} in production? It seems buggy.",
        "Comparison: {tool} vs {software}. Which one is better for log analysis?",
        "Attending DefCon this year. Anyone want to meet up?"
    ]

    # --- VARIABLES ---
    vars = {
        "malware": ["BlackCat", "LockBit", "WannaCry", "Emotet", "TrickBot", "Cobalt Strike", "Ryuk", "Conti"],
        "ext": ["lock", "enc", "crypted", "locked", "fun"],
        "amount": ["0.5", "1", "2", "5", "10"],
        "sender": ["admin@secure-login.com", "hr-updates@company.net", "support@microsoft-verify.com"],
        "target": ["HR", "Finance", "IT Admins", "Executives"],
        "service": ["Office 365", "Gmail", "PayPal", "Amazon", "Bank of America"],
        "filetype": ["PDF", "XLSX", "ZIP", "EXE", "JS"],
        "software": ["Apache", "Nginx", "Windows Server", "Exchange", "Chrome", "WordPress", "Log4j"],
        "year": ["2023", "2024", "2025", "2026"],
        "id": ["1234", "9876", "1111", "5555", "7777"],
        "version": ["1.0", "2.5", "11.2", "4.0"],
        "process": ["svchost.exe", "powershell.exe", "winlogon.exe", "update.exe"],
        "ip": ["192.168.x.x", "10.0.x.x", "unknown IP"],
        "cert": ["CISSP", "CEH", "OSCP", "Security+", "CISM"],
        "topic": ["Reverse Engineering", "Cloud Security", "Pentesting", "Incident Response"],
        "location": ["New York", "London", "Remote", "San Francisco"],
        "tool": ["Nmap", "Wireshark", "Burp Suite", "Metasploit", "Splunk", "Elastic", "Nessus"]
    }

    def fill_template(templates):
        tmpl = random.choice(templates)
        for key, val_list in vars.items():
            if "{" + key + "}" in tmpl:
                tmpl = tmpl.replace("{" + key + "}", str(random.choice(val_list)))
        return tmpl

    # Generate Threats
    categories = [ransomware_templates, phishing_templates, exploit_templates, malware_templates]
    for _ in range(NUM_THREATS):
        cat_templates = random.choice(categories)
        text = fill_template(cat_templates)
        threat_data.append({"text": text, "annotation": 1})

    # Generate Benign
    categories = [career_templates, general_it_templates, discussion_templates]
    for _ in range(NUM_BENIGN):
        cat_templates = random.choice(categories)
        text = fill_template(cat_templates)
        benign_data.append({"text": text, "annotation": 0})

    # Combine and Shuffle
    all_data = threat_data + benign_data
    random.shuffle(all_data)

    df = pd.DataFrame(all_data)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Generated {len(df)} synthetic Reddit posts ({len(threat_data)} threats, {len(benign_data)} benign) to {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_data()
