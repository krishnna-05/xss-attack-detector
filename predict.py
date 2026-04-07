"""
XSS Attack Detection using Anomaly Detection
Script 4: Prediction on New Payloads (Fixed)
=============================================
Usage:
  1. Interactive:          python predict.py
  2. Single payload:       python predict.py --payload "<script>alert(1)</script>"
  3. Batch from txt file:  python predict.py --file payloads.txt
  4. Batch from CSV:       python predict.py --csv data.csv --column "payload"
"""

import pandas as pd
import numpy as np
import re
import argparse
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

def extract_features(text):
    text = str(text)
    f = {}
    f['length']             = len(text)
    f['num_spaces']         = text.count(' ')
    f['num_special_chars']  = len(re.findall(r'[^\w\s]', text))
    f['num_tags']           = len(re.findall(r'<[^>]+>', text))
    f['num_script_tags']    = len(re.findall(r'<script', text, re.I))
    f['has_script_tag']     = int(bool(re.search(r'<script', text, re.I)))
    ev = re.findall(r'\bon\w+\s*=', text, re.I)
    f['num_event_handlers'] = len(ev)
    f['has_event_handler']  = int(len(ev) > 0)
    f['has_alert']          = int(bool(re.search(r'\balert\s*\(', text, re.I)))
    f['has_eval']           = int(bool(re.search(r'\beval\s*\(', text, re.I)))
    f['has_document']       = int(bool(re.search(r'\bdocument\b', text, re.I)))
    f['has_window']         = int(bool(re.search(r'\bwindow\b', text, re.I)))
    f['has_cookie']         = int(bool(re.search(r'\bcookie\b', text, re.I)))
    f['has_location']       = int(bool(re.search(r'\blocation\b', text, re.I)))
    f['has_src']            = int(bool(re.search(r'\bsrc\s*=', text, re.I)))
    f['has_hex_encoding']   = int(bool(re.search(r'&#x[0-9a-f]+;', text, re.I)))
    f['has_decimal_enc']    = int(bool(re.search(r'&#\d+;', text)))
    f['has_url_encoding']   = int(bool(re.search(r'%[0-9a-f]{2}', text, re.I)))
    f['has_base64']         = int(bool(re.search(r'base64', text, re.I)))
    f['has_javascript_uri'] = int(bool(re.search(r'javascript\s*:', text, re.I)))
    f['has_vbscript']       = int(bool(re.search(r'vbscript\s*:', text, re.I)))
    f['num_open_paren']     = text.count('(')
    f['num_close_paren']    = text.count(')')
    f['num_single_quotes']  = text.count("'")
    f['num_double_quotes']  = text.count('"')
    f['num_semicolons']     = text.count(';')
    for kw in ['xss','iframe','svg','img','body','form','input','autofocus',
               'onfocus','onload','onerror','expression','fromcharcode','confirm','prompt']:
        f[f'has_{kw}'] = int(kw in text.lower())
    return f

def is_plain_text(text):
    """True if the input has no HTML or JS constructs — always benign."""
    has_html    = bool(re.search(r'<[^>]+>', text))
    has_js_call = bool(re.search(r'\w+\s*\(', text))
    has_special = bool(re.search(r'[<>{};=]', text))
    return not (has_html or has_js_call or has_special)

def rule_based_check(text, feats):
    """Hard rules for obvious XSS — override the ML model."""
    if feats['has_alert'] and feats['num_event_handlers'] > 0:
        return 1, "Hard rule: event handler + alert() detected"
    if feats['has_javascript_uri']:
        return 1, "Hard rule: javascript: URI scheme"
    if feats['has_vbscript']:
        return 1, "Hard rule: vbscript: URI scheme"
    if feats['has_eval'] and feats['has_script_tag']:
        return 1, "Hard rule: <script> + eval() detected"
    if feats['has_fromcharcode']:
        return 1, "Hard rule: String.fromCharCode() obfuscation"
    return None, None

def explain(feats, label):
    reasons = []
    if label == 1:
        if feats['has_alert']:           reasons.append("Contains alert() call")
        if feats['num_event_handlers']:  reasons.append(f"{feats['num_event_handlers']} event handler(s) (e.g. onmouseover, onfocus)")
        if feats['has_script_tag']:      reasons.append("Contains <script> tag")
        if feats['has_eval']:            reasons.append("Contains eval() — executes arbitrary JS")
        if feats['has_javascript_uri']:  reasons.append("javascript: URI scheme")
        if feats['has_vbscript']:        reasons.append("vbscript: URI scheme")
        if feats['has_cookie']:          reasons.append("Accesses document.cookie")
        if feats['has_base64']:          reasons.append("base64 encoding (possible obfuscation)")
        if feats['has_hex_encoding']:    reasons.append("Hex-encoded chars (filter evasion)")
        if feats['has_iframe']:          reasons.append("<iframe> tag — content injection vector")
        if feats['has_autofocus']:       reasons.append("autofocus — triggers without user interaction")
        if feats['has_fromcharcode']:    reasons.append("String.fromCharCode() obfuscation")
        if not reasons:                  reasons.append("Anomalous HTML/JS structure vs benign baseline")
    else:
        if feats['num_tags'] > 0:        reasons.append(f"Normal HTML structure ({feats['num_tags']} tags), no dangerous patterns")
        else:                            reasons.append("No HTML tags or JS constructs found")
        if not feats['num_event_handlers']: reasons.append("No event handlers present")
        if not feats['has_alert'] and not feats['has_eval']: reasons.append("No dangerous JS function calls")
    return reasons

def load_model():
    if not os.path.exists("outputs/processed_dataset.csv"):
        print("[ERROR] outputs/processed_dataset.csv not found. Run preprocess.py first!")
        exit(1)
    print("[INFO] Loading training data and fitting LOF model...")
    df = pd.read_csv("outputs/processed_dataset.csv")
    drop_cols = ['id', 'payload', 'label']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].values
    y = df['label'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_benign = X_scaled[y == 0]

    model = LocalOutlierFactor(n_neighbors=20, contamination=0.499, novelty=True)
    model.fit(X_benign)

    # Auto-find optimal threshold by maximising F1 on training data
    scores = model.score_samples(X_scaled)
    best_f1, best_thresh = 0, 0
    for pct in range(1, 99):
        t = np.percentile(scores, pct)
        preds = (scores < t).astype(int)
        f1 = f1_score(y, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    print(f"[INFO] Optimal threshold: {best_thresh:.4f}  (Training F1 = {best_f1:.4f})")
    print("[INFO] Model ready.\n")
    return model, scaler, feature_cols, best_thresh

def predict_one(payload, model, scaler, feature_cols, threshold):
    text = str(payload).strip()

    # 1. Plain text → always benign
    if is_plain_text(text):
        return 0, 98.0, None, [
            "Plain text — no HTML or JavaScript syntax present",
            "XSS attacks require HTML/JS constructs to execute"
        ]

    feats = extract_features(text)

    # 2. Hard rule check
    rule_label, rule_reason = rule_based_check(text, feats)
    if rule_label is not None:
        return rule_label, 99.0, None, [rule_reason] + explain(feats, rule_label)

    # 3. LOF model
    feat_vec    = np.array([[feats[c] for c in feature_cols]])
    feat_scaled = scaler.transform(feat_vec)
    score       = model.score_samples(feat_scaled)[0]
    label       = 1 if score < threshold else 0

    diff = abs(score - threshold)
    confidence = round(min(99.0, 50 + diff * 3), 1)

    return label, confidence, score, explain(feats, label)

def print_result(payload, label, confidence, score, reasons, index=None):
    verdict = "XSS ATTACK DETECTED" if label == 1 else "BENIGN"
    icon    = "🚨" if label == 1 else "✅"
    score_s = f"{score:.4f}" if score is not None else "N/A (rule-based)"
    print("─" * 65)
    if index: print(f"  Sample #{index}")
    print(f"  Payload    : {payload[:80]}{'...' if len(payload) > 80 else ''}")
    print(f"  Verdict    : {icon}  {verdict}")
    print(f"  Confidence : {confidence}%")
    print(f"  LOF Score  : {score_s}")
    print(f"  Reasons    :")
    for r in reasons:
        print(f"    • {r}")
    print("─" * 65)

def main():
    parser = argparse.ArgumentParser(description="XSS Payload Predictor")
    parser.add_argument('--payload', type=str)
    parser.add_argument('--file',    type=str)
    parser.add_argument('--csv',     type=str)
    parser.add_argument('--column',  type=str, default='payload')
    args = parser.parse_args()

    model, scaler, feature_cols, threshold = load_model()

    if args.payload:
        label, conf, score, reasons = predict_one(args.payload, model, scaler, feature_cols, threshold)
        print_result(args.payload, label, conf, score, reasons)

    elif args.file:
        if not os.path.exists(args.file):
            print(f"[ERROR] File not found: {args.file}"); return
        with open(args.file, 'r', encoding='utf-8') as f:
            payloads = [l.strip() for l in f if l.strip()]
        print(f"[INFO] Predicting {len(payloads)} payloads...\n")
        xss = 0
        for i, pl in enumerate(payloads, 1):
            label, conf, score, reasons = predict_one(pl, model, scaler, feature_cols, threshold)
            print_result(pl, label, conf, score, reasons, index=i)
            xss += label
        print(f"\n[SUMMARY] {xss}/{len(payloads)} flagged as XSS")

    elif args.csv:
        if not os.path.exists(args.csv):
            print(f"[ERROR] File not found: {args.csv}"); return
        df = pd.read_csv(args.csv)
        if args.column not in df.columns:
            print(f"[ERROR] Column '{args.column}' not found. Available: {df.columns.tolist()}"); return
        payloads = df[args.column].tolist()
        results, xss = [], 0
        for pl in payloads:
            label, conf, score, reasons = predict_one(pl, model, scaler, feature_cols, threshold)
            results.append({'payload': pl, 'verdict': 'XSS' if label else 'Benign',
                            'confidence_%': conf, 'lof_score': round(score, 4) if score else 'N/A'})
            xss += label
        out = "outputs/predictions.csv"
        pd.DataFrame(results).to_csv(out, index=False)
        print(f"[SUMMARY] {xss}/{len(payloads)} flagged as XSS  →  saved to {out}")

    else:
        print("=" * 65)
        print("  XSS Payload Predictor  |  type 'quit' to exit")
        print("=" * 65)
        print()
        while True:
            try:
                payload = input("Enter payload: ").strip()
                if payload.lower() in ('quit', 'exit', 'q'):
                    print("Goodbye!"); break
                if not payload:
                    continue
                label, conf, score, reasons = predict_one(payload, model, scaler, feature_cols, threshold)
                print_result(payload, label, conf, score, reasons)
                print()
            except KeyboardInterrupt:
                print("\nGoodbye!"); break

if __name__ == "__main__":
    main()