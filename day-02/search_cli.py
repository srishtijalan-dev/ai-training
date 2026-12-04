"""Mini semantic search engine (Task 4: interactive CLI).

Usage:  python search_cli.py
Type a question to see the Top 3 matches; type 'exit' to quit.
"""
import os

# Helps on networks that intercept HTTPS; ignored if the file does not exist.
_CA = "/etc/ssl/certs/ca-certificates.crt"
if os.path.exists(_CA):
    os.environ.setdefault("SSL_CERT_FILE", _CA)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _CA)

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

KNOWLEDGE_BASE = [
    "To reset your password, click 'Forgot Password' on the login page and follow the link sent to your email.",
    "Password reset links expire after 30 minutes, so request a new one if the link no longer works.",
    "You can update your billing address and payment method from the Billing section in Account Settings.",
    "If you were charged twice for the same subscription, contact support and we will refund the duplicate payment within 5-7 business days.",
    "Invoices for all past payments can be downloaded as PDF files from the Billing History page.",
    "To cancel your subscription, open the Billing section and click Cancel Plan; access continues until the end of the billing period.",
    "To delete your account permanently, go to Account Settings, choose Delete Account and confirm your password.",
    "You can change the email address linked to your account in Profile Settings after verifying the new address.",
    "If you cannot log in, check that Caps Lock is off and that you are using the email address you registered with.",
    "After five failed login attempts your account is locked for 15 minutes to protect it from unauthorized access.",
    "Enable two-factor authentication under Security Settings to add an extra layer of protection to your account.",
    "If you did not receive the verification email, check your spam folder or request a new code from the login screen.",
]
TOP_K = 3


def build_index(model):
    embeddings = model.encode(KNOWLEDGE_BASE, convert_to_numpy=True).astype("float32")
    print("Embedding matrix shape:", embeddings.shape)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    print("Total vectors stored:", index.ntotal)
    return index


def search(model, index, query, k=TOP_K):
    q = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    distances, indices = index.search(q, k)
    # For unit vectors: cosine similarity = 1 - (squared L2 distance) / 2
    return [(rank, float(1 - d / 2), KNOWLEDGE_BASE[i])
            for rank, (d, i) in enumerate(zip(distances[0], indices[0]), start=1) if i != -1]


def main():
    print("Loading model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = build_index(model)
    print("\nSemantic search ready. Type 'exit' to quit.")

    while True:
        try:
            query = input("\nEnter your query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if query.lower() == "exit":
            print("Goodbye!")
            break
        if not query:
            print("Please type a question.")
            continue

        print(f"\n{'Rank':<5} | {'Score':<7} | Matched Sentence")
        print("-" * 100)
        for rank, score, sentence in search(model, index, query):
            print(f"{rank:<5} | {score:<7.4f} | {sentence}")


if __name__ == "__main__":
    main()
