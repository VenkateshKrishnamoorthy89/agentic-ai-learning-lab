\
from __future__ import annotations

import random
from datetime import datetime, timedelta
import pandas as pd

PLATFORMS = ["Google Play", "App Store"]
VERSIONS = ["2.1.3", "2.2.0", "2.2.4", "3.0.1", "3.1.0"]
NAMES = ["Asha", "Liam", "Noah", "Emma", "Sophia", "Arjun", "Maya", "Olivia", "Ethan", "Zara"]

REVIEWS = [
    # Bugs
    ("Bug", 1, "App crashes when I tap 'Sync Now' on the home screen. Happens every time after the 3.1.0 update."),
    ("Bug", 2, "Can't login since update — it keeps saying 'unknown error'. Please fix ASAP."),
    ("Bug", 1, "Data sync not working on Wi‑Fi. It shows spinning and never completes."),
    # Feature
    ("Feature Request", 4, "Please add dark mode. It's hard to use at night."),
    ("Feature Request", 3, "Would love to see a calendar integration with Google Calendar."),
    ("Feature Request", 4, "Missing an export to PDF/CSV option for my tasks."),
    # Praise
    ("Praise", 5, "Amazing app! Keeps me productive every day."),
    ("Praise", 5, "Love the new reminders feature. Works perfectly."),
    # Complaint
    ("Complaint", 2, "Too expensive for what it offers. Subscription pricing is high."),
    ("Complaint", 2, "App is slow when opening large lists. Feels laggy."),
    # Spam
    ("Spam", 1, "🔥🔥 Buy followers now!!! http://spam.example.com 🔥🔥"),
    ("Spam", 1, "asdfghjklqwerty!!!!!!!"),
]

EMAILS = [
    # Bugs
    ("App Crash Report", "Hi team,\n\nThe app crashes on startup on my iPhone 13 (iOS 17.2). Steps:\nStep 1: Open the app\nStep 2: Tap Tasks\nStep 3: App closes immediately\n\nApp version: 3.1.0\n\nThanks", "user1@example.com", "High"),
    ("Login Issue", "Hello,\n\nAfter updating to 3.1.0 on Pixel 7 (Android 14), I cannot login. It says 'Auth failed'. Tried reinstall.\n\nRegards", "user2@example.com", ""),
    ("Data Loss Problem", "I lost my entire task list after enabling sync. Device: Samsung S23, Android 14. Please help!", "user3@example.com", "High"),
    # Feature
    ("Feature Request: Dark Mode", "Could you add dark mode? Many apps have it and it reduces eye strain.", "user4@example.com", "Low"),
    ("Suggestion for Improvement", "Please add the ability to share a task list with family members.", "user5@example.com", ""),
    # Complaint
    ("Billing Complaint", "I was charged twice this month. Support hasn't replied for 3 days.", "user6@example.com", "Medium"),
    # Praise
    ("Thanks!", "Just wanted to say the latest update is fantastic. Great work!", "user7@example.com", "Low"),
    # Spam
    ("Win a prize", "CLICK HERE to win free money!!! www.scam.example", "spammy@example.com", ""),
]

def make_app_store_reviews(n: int = 16) -> pd.DataFrame:
    rows = []
    for i in range(n):
        cat, rating, text = random.choice(REVIEWS)
        rows.append(
            {
                "review_id": f"R{i+1:03d}",
                "platform": random.choice(PLATFORMS),
                "rating": rating,
                "review_text": text,
                "user_name": random.choice(NAMES),
                "date": (datetime.now() - timedelta(days=random.randint(0, 14))).date().isoformat(),
                "app_version": random.choice(VERSIONS),
            }
        )
    return pd.DataFrame(rows)

def make_support_emails(n: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(n):
        subject, body, sender, priority = random.choice(EMAILS)
        ts = datetime.now() - timedelta(hours=random.randint(1, 240))
        rows.append(
            {
                "email_id": f"E{i+1:03d}",
                "subject": subject,
                "body": body,
                "sender_email": sender,
                "timestamp": ts.isoformat(timespec="minutes"),
                "priority": priority,
            }
        )
    return pd.DataFrame(rows)

def make_expected(app_df: pd.DataFrame, email_df: pd.DataFrame) -> pd.DataFrame:
    # For demo, derive "expected" from simple heuristics.
    records = []
    def expected_from_text(source_id: str, source_type: str, text: str) -> None:
        t = text.lower()
        if "http" in t or "www" in t or "asdf" in t:
            cat = "Spam"
            pr = "Low"
            tech = ""
            title = "Spam / irrelevant submission"
        elif "crash" in t or "can't login" in t or "cannot login" in t or "data sync" in t or "data loss" in t or "lost" in t:
            cat = "Bug"
            pr = "Critical" if ("data loss" in t or "lost" in t) else "High"
            tech = "Include device/OS and reproduction steps if present."
            title = "Fix crash/login/sync issue"
        elif "please add" in t or "feature request" in t or "would love" in t or "missing" in t:
            cat = "Feature Request"
            pr = "Medium"
            tech = "Summarize requested feature and acceptance criteria."
            title = "Implement requested feature"
        elif "love" in t or "amazing" in t or "great work" in t or "fantastic" in t:
            cat = "Praise"
            pr = "Low"
            tech = ""
            title = "Positive feedback"
        else:
            cat = "Complaint"
            pr = "Medium"
            tech = ""
            title = "User complaint"

        records.append(
            {
                "source_id": source_id,
                "source_type": source_type,
                "category": cat,
                "priority": pr,
                "technical_details": tech,
                "suggested_title": title,
            }
        )

    for _, r in app_df.iterrows():
        expected_from_text(r["review_id"], "app_store_review", r["review_text"])
    for _, r in email_df.iterrows():
        expected_from_text(r["email_id"], "support_email", f"{r['subject']}\n{r['body']}")

    return pd.DataFrame(records)

if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--n_reviews", type=int, default=16)
    ap.add_argument("--n_emails", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    app_df = make_app_store_reviews(args.n_reviews)
    email_df = make_support_emails(args.n_emails)
    exp_df = make_expected(app_df, email_df)

    app_df.to_csv(os.path.join(args.out_dir, "app_store_reviews.csv"), index=False)
    email_df.to_csv(os.path.join(args.out_dir, "support_emails.csv"), index=False)
    exp_df.to_csv(os.path.join(args.out_dir, "expected_classifications.csv"), index=False)

    print("Wrote:")
    print(" - app_store_reviews.csv")
    print(" - support_emails.csv")
    print(" - expected_classifications.csv")
