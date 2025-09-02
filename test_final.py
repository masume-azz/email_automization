
#### Read Emails --> Analyzing , Summarization and Classifying

import imaplib
import email
from html.parser import HTMLParser
from io import StringIO

from transformers import pipeline
import torch

from config import GM_USER, GM_PASS

# ---------- Step 0: HTML Cleaner ----------
class MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.strict = False
        self.convert_charrefs = True
        self.text = StringIO()

    def handle_data(self, d):
        self.text.write(d)

    def get_data(self):
        return self.text.getvalue()

def strip_tags(html):
    s = MLStripper()
    s.feed(html)
    return s.get_data()


# ---------- Step 1: Credentials ----------
def set_credentials(username, password):
    try:
        imap_connection = imaplib.IMAP4_SSL("imap.gmail.com", 993)
        imap_connection.login(username, password)
        imap_connection.logout()
        return True
    except Exception as e:
        print("Login failed:", e)
        return False


# ---------- Step 2: Fetch unread emails ----------
def fetch_unread_email_ids(username, password):
    imap_connection = imaplib.IMAP4_SSL("imap.gmail.com", 993)
    imap_connection.login(username, password)
    imap_connection.select("INBOX", readonly=True)
    status, data = imap_connection.search(None, "UNSEEN")
    email_ids = data[0].decode().split()
    imap_connection.close()
    return email_ids[::-1]  # newest first


# ---------- Step 3: Decode emails ----------
def decode_emails(email_ids, username, password):
    imap_connection = imaplib.IMAP4_SSL("imap.gmail.com", 993)
    imap_connection.login(username, password)
    imap_connection.select("INBOX", readonly=True)

    emails = []
    for email_id in email_ids:
        status, data = imap_connection.fetch(email_id, "(RFC822)")
        raw_email = data[0][1]
        msg = email.message_from_bytes(raw_email)

        email_subject = msg.get("subject", "")
        email_from = msg.get("from", "")
        message_id = msg.get("Message-ID", "")
        in_reply_to = msg.get("In-Reply-To", "")
        attachment_file_names = []
        email_content = ""

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_dispo = str(part.get("Content-Disposition"))

                if part.get_filename():
                    attachment_file_names.append(part.get_filename())

                if content_type == "text/plain" and "attachment" not in content_dispo:
                    email_content = part.get_payload(decode=True).decode("utf-8", errors="ignore")
                elif content_type == "text/html" and "attachment" not in content_dispo and not email_content:
                    html_content = part.get_payload(decode=True).decode("utf-8", errors="ignore")
                    email_content = strip_tags(html_content)
        else:
            email_content = msg.get_payload(decode=True).decode("utf-8", errors="ignore")

        emails.append({
            "MessageID": message_id,
            "From": email_from,
            "Subject": email_subject,
            "Content": email_content,
            "IsReply": bool(in_reply_to),
            "InReplyTo": in_reply_to,
            "Attachments": attachment_file_names
        })

    imap_connection.close()
    return emails


# ---------- Step 4: Load pipelines ----------
print("Device set to use", "cuda" if torch.cuda.is_available() else "cpu")

# Zero-shot classification for emails
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=0 if torch.cuda.is_available() else -1
)

# Summarization
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    device=0 if torch.cuda.is_available() else -1
)

# Candidate labels
labels = [
    "Announcements",
    "Meetings",
    "Reports",
    "Contracts and Legal",
    "Support and Clients",
    "Projects"
]


# ---------- Step 5: Process emails ----------
def process_email(email_dict):
    """
    Classify and summarize email text.
    Combines subject + content for better classification.
    """
    text = email_dict["Subject"] + " " + email_dict["Content"]

    # --- Classification ---
    classification = classifier(text, candidate_labels=labels, multi_label=True)
    best_label = classification["labels"][0]  # highest score

    # --- Summarization ---
    summary = summarizer(email_dict["Content"], max_length=60, min_length=15, do_sample=False)[0]['summary_text']

    # Add results to email dict
    email_dict["Label"] = best_label
    email_dict["Summary"] = summary
    return email_dict


# ---------- Step 6: Test  ----------
if __name__ == "__main__":

    USERNAME = GM_USER #google App user
    PASSWORD = GM_PASS #google App Password 

    if not set_credentials(USERNAME, PASSWORD):
        print("❌ Username or password incorrect")
    else:
        print("✅ Successful login")

        ids = fetch_unread_email_ids(USERNAME, PASSWORD)
        print(f"📩 Unread emails: {len(ids)}")

        if ids:
            emails = decode_emails(ids[:5], USERNAME, PASSWORD)
            for e in emails:
                processed = process_email(e)
                print("="*50)
                print("From:", processed["From"])
                print("Subject:", processed["Subject"])
                print("Content:", processed["Content"][:200], "...")
                print("Attachments:", processed["Attachments"])
                print("Is Reply:", processed["IsReply"])
                print("📌 Category:", processed["Label"])
                print("📝 Summary:", processed["Summary"])
