"""
Generates a synthetic but realistic labeled dataset of phishing and
legitimate emails for training/testing the classifier.

In a real project you would replace this with a public dataset such as:
- Nazario Phishing Corpus
- Enron Email Dataset (legitimate)
- Kaggle "Phishing Email Detection" datasets
The feature extraction and modeling code in this project works the same
way regardless of where the raw (text, label) pairs come from.
"""

import random
import pandas as pd

random.seed(42)

# ---------------------------------------------------------------------
# Building blocks used to synthesize realistic email bodies
# ---------------------------------------------------------------------

PHISHING_SUBJECTS = [
    "Urgent: Your account has been suspended",
    "Action Required: Verify your account now",
    "Security Alert: Unusual sign-in activity detected",
    "Your payment could not be processed",
    "You have won a prize! Claim now",
    "Final notice: Your account will be closed",
    "Confirm your identity to avoid suspension",
    "Your package could not be delivered",
    "Update your billing information immediately",
    "Unauthorized login attempt - verify now",
    "Your subscription has expired, renew today",
    "Tax refund pending - claim your money",
]

PHISHING_BODIES = [
    "Dear customer, we detected unusual activity on your account. "
    "Click here {url} to verify your identity immediately or your account will be suspended within 24 hours.",
    "Your account has been limited. To restore full access please confirm your details at {url} right now.",
    "Congratulations! You have been selected to receive a reward. "
    "Claim your prize before it expires by visiting {url} and entering your login credentials.",
    "We were unable to process your last payment. Update your billing information urgently at {url} "
    "to avoid service interruption.",
    "This is an urgent security notice. Someone tried to access your account from an unknown device. "
    "Verify it was you at {url} immediately.",
    "Your package delivery failed due to an incomplete address. Confirm your shipping details at {url} "
    "within 48 hours or the package will be returned.",
    "Act now! Your subscription expires today. Renew immediately at {url} to avoid losing access "
    "and additional charges.",
    "Dear user, click the link below {url} and enter your username and password to restore access "
    "to your suspended account.",
    "Final warning: failure to verify your account at {url} within 24 hours will result in permanent "
    "account closure.",
    "You have a pending tax refund. Submit your bank account details at {url} to receive the payment "
    "immediately.",
]

PHISHING_URLS = [
    "http://192.168.1.45.secure-login-update.com/verify",
    "http://paypa1-account-verify.tk/login",
    "http://amaz0n-security.ml/confirm",
    "http://bit.ly/3xJ9klP",
    "http://appleid-verify-support.xyz/login",
    "http://secure-bankofamerica-update.info/signin",
    "http://account-alert-security.club/verify",
    "http://192.34.56.12/webscr?cmd=login",
    "http://microsoft-support-alert.top/verify",
    "http://free-gift-claim-now.buzz/prize",
]

LEGIT_SUBJECTS = [
    "Meeting notes from today's sync",
    "Q3 project timeline update",
    "Lunch tomorrow?",
    "Your order has shipped",
    "Weekly newsletter: product updates",
    "Reminder: team standup at 10am",
    "Invoice #4521 attached",
    "Vacation request approved",
    "Notes from the client call",
    "Welcome to the team!",
    "Your monthly statement is ready",
    "Draft proposal for review",
]

LEGIT_BODIES = [
    "Hi team, thanks for joining today's sync. I've attached the notes and action items below. "
    "Let me know if I missed anything.",
    "Hi, just a quick update on the Q3 timeline - we're on track for the review at the end of the month. "
    "See the attached spreadsheet for details.",
    "Hey, are you free for lunch tomorrow around noon? Let me know what works for you.",
    "Hello, your recent order has shipped and should arrive within 3-5 business days. "
    "You can track it using the order number in your account dashboard.",
    "Hi everyone, here's this week's newsletter with product updates and upcoming release notes. "
    "As always, feel free to reply with feedback.",
    "Reminder that our team standup is at 10am today in the usual conference room. See you there.",
    "Hi, please find attached invoice #4521 for last month's services. Let me know if you have "
    "any questions about the billing details.",
    "Hi, your vacation request for next week has been approved. Enjoy your time off!",
    "Hi all, sharing my notes from the client call this morning. Overall they seemed happy with progress "
    "and we agreed on next steps.",
    "Welcome to the team! We're excited to have you. Your manager will reach out with onboarding details "
    "this week.",
    "Hello, your monthly account statement is now available in your online banking portal under Statements.",
    "Hi, attached is the draft proposal for the new client project. Would appreciate your feedback by Friday.",
]

LEGIT_URLS = [
    "https://mail.google.com/mail/u/0/",
    "https://company.sharepoint.com/sites/team",
    "https://www.amazon.com/gp/css/order-history",
    "https://github.com/organization/repo/pull/42",
    "https://calendar.google.com/calendar/event",
    "https://www.dropbox.com/s/abc123/report.pdf",
    "https://slack.com/messages/general",
    "https://zoom.us/j/1234567890",
]

SIGNATURES = [
    "\n\nBest regards,\nSarah",
    "\n\nThanks,\nJohn",
    "\n\nCheers,\nThe Team",
    "\n\nRegards,\nOperations",
    "",
]


def _make_phishing_email():
    subject = random.choice(PHISHING_SUBJECTS)
    body_template = random.choice(PHISHING_BODIES)
    url = random.choice(PHISHING_URLS)
    body = body_template.format(url=url)
    # phishing mails sometimes contain more than one suspicious link
    if random.random() < 0.4:
        body += f" Alternatively, use this link: {random.choice(PHISHING_URLS)}"
    body += random.choice(SIGNATURES)
    full_text = subject + "\n\n" + body
    return full_text


def _make_legit_email():
    subject = random.choice(LEGIT_SUBJECTS)
    body = random.choice(LEGIT_BODIES)
    if random.random() < 0.3:
        body += f" You can find more info here: {random.choice(LEGIT_URLS)}"
    body += random.choice(SIGNATURES)
    full_text = subject + "\n\n" + body
    return full_text


# --- Harder, more ambiguous edge cases (to avoid an unrealistically easy
# dataset where all classes are trivially separable) ---

HARD_PHISHING_BODIES = [
    "Hi, this is IT support following up on your recent password reset request. "
    "If this wasn't you, please review it at {url} when you get a chance.",
    "Hello, we noticed your subscription renewal didn't go through. No rush, but you can update "
    "your payment method at {url} whenever convenient.",
    "Hi there, HR here - we're updating employee records this month. Please confirm your details "
    "at {url} by end of week.",
]

HARD_LEGIT_BODIES = [
    "URGENT: The production server is down, please join the incident call now. Details and dial-in "
    "link are in the calendar invite.",
    "Reminder: your library book is due soon. Renew online or return it to avoid a late fee.",
    "Action required: please approve the pending expense report in the finance portal by Friday.",
    "Your verification code for logging into the company VPN is 483920. It expires in 10 minutes.",
]


def _make_hard_phishing_email():
    subject = random.choice(PHISHING_SUBJECTS + ["Password reset follow-up", "Subscription renewal reminder"])
    body_template = random.choice(HARD_PHISHING_BODIES)
    url = random.choice(PHISHING_URLS)
    body = body_template.format(url=url) + random.choice(SIGNATURES)
    return subject + "\n\n" + body


def _make_hard_legit_email():
    subject = random.choice(LEGIT_SUBJECTS + ["Incident: prod down", "VPN login code", "Expense report approval"])
    body = random.choice(HARD_LEGIT_BODIES) + random.choice(SIGNATURES)
    return subject + "\n\n" + body


def generate_dataset(n_phishing: int = 400, n_legit: int = 400, hard_fraction: float = 0.15) -> pd.DataFrame:
    """Return a shuffled DataFrame with columns ['text', 'label'].
    label: 1 = phishing, 0 = legitimate (safe)

    A fraction of examples are drawn from harder, more ambiguous templates
    (e.g. low-key phishing that mimics routine IT/HR emails, and legitimate
    emails that use urgency language) so the classifier faces some genuine
    overlap rather than a trivially separable dataset.
    """
    n_hard_phishing = int(n_phishing * hard_fraction)
    n_easy_phishing = n_phishing - n_hard_phishing
    n_hard_legit = int(n_legit * hard_fraction)
    n_easy_legit = n_legit - n_hard_legit

    rows = []
    for _ in range(n_easy_phishing):
        rows.append({"text": _make_phishing_email(), "label": 1})
    for _ in range(n_hard_phishing):
        rows.append({"text": _make_hard_phishing_email(), "label": 1})
    for _ in range(n_easy_legit):
        rows.append({"text": _make_legit_email(), "label": 0})
    for _ in range(n_hard_legit):
        rows.append({"text": _make_hard_legit_email(), "label": 0})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("emails_dataset.csv", index=False)
    print(f"Generated dataset with {len(df)} rows")
    print(df["label"].value_counts())
