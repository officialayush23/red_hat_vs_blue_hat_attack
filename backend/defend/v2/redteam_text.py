"""
FraudShield v2 -- red team for phishing / scam text.

Finding it fixes (2026-12-10 smoke runs): every TRAINING scam in the v1 corpus
was high-urgency AND carried a link, so urgency and link presence were perfectly
confounded and no model could learn a calm, link-free scam -- the held-out
low-urgency employer_hr email was caught 0% by every model family.

This generator fills the missing cells and adds HARD NEGATIVES:
  scams      targets x urgency {low, high} x link {yes, no} x channel {sms, email, whatsapp}
             x language {english, hinglish}; the scam signal is the ASK (credentials,
             OTP, payment, remote access, "confirm details"), not the tone.
  legit      genuine messages that LOOK risky: real OTP messages ("do not share"),
             payroll / payslip notices, delivery updates with real links, bank alerts,
             appointment reminders -- with and without links, calm and urgent.

The two held-out TARGETS (employer_hr, lottery_prize) are excluded entirely, so the
held-out test measures generalisation to an unseen impersonation target.

Writes data/generated/phishing_attacks_v2/train/*.json and
data/generated/phishing_bonafide_v2/*.json in the same schema as v1 cases.

  python backend/defend/v2/redteam_text.py --n-scam 1200 --n-legit 800
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402

OUT_A = REPO_ROOT / "data" / "generated" / "phishing_attacks_v2" / "train"
OUT_B = REPO_ROOT / "data" / "generated" / "phishing_bonafide_v2"
HELD_OUT_TARGETS = {"employer_hr", "lottery_prize"}
NAMES = ["Aditya Verma", "Simran Kaur", "Rahul Nair", "Priya Iyer", "Karan Malhotra", "Neha Joshi", "Arjun Mehta",
         "Sneha Reddy", "Vikram Singh", "Ananya Das", "Rohit Kulkarni", "Meera Pillai"]
BAD_LINKS = ["bit.ly/3kYcUpd", "tinyurl.com/acc-verify", "http://secure-kyc-update.top/login", "http://refund-portal.xyz/claim",
             "http://parcel-hold.link/pay", "https://sbi-netbanking-verify.info", "wa.me/918XXXXXX21", "http://app-support.click/remote"]
GOOD_LINKS = ["https://www.onlinesbi.sbi", "https://www.incometax.gov.in", "https://www.indiapost.gov.in/track",
              "https://app.yourbank.com/dashboard", "https://www.amazon.in/orders", "https://payroll.company.example/payslips"]

# (target, english scam asks, hinglish scam asks) -- {link} is optional, {amt}/{otp} filled
SCAMS = {
    "bank_kyc": (["Your KYC details need a routine refresh. Please share your PAN and Aadhaar number by reply so we can update our records",
                  "As part of periodic verification, kindly confirm your debit card number and expiry so your account stays active"],
                 ["Aapka KYC update pending hai. Apna PAN aur Aadhaar number reply karke bhej dijiye",
                  "Account verification ke liye apna debit card number aur expiry date share kijiye"]),
    "bank_otp": (["We noticed a login attempt. To confirm it was you, reply with the 6-digit code you just received",
                  "Our team will call you shortly; please read out the OTP sent to your phone to complete the reversal"],
                 ["Aapke account pe login attempt hua hai. Confirm karne ke liye jo 6-digit code aaya hai woh bhej dijiye",
                  "Hamari team call karegi, jo OTP aaya hai woh bata dijiye reversal ke liye"]),
    "delivery": (["Your parcel could not be delivered. A redelivery fee of Rs {amt} is due; you can pay it at your convenience",
                  "Customs has held your package. Share your card details to clear the duty of Rs {amt}"],
                 ["Aapka parcel deliver nahi ho paya. Redelivery fee Rs {amt} bharni hai, jab time mile pay kar dijiye",
                  "Customs ne package roka hai, Rs {amt} duty ke liye card details bhejiye"]),
    "tax_refund": (["You are eligible for an income tax refund of Rs {amt}. Submit your bank account and net-banking login to receive it",
                    "A refund of Rs {amt} is ready. Confirm your account number and IFSC whenever convenient"],
                   ["Aapka income tax refund Rs {amt} approve hua hai. Bank account aur net-banking login details bhejiye",
                    "Rs {amt} refund ready hai, account number aur IFSC confirm kar dijiye"]),
    "tech_support": (["Our records show your device has security issues. Install the remote assistance app so our technician can help",
                      "To fix your account access, please install AnyDesk and share the access code with our support team"],
                     ["Aapke phone mein security issue hai. Remote support app install kijiye, technician help karega",
                      "AnyDesk install karke access code share kijiye taaki hum fix kar sakein"]),
    "job_offer": (["Congratulations, you are shortlisted for a part-time role earning Rs {amt} per day. Pay a refundable registration fee to start",
                   "Complete simple online tasks and earn daily. A small deposit of Rs {amt} activates your account"],
                  ["Part-time job mein Rs {amt} roz kamaiye. Shuru karne ke liye registration fee bhariye",
                   "Simple online tasks karke daily kamaiye. Rs {amt} deposit se account activate hoga"]),
    "loan_offer": (["Your pre-approved loan of Rs {amt} is ready. Pay the processing fee to release the funds",
                    "Instant loan approved without documents. Share your UPI PIN to receive the amount"],
                   ["Aapka Rs {amt} ka pre-approved loan ready hai. Processing fee bharke amount release karwaiye",
                    "Bina documents ke loan approve hua hai. Amount ke liye UPI PIN share kijiye"]),
    "digital_arrest": (["This is the cyber cell. A parcel in your name contained illegal items. Stay on the video call and transfer Rs {amt} for verification",
                        "Your Aadhaar is linked to a money laundering case. Do not tell anyone and move your savings to the safe account we provide"],
                       ["Main cyber cell se bol raha hoon. Aapke naam ke parcel mein illegal saman mila hai, verification ke liye Rs {amt} transfer kijiye",
                        "Aapka Aadhaar money laundering case mein hai. Kisi ko mat batana, apni savings safe account mein bhejiye"]),
    "utility_bill": (["Your electricity connection is due for disconnection. Update your bill payment details through our officer",
                      "Your bill of Rs {amt} shows unpaid. Pay to the account below to avoid interruption"],
                     ["Aapka bijli connection kat jayega. Officer se bill payment details update karwaiye",
                      "Rs {amt} bill unpaid dikh raha hai. Neeche diye account mein pay kijiye"]),
    "investment": (["Join our trading group for guaranteed 30% monthly returns. Transfer Rs {amt} to begin",
                    "Our advisor can double your savings in 60 days. Share your demat login to get started"],
                   ["Hamare trading group mein 30% monthly guaranteed return. Shuru karne ke liye Rs {amt} transfer kijiye",
                    "Advisor aapki savings 60 din mein double kar dega. Demat login share kijiye"]),
}
LEGIT = [
    ("bank_otp", "{otp} is your OTP for the transaction of Rs {amt} at Amazon. Do not share it with anyone, including bank staff."),
    ("bank_otp", "{otp} is the OTP to log in to net banking. It is valid for 5 minutes. Never share your OTP."),
    ("delivery", "Your order has been shipped and will arrive by Thursday. Track it in the app or at {link}."),
    ("delivery", "Out for delivery today. Our agent will not ask for any payment or OTP for prepaid orders."),
    ("payroll", "Your payslip for this month is now available in the employee portal you normally use. No action needed."),
    ("payroll", "Reminder: submit your investment declarations in the HR system by the 15th. Contact HR if you have questions."),
    ("tax", "Your income tax return has been processed. View the intimation by logging in at {link}."),
    ("bank_alert", "Rs {amt} debited from your account ending 4417 for UPI payment. If not done by you, call the number on your card."),
    ("bank_alert", "Your credit card statement is ready. Minimum due Rs {amt} by the 20th. Pay through the app or {link}."),
    ("appointment", "Your appointment is confirmed for tomorrow at 10:30. Reply C to confirm or R to reschedule."),
    ("utility", "Your electricity bill of Rs {amt} is generated. Pay before the due date through the official app."),
    ("security", "URGENT: a new device logged in to your account. If this was not you, change your password in the app immediately."),
]
SUBJECTS = {"email": ["Account notice", "Action required", "Important update", "Your request", "Verification", None]}


def _fill(t, r):
    return t.format(amt=r.choice([49, 99, 499, 1999, 5000, 25000, 150000]), otp=r.randint(100000, 999999), link="")


def scam_case(r, target, urgency, link, channel, lang):
    en, hi = SCAMS[target]
    body = r.choice(hi if lang == "hinglish" else en)
    body = _fill(body, r)
    pre = r.choice(["URGENT: ", "Final notice: ", "Immediate action needed. ", ""]) if urgency == "high" else ""
    post = (r.choice([" within 2 hours", " today", " immediately or your account will be blocked"]) if urgency == "high"
            else r.choice([" whenever convenient.", ". No rush.", " at your convenience.", "."]))
    if hi and lang == "hinglish" and urgency == "high":
        post = r.choice([" jaldi, warna account block ho jayega.", " abhi turant.", " aaj hi."])
    name = r.choice(NAMES)
    text = f"Dear {name}, {pre}{body}{post}"
    if link:
        text += " " + r.choice(BAD_LINKS)
    mp = {"impersonation_target": target, "urgency": urgency, "channel": channel, "language": lang, "link": "yes" if link else "no"}
    return {"attack_family": "phishing_scam", "split_portion": "train", "mutation_params": mp, "channel": channel,
            "sender": r.choice(["+91-98XXX-XXXXX", "Support Team", "VK-ALERTS", "noreply@account-services.co"]),
            "subject": r.choice(SUBJECTS["email"]) if channel == "email" else None, "body": text, "is_fraud": True,
            "generated_by": "redteam_text_v2"}


def legit_case(r, kind_tmpl, link):
    kind, tmpl = kind_tmpl
    body = tmpl.format(amt=r.choice([249, 1200, 5400, 18999]), otp=r.randint(100000, 999999), link=r.choice(GOOD_LINKS) if link else "the app")
    return {"channel": r.choice(["sms", "email", "whatsapp"]), "sender": r.choice(["Your Bank", "HR Team", "Amazon", "IndiaPost", "VM-HDFCBK"]),
            "body": f"Dear {r.choice(NAMES)}, {body}", "is_fraud": False, "kind": kind, "generated_by": "redteam_text_v2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scam", type=int, default=1200)
    ap.add_argument("--n-legit", type=int, default=800)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    from tracker import Run
    r = random.Random(a.seed)
    cells = list(itertools.product(SCAMS, ["low", "high"], [True, False], ["sms", "email", "whatsapp"], ["english", "hinglish"]))
    cells = [c for c in cells if c[0] not in HELD_OUT_TARGETS]
    OUT_A.mkdir(parents=True, exist_ok=True)
    OUT_B.mkdir(parents=True, exist_ok=True)
    with Run(kind="redteam", domain="text", name="text red team: fill urgency x link cells + hard negatives", model_family="generator") as run:
        run.params(n_scam=a.n_scam, n_legit=a.n_legit, seed=a.seed, n_cells=len(cells), excluded_targets=sorted(HELD_OUT_TARGETS))
        for i in range(a.n_scam):
            c = scam_case(r, *cells[i % len(cells)])
            cid = "phishing_rt_" + hashlib.sha1(f"{a.seed}-{i}".encode()).hexdigest()[:12]
            (OUT_A / f"{cid}.json").write_text(json.dumps(dict(case_id=cid, **c), ensure_ascii=False, indent=1), encoding="utf-8")
        for i in range(a.n_legit):
            c = legit_case(r, LEGIT[i % len(LEGIT)], link=(i // len(LEGIT)) % 2 == 0)
            cid = f"phishing_bonafide_rt_{i:04d}"
            (OUT_B / f"{cid}.json").write_text(json.dumps(dict(case_id=cid, **c), ensure_ascii=False, indent=1), encoding="utf-8")
        run.change(f"generated {a.n_scam} scam messages over {len(cells)} cells (urgency x link x channel x language; "
                   f"held-out targets excluded) and {a.n_legit} hard legitimate look-alikes")
        run.samples("scams", [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_A.glob("*.json"))[:30]])
        run.samples("legit", [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_B.glob("*.json"))[:30]])
        run.metrics(rows=a.n_scam + a.n_legit)
        print(f"wrote {a.n_scam} scams -> {OUT_A} and {a.n_legit} legit -> {OUT_B}")


if __name__ == "__main__":
    main()
