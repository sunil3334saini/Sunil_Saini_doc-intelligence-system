"""Generate a couple of small sample PDFs so the app can be tried immediately.

Requires reportlab (dev-only): pip install reportlab
    python scripts/make_samples.py
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)


def make_pdf(name: str, title: str, pages: list[list[str]]):
    path = OUT / name
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    for pnum, lines in enumerate(pages, start=1):
        y = height - inch
        c.setFont("Helvetica-Bold", 16)
        c.drawString(inch, y, f"{title} (page {pnum})")
        y -= 30
        c.setFont("Helvetica", 11)
        for line in lines:
            for wrapped in _wrap(line, 95):
                if y < inch:
                    break
                c.drawString(inch, y, wrapped)
                y -= 16
            y -= 4
        c.showPage()
    c.save()
    print("wrote", path)


def _wrap(text: str, width: int) -> list[str]:
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out or [""]


make_pdf(
    "acme_returns_policy.pdf",
    "ACME Corp — Returns & Refunds Policy",
    [
        [
            "ACME Corp accepts returns of unused items within 30 days of delivery for a full refund.",
            "Items must be in original packaging with the receipt or order number.",
            "Opened electronics may be returned within 14 days and are subject to a 15% restocking fee.",
            "To start a return, email returns@acme.example with your order number and reason.",
            "Refunds are issued to the original payment method within 5-7 business days after we "
            "receive and inspect the returned item.",
        ],
        [
            "Non-returnable items include gift cards, downloadable software, and clearance products "
            "marked 'final sale'.",
            "Shipping charges are non-refundable except when the return is due to our error "
            "(wrong or defective item).",
            "For defective items, ACME covers return shipping and will send a replacement at no cost.",
            "International orders may take up to 21 business days for refunds to process due to "
            "customs and currency conversion.",
        ],
    ],
)

make_pdf(
    "nimbus_saas_pricing.pdf",
    "Nimbus Analytics — SaaS Pricing & Plans",
    [
        [
            "Nimbus Analytics offers three subscription tiers: Starter, Growth, and Enterprise.",
            "The Starter plan costs $29 per month and includes up to 3 seats and 10,000 tracked events.",
            "The Growth plan costs $99 per month, includes 10 seats, 250,000 events, and API access.",
            "The Enterprise plan is custom-priced and adds SSO, an SLA, and a dedicated success manager.",
            "All annual plans receive a 20% discount compared to monthly billing.",
        ],
        [
            "Overage on the Growth plan is billed at $0.50 per additional 1,000 events.",
            "A 14-day free trial is available on the Starter and Growth plans; no credit card is required.",
            "Customers can upgrade or downgrade at any time; downgrades take effect at the next billing cycle.",
            "Nimbus stores data in US and EU regions; the region is selected at account creation and "
            "cannot be changed afterwards.",
        ],
    ],
)
