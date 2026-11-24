"""Generates the fictional sample documents used for demos and evaluation.

All companies and figures are invented. Run from the project root:
    python scripts/generate_sample_documents.py
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parents[1] / "sample_documents"

ss = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=22, leading=28)
H = ParagraphStyle("h", parent=ss["Heading1"], fontSize=15)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=15, spaceAfter=7)
NOTE = ParagraphStyle("n", parent=B, fontSize=8, textColor="#666666")

DISCLAIMER = "Fictional document created for software demonstration. All figures are invented."


def build(filename: str, pages: list[tuple[str, list[str]]]):
    story = []
    for i, (heading, paras) in enumerate(pages):
        if i == 0:
            story += [Spacer(1, 40 * mm), Paragraph(heading, TITLE)]
        else:
            story.append(Paragraph(heading, H))
        story += [Paragraph(p, B) for p in paras]
        if i == 0:
            story.append(Paragraph(DISCLAIMER, NOTE))
        if i < len(pages) - 1:
            story.append(PageBreak())
    OUT.mkdir(exist_ok=True)
    SimpleDocTemplate(str(OUT / filename), pagesize=A4, title=filename,
                      leftMargin=20 * mm, rightMargin=20 * mm).build(story)
    print("wrote", OUT / filename)


def rows(spec: dict[str, tuple]) -> str:
    return " ".join(f"{k}: FY2023 {a}, FY2024 {b}, FY2025 {c}." for k, (a, b, c) in spec.items())


COMPANIES = [
    dict(
        file="northwind_retail_annual_report_2025.pdf",
        name="Northwind Retail Group",
        tagline="Annual Report FY2025",
        intro="Northwind Retail Group operates 412 grocery and home-goods stores across three regions and a "
              "fast-growing online marketplace. This report covers the financial year ended 31 March 2025.",
        metrics={"Revenue (USD million)": ("1,240.5", "1,402.8", "1,588.1"),
                 "Net income (USD million)": ("62.3", "71.9", "84.6"),
                 "Operating margin (%)": ("6.1", "6.4", "6.9"),
                 "Online sales share (%)": ("14.0", "18.5", "23.2")},
        fin_text="Revenue grew for the third consecutive year, driven by like-for-like store growth of 4.1% "
                 "and strong online demand. Gross margin benefited from private-label expansion, while "
                 "wage inflation partly offset gains. Free cash flow reached USD 96.4 million.",
        ops=["Northwind opened 18 new stores and refurbished 35 locations during the year.",
             "The automated distribution centre in Leeds Park reached full capacity in the third quarter, "
             "cutting average replenishment time from 3.2 days to 2.1 days.",
             "Store workforce turnover fell to 31% from 38% after the introduction of flexible scheduling."],
        risks=["Wage inflation is a principal risk: store labour is our largest operating cost and minimum "
               "wage increases in two regions will add an estimated USD 14 million of cost in FY2026.",
               "Supply chain disruption remains a risk because 22% of home-goods products are sourced from a "
               "single overseas region.",
               "Cyber security risk has increased as online sales grow; a payment-data breach would damage "
               "customer trust and could trigger regulatory penalties.",
               "Competitive pressure from discount grocers threatens market share in price-sensitive regions."],
        strategy=["Our strategy for FY2026 to FY2028 prioritises three areas: scaling the online marketplace, "
                  "expanding private-label ranges to 40% of sales, and automating two further distribution centres.",
                  "We plan capital investment of USD 210 million over three years, with 60% directed to "
                  "digital and supply chain automation.",
                  "Management expects online sales to exceed 30% of revenue by FY2027."],
    ),
    dict(
        file="aurora_logistics_annual_report_2025.pdf",
        name="Aurora Logistics Ltd",
        tagline="Annual Report FY2025",
        intro="Aurora Logistics Ltd provides road freight, warehousing and last-mile delivery for retailers "
              "and manufacturers. This report covers the financial year ended 31 March 2025.",
        metrics={"Revenue (USD million)": ("865.0", "902.4", "918.7"),
                 "Net income (USD million)": ("41.8", "35.2", "29.9"),
                 "Operating margin (%)": ("7.4", "6.2", "5.1"),
                 "Fleet utilisation (%)": ("81.0", "78.5", "76.9")},
        fin_text="Revenue growth slowed as contract renewals were priced competitively. Net income declined "
                 "because diesel costs and driver wages rose faster than freight rates. Net debt increased "
                 "to USD 310 million after the purchase of 240 electric vans.",
        ops=["Aurora operates 3,150 vehicles and 27 warehouses with a combined 1.9 million square metres.",
             "Last-mile parcel volumes rose 12% while average delivery cost per parcel fell 3%.",
             "Driver shortages left 6% of heavy-goods vehicle positions unfilled at year end."],
        risks=["Fuel price volatility is our most significant risk; a 10% rise in diesel prices reduces "
               "operating profit by approximately USD 9 million.",
               "Driver shortages are a principal risk to service levels and wage costs.",
               "Customer concentration risk: our five largest customers account for 38% of revenue, "
               "including Northwind Retail Group.",
               "Transition risk from emissions regulation may require faster fleet electrification than planned."],
        strategy=["Our strategy is to shift the mix toward higher-margin warehousing and last-mile services, "
                  "targeting 45% of revenue from these services by FY2027.",
                  "We will electrify 30% of the urban delivery fleet by FY2028 to reduce fuel exposure.",
                  "A cost programme aims to restore operating margin above 7% within three years."],
    ),
    dict(
        file="cobalt_energy_annual_report_2025.pdf",
        name="Cobalt Energy Corp",
        tagline="Annual Report FY2025",
        intro="Cobalt Energy Corp develops and operates utility-scale solar and battery storage projects. "
              "This report covers the financial year ended 31 March 2025.",
        metrics={"Revenue (USD million)": ("312.6", "455.9", "601.3"),
                 "Net income (USD million)": ("18.4", "39.7", "58.2"),
                 "Operating margin (%)": ("11.2", "14.8", "16.3"),
                 "Installed capacity (MW)": ("1,450", "2,120", "2,980")},
        fin_text="Revenue nearly doubled over two years as new solar parks reached commercial operation. "
                 "Long-term power purchase agreements now cover 74% of expected generation, giving high "
                 "revenue visibility.",
        ops=["Cobalt commissioned 860 MW of new capacity, including its first 200 MW battery storage site.",
             "Plant availability averaged 98.6% across the portfolio.",
             "Grid connection queues delayed two projects totalling 310 MW into FY2026."],
        risks=["Grid connection delays are a principal risk to our development pipeline and revenue timing.",
               "Interest rate risk affects project financing costs; 28% of project debt is floating-rate.",
               "Policy risk: changes to renewable subsidy schemes could reduce returns on new projects.",
               "Supply chain risk for solar modules and battery cells remains concentrated in a few suppliers."],
        strategy=["Our strategy targets 6,000 MW of installed capacity by FY2028, with storage forming 25% "
                  "of new additions.",
                  "We will expand into corporate power purchase agreements with large retailers and logistics "
                  "operators seeking to decarbonise.",
                  "Capital investment of USD 1.2 billion is planned over three years, funded by green bonds "
                  "and project finance."],
    ),
]


def company_pages(c: dict):
    return [
        (f"{c['name']}<br/>{c['tagline']}", [c["intro"]]),
        ("Financial Highlights", [c["fin_text"] + " " + rows(c["metrics"])]),
        ("Operational Review", c["ops"]),
        ("Principal Risks and Uncertainties", c["risks"]),
        ("Strategy and Outlook", c["strategy"]),
    ]


INDUSTRY = [
    ("Retail, Logistics and Energy Sector Outlook 2025",
     ["An independent overview of trends affecting retail, freight logistics and renewable energy "
      "companies. Prepared for demonstration purposes."]),
    ("Retail Sector Trends",
     ["Online penetration in grocery and home goods continued to rise, reaching an estimated 21% of category "
      "sales in 2025.",
      "Retailers with strong private-label ranges have protected margins better than peers during wage inflation.",
      "Discount grocers gained 1.8 percentage points of market share over two years."]),
    ("Logistics Sector Trends",
     ["Freight rates have lagged cost inflation, squeezing operating margins across road haulage.",
      "Warehousing and last-mile services command higher margins than line-haul freight.",
      "Driver shortages and emissions rules are accelerating investment in electric vans and automation."]),
    ("Energy Transition Trends",
     ["Utility-scale solar and storage remain the fastest-growing generation segments.",
      "Corporate power purchase agreements from retailers and logistics firms are a growing demand source.",
      "Grid connection delays are the main bottleneck to new capacity in most markets."]),
]


if __name__ == "__main__":
    for c in COMPANIES:
        build(c["file"], company_pages(c))
    build("sector_outlook_2025.pdf", INDUSTRY)
