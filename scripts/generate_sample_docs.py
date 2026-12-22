"""Generate valid PDF and DOCX sample enterprise documents for testing and demos."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def generate_incident_playbook_pdf(output_path: Path) -> None:
    """Create a multi-page enterprise Incident Response Playbook PDF."""
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER)
    story = [
        Paragraph("Enterprise Incident Response Playbook", styles["Title"]),
        Spacer(1, 12),
        Paragraph("1. Severity Classification", styles["Heading2"]),
        Paragraph(
            "Severity 1 (SEV-1) incidents represent critical production outages, active security "
            "breaches, or confirmed data exposure. SEV-1 incidents require war-room mobilization "
            "within 15 minutes and executive status updates every 30 minutes until resolved.",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph("2. Escalation and On-Call SLA", styles["Heading2"]),
        Paragraph(
            "Primary on-call engineers must acknowledge SEV-1 alerts within 5 minutes and SEV-2 "
            "alerts within 15 minutes via PagerDuty. If unacknowledged, alerts escalate "
            "automatically to the Engineering Manager after 10 minutes.",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph("3. Containment and Evidence Preservation", styles["Heading2"]),
        Paragraph(
            "During suspected account compromise, immediately revoke active IAM sessions, "
            "rotate exposed credentials, and preserve CloudTrail and application logs in an "
            "immutable audit S3 bucket for forensic analysis. Do not terminate compromised "
            "instances before capturing memory snapshots.",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph("4. Post-Incident Review (Blameless Postmortem)", styles["Heading2"]),
        Paragraph(
            "Every SEV-1 and SEV-2 incident requires a blameless postmortem published within "
            "3 business days of resolution. The report must document root cause, customer "
            "impact, timeline, detection gaps, and tracked remediation owners.",
            styles["Normal"],
        ),
    ]
    doc.build(story)


def generate_cloud_cost_docx(output_path: Path) -> None:
    """Create an enterprise Cloud Cost Optimization Guidelines DOCX with tables."""
    doc = Document()
    doc.add_heading("Cloud Cost Optimization & FinOps Guidelines", level=0)

    doc.add_heading("Mandatory Resource Tagging", level=1)
    doc.add_paragraph(
        "Every AWS resource provisioned through Terraform must include four mandatory tags: "
        "Environment, Owner, CostCenter, and Project. Untagged resources in sandbox accounts "
        "are flagged after 7 days and scheduled for cleanup after 14 days."
    )

    doc.add_heading("Amazon Bedrock Cost Controls", level=1)
    doc.add_paragraph(
        "Teams must prefer smaller, lower-cost inference models for routine classification "
        "and RAG summarization before escalating to larger frontier models. All applications "
        "must log prompt tokens, completion tokens, and latency per request. SHA256 document "
        "deduplication is required to avoid paying twice for identical embedding calls."
    )

    doc.add_heading("Monthly Budget Thresholds", level=1)
    table = doc.add_table(rows=4, cols=3)
    table.style = "Light Grid Accent 1"
    rows = [
        ("Environment", "Monthly Warning Threshold", "Action Required"),
        ("Development / Sandbox", "$250", "Auto-notify owner via Slack and email"),
        ("Staging", "$1,000", "Engineering manager review required"),
        ("Production", "$5,000", "FinOps variance report and forecast update"),
    ]
    for r_idx, row_vals in enumerate(rows):
        for c_idx, val in enumerate(row_vals):
            table.cell(r_idx, c_idx).text = val

    doc.add_heading("Cleanup and Decommissioning", level=1)
    doc.add_paragraph(
        "Temporary S3 buckets, idle RDS instances, and unused EBS volumes must be destroyed "
        "via terraform destroy when experiments end. Enable S3 lifecycle policies to transition "
        "archived documents to Glacier Instant Retrieval after 90 days."
    )
    doc.save(str(output_path))


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = SAMPLE_DIR / "incident_response_playbook.pdf"
    docx_path = SAMPLE_DIR / "cloud_cost_guidelines.docx"
    generate_incident_playbook_pdf(pdf_path)
    generate_cloud_cost_docx(docx_path)
    print(f"Generated: {pdf_path}")
    print(f"Generated: {docx_path}")


if __name__ == "__main__":
    main()
