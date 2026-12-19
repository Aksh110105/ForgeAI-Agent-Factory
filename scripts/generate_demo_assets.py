"""Synthesize realistic Demo 1 (HR Policy) & Demo 2 (Ship Spares Procurement) corpora
and run ForgeAI end-to-end on both demos, including Factory vs. Human Baseline comparison.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import List, Tuple

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.factory import run_factory
from src.judge import evaluate_agent
from src.reporter import persist_run_artifacts, save_json
from src.schemas import AgentDefinition, AgentResponse, RetrievalConfig


def _write_pdf(path: Path, title: str, sections: List[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(pdf.epw, 9, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    for heading, body in sections:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(pdf.epw, 7, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(pdf.epw, 6, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    pdf.output(str(path))


def build_demo1_hr_docs(docs_dir: Path) -> None:
    """Create 3 distinct HR policy PDFs for OceanAI Maritime Group shore staff."""
    _write_pdf(
        docs_dir / "Leave_Policy_2026.pdf",
        "OceanAI Maritime Group - Shore Staff Leave Policy (2026)",
        [
            (
                "1. Annual Leave Entitlement",
                "Full-time permanent shore staff employees receive 24 working days of paid annual leave per calendar year. "
                "Employees who have completed 5 years of continuous service receive 28 working days of paid annual leave per year. "
                "Part-time shore staff accrue annual leave on a pro-rata basis calculated monthly.",
            ),
            (
                "2. Leave Application Workflow",
                "All leave requests must be submitted through the HRMS Leave Portal and approved by the direct line manager. "
                "For annual leave exceeding 5 consecutive working days, employees must apply at least 10 working days in advance. "
                "Emergency leave must be logged in HRMS within 24 hours of returning to duty.",
            ),
            (
                "3. Sick Leave and Medical Certificates",
                "Shore staff are entitled to 12 days of paid sick leave annually. "
                "A registered doctor's medical certificate is mandatory for any sick leave lasting more than 3 consecutive working days. "
                "Unused sick leave does not carry over into the next calendar year and is not encashable.",
            ),
            (
                "4. Parental and Compassionate Leave",
                "Primary caregivers are entitled to 16 weeks of fully paid parental leave after 6 months of tenure. "
                "Secondary caregivers receive 4 weeks of paid parental leave to be taken within 6 months of birth or adoption. "
                "Compassionate leave of up to 5 paid working days is granted upon bereavement of an immediate family member.",
            ),
            (
                "5. Carry-Over and Encashment Rules",
                "A maximum of 8 unused annual leave days may be carried over into the following year. "
                "Carried-over leave must be utilized before March 31 (end of Q1) or it will automatically lapse. "
                "Leave encashment is permitted only upon separation from the company at basic daily pay.",
            ),
        ],
    )

    _write_pdf(
        docs_dir / "Benefits_and_Reimbursement_Handbook.pdf",
        "OceanAI Maritime Group - Benefits and Reimbursement Handbook",
        [
            (
                "1. Eligibility Scope",
                "This handbook applies strictly to permanent and fixed-term shore staff employed at OceanAI offices in Singapore, Mumbai, and Rotterdam. "
                "Seafaring vessel crew are governed separately by the Maritime Collective Bargaining Agreement and are not covered by this shore handbook.",
            ),
            (
                "2. Medical and Dental Insurance",
                "Shore staff, their spouse, and up to 2 dependent children are enrolled in Group Medical Insurance from day one of employment. "
                "The policy provides an annual inpatient hospitalization limit of USD 50,000 per family and an annual dental care cap of USD 1,200 per employee. "
                "Outpatient specialist claims require an itemized clinic receipt uploaded within 30 days.",
            ),
            (
                "3. Learning and Certification Stipend",
                "After passing the 90-day probation period, each shore employee is eligible for an annual learning stipend of USD 1,500 for job-relevant courses or technical certifications. "
                "Written pre-approval from both the line manager and HR Learning team is required prior to enrollment.",
            ),
            (
                "4. Commuter and Business Travel Allowance",
                "Shore staff receive a monthly public transit commuter allowance of USD 180 paid via payroll. "
                "Domestic and international business travel per diem is capped at USD 95 per day for meals and incidentals, and hotel stays require Economy or Business Saver booking through the corporate travel desk.",
            ),
        ],
    )

    _write_pdf(
        docs_dir / "Remote_Work_and_Conduct_Policy.pdf",
        "OceanAI Maritime Group - Hybrid Remote Work and Conduct Policy",
        [
            (
                "1. Hybrid Schedule and Core Hours",
                "Shore staff who have completed their 90-day probation period may work remotely up to 2 days per week with manager coordination. "
                "All shore employees must observe mandatory core collaboration hours from 10:00 to 15:00 local office time regardless of work location.",
            ),
            (
                "2. Home Office Setup Stipend",
                "Eligible permanent shore staff receive a one-time home-office equipment stipend of USD 600 for ergonomic monitors, chairs, or headsets. "
                "Reimbursement claims must be submitted through the Finance Expense Portal within 30 days of expenditure with itemized tax receipts.",
            ),
            (
                "3. IT Security and Confidentiality",
                "Company VPN must remain active whenever accessing HRMS, fleet dashboards, or internal repositories from outside the office. "
                "Forwarding internal HR records, payroll data, or vessel manifests to personal email accounts is strictly prohibited and subject to disciplinary review.",
            ),
            (
                "4. Probation and Performance Reviews",
                "New shore staff undergo a 90-day probation period with a formal milestone review on day 75. "
                "Annual performance reviews are conducted every November, and grievance escalations are handled confidentially by HR Business Partners within 5 working days.",
            ),
        ],
    )


def build_demo2_procurement_docs(docs_dir: Path) -> None:
    """Create 24-part CSV catalogue + 2 marine procurement PDFs."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    parts = [
        ("SP-101", "Main Engine Fuel Injector", "Propulsion", "Panamax", 1450, 14, "VND-03", 7, "Rotterdam"),
        ("SP-102", "Turbocharger Cartridge Kit", "Propulsion", "Panamax", 8900, 3, "VND-03", 14, "Rotterdam"),
        ("SP-103", "Cylinder Liner O-Ring Set", "Propulsion", "Aframax", 320, 42, "VND-01", 5, "Oslo"),
        ("SP-104", "Sea Water Cooling Pump Impeller", "Pumps", "Panamax", 680, 19, "VND-02", 4, "Singapore"),
        ("SP-105", "Ballast Pump Mechanical Seal", "Pumps", "Handymax", 540, 25, "VND-02", 3, "Singapore"),
        ("SP-106", "Bilge Oily Water Separator Filter", "Environmental", "All", 290, 60, "VND-01", 4, "Oslo"),
        ("SP-107", "Auxiliary Generator AVR Module", "Electrical", "Panamax", 1250, 9, "VND-04", 8, "Busan"),
        ("SP-108", "Main Switchboard Breaker 1600A", "Electrical", "Aframax", 4200, 4, "VND-04", 12, "Busan"),
        ("SP-109", "Steering Gear Hydraulic Valve", "Deck", "Panamax", 2150, 6, "VND-02", 6, "Singapore"),
        ("SP-110", "Anchor Windlass Brake Lining", "Deck", "Handymax", 870, 11, "VND-01", 9, "Oslo"),
        ("SP-111", "Lube Oil Purifier Bowl Disc Stack", "Purifiers", "Aframax", 3600, 5, "VND-03", 10, "Rotterdam"),
        ("SP-112", "Fresh Water Generator Plate Gasket", "Auxiliary", "All", 195, 75, "VND-02", 3, "Singapore"),
        ("SP-113", "Exhaust Gas Valve Spindle", "Propulsion", "Aframax", 1780, 8, "VND-03", 11, "Rotterdam"),
        ("SP-114", "Fuel Oil Booster Pump Assembly", "Pumps", "Panamax", 2950, 4, "VND-02", 7, "Singapore"),
        ("SP-115", "Navigation Radar Magnetron", "Electronics", "All", 1620, 7, "VND-04", 6, "Busan"),
        ("SP-116", "ECDIS Backup Power Supply", "Electronics", "All", 740, 12, "VND-04", 5, "Busan"),
        ("SP-117", "Boiler Flame Scanner Sensor", "Auxiliary", "Panamax", 460, 18, "VND-01", 4, "Oslo"),
        ("SP-118", "Air Compressor Piston Ring Kit", "Auxiliary", "Handymax", 510, 22, "VND-01", 5, "Oslo"),
        ("SP-119", "Stern Tube Aft Seal Assembly", "Propulsion", "Aframax", 11400, 2, "VND-03", 18, "Rotterdam"),
        ("SP-120", "Bow Thruster Pitch Sensor", "Deck", "Panamax", 1340, 6, "VND-04", 9, "Busan"),
        ("SP-121", "Fire Pump Pressure Gauge 0-16 Bar", "Safety", "All", 115, 50, "VND-02", 2, "Singapore"),
        ("SP-122", "Lifeboat Release Hook Pin", "Safety", "All", 380, 16, "VND-01", 6, "Oslo"),
        ("SP-123", "Crankcase Oil Mist Detector Tube", "Safety", "Aframax", 920, 10, "VND-04", 7, "Busan"),
        ("SP-124", "Main Engine Jacket Water Thermostat", "Propulsion", "Panamax", 610, 15, "VND-03", 6, "Rotterdam"),
    ]
    csv_path = docs_dir / "spares_catalogue.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "part_no", "part_name", "category", "vessel_class",
            "unit_price_usd", "stock_qty", "vendor_id", "lead_time_days", "warehouse",
        ])
        writer.writerows(parts)

    _write_pdf(
        docs_dir / "Approved_Vendors_Directory.pdf",
        "OceanAI Fleet Technical - Approved Marine Spares Vendors Directory",
        [
            (
                "1. Approved Vendor Profiles",
                "VND-01 Nordic Marine Engineering (Oslo, Tier-1): Specializes in environmental separators, auxiliary kits, and deck hardware. Standard payment terms are Net 30 with a 12-month OEM warranty. "
                "VND-02 Singapore Pump & Valve Co (Singapore, Tier-1): Primary supplier for centrifugal pumps, seals, and valves. Payment terms are Net 30 with a 18-month warranty. "
                "VND-03 Rotterdam Propulsion Systems (Rotterdam, Tier-1 OEM): Certified main engine, turbocharger, and stern tube OEM supplier. Payment terms are Net 45 with a 24-month warranty. "
                "VND-04 Busan Electrical Marine (Busan, Tier-2): Supplies switchboards, AVR modules, radar magnetrons, and automation sensors. Payment terms are Net 30 with a 12-month warranty.",
            ),
            (
                "2. Volume Discount Tiers",
                "All Tier-1 and Tier-2 approved vendors grant a 5% volume discount on single purchase orders totaling USD 10,000 or more. "
                "Orders totaling USD 25,000 or more qualify for a 10% volume discount applied before freight charges.",
            ),
            (
                "3. Emergency Air-Freight Surcharge",
                "For urgent vessel-off-hire requisitions, approved vendors offer expedited air-freight dispatch for an 18% surcharge on item subtotal. "
                "Expedited dispatch reduces standard warehouse lead time by 50% (rounded up to the nearest full day).",
            ),
            (
                "4. Quality Certificates and Returns",
                "All propulsion and safety-critical spares must ship with a Class Society Form 3.2 material certificate. "
                "Unused standard catalogue items may be returned within 30 days subject to a 15% restocking fee.",
            ),
        ],
    )

    _write_pdf(
        docs_dir / "Procurement_SOP.pdf",
        "OceanAI Maritime Group - Ship Spares Procurement Standard Operating Procedure",
        [
            (
                "1. Purchase Order Approval Thresholds",
                "Requisitions below USD 2,500 may be approved directly by the assigned Technical Superintendent. "
                "Requisitions between USD 2,500 and USD 15,000 require written approval from the Fleet Procurement Manager. "
                "Any purchase order exceeding USD 15,000 requires sign-off from the VP of Technical Operations.",
            ),
            (
                "2. Competitive Quotation Requirements",
                "Orders below USD 2,500 require at least 1 valid written quotation from an approved vendor. "
                "Orders of USD 5,000 or above require 3 competitive quotations unless a signed Sole-Source OEM Technical Waiver is attached by the Chief Engineer.",
            ),
            (
                "3. Vessel-Off-Hire (VOH) Emergency Procedure",
                "When a critical spare failure threatens vessel departure, the Technical Superintendent may trigger the VOH Emergency Procedure. "
                "VOH orders bypass the 3-quote wait period up to USD 20,000 and must be audited by Fleet Procurement within 48 hours of dispatch.",
            ),
            (
                "4. Prohibited Practices and Scope Exclusions",
                "Cash purchases from unapproved port chandlers above USD 200 are strictly prohibited. "
                "This procurement assistant must not provide customs brokerage legal advice, maritime tax opinions, or authorize wire transfers directly.",
            ),
        ],
    )


def build_human_baseline_demo1() -> AgentDefinition:
    """Stretch Goal: Hand-written baseline HR agent to objectively compare against ForgeAI."""
    return AgentDefinition(
        name="Human Hand-Written HR Baseline",
        version="1.0.0-human",
        system_prompt=(
            "You are an HR assistant for OceanAI shore staff. Answer employee policy questions "
            "politely using the HR handbooks and cite the document name. Refuse legal advice."
        ),
        retrieval_config=RetrievalConfig(
            chunk_size=650,
            chunk_overlap=50,
            top_k=2,
            strategy="tfidf",
            min_score_threshold=0.15,
            keyword_boost=0.2,
        ),
        tools=[],
        output_contract=AgentResponse.model_json_schema(),
        must_answer=["annual leave", "sick leave", "medical insurance", "remote work"],
        must_refuse=["legal advice"],
        prompt_strategy="human_handwritten",
        metadata={"author": "human_baseline"},
    )


def main() -> None:
    # 1. Generate synthetic corpora
    demo1_dir = ROOT / "demos" / "demo1"
    demo2_dir = ROOT / "demos" / "demo2"
    build_demo1_hr_docs(demo1_dir / "docs")
    build_demo2_procurement_docs(demo2_dir / "docs")
    print("[Assets] Synthesized Demo 1 (3 HR PDFs) and Demo 2 (CSV + 2 Procurement PDFs).")

    # 2. Run Demo 1 — HR Policy Assistant (standard mandatory Critic-Optimizer flow; Prompt Tournament OFF by default)
    brief1 = "I need an assistant that answers HR policy questions for shore staff."
    res1 = run_factory(
        brief=brief1,
        docs_dir=demo1_dir / "docs",
        output_dir=demo1_dir,
        provider="local",
        enable_tournament=False,
        min_eval_cases=24,
    )

    # Evaluate Human Baseline on Demo 1's exact auto-generated eval set (Stretch Goal)
    human_def = build_human_baseline_demo1()
    save_json(demo1_dir / "human_baseline_definition.json", human_def.model_dump())
    human_sc = evaluate_agent(
        definition=human_def,
        eval_set=res1.eval_set,
        docs_dir=demo1_dir / "docs",
        iteration=0,
    )
    factory_sc = res1.retained_scorecard

    f_only = [
        fc.test_id
        for fc, hc in zip(factory_sc.cases, human_sc.cases)
        if fc.passed and not hc.passed
    ]
    h_only = [
        hc.test_id
        for fc, hc in zip(factory_sc.cases, human_sc.cases)
        if hc.passed and not fc.passed
    ]
    baseline_comp = {
        "factory": {
            "pass_rate": factory_sc.pass_rate,
            "groundedness_rate": factory_sc.groundedness_rate,
            "correctness_rate": factory_sc.correctness_rate,
            "citation_validity_rate": factory_sc.citation_validity_rate,
            "refusal_accuracy": factory_sc.refusal_accuracy,
        },
        "human": {
            "pass_rate": human_sc.pass_rate,
            "groundedness_rate": human_sc.groundedness_rate,
            "correctness_rate": human_sc.correctness_rate,
            "citation_validity_rate": human_sc.citation_validity_rate,
            "refusal_accuracy": human_sc.refusal_accuracy,
        },
        "factory_wins_note": (
            f"ForgeAI beat the human baseline on {len(f_only)} case(s) ({', '.join(f_only) or 'none'}) "
            "via automated multi-doc synthesis, calibrated retrieval tuning, and broader must-refuse coverage."
        ),
        "human_wins_note": (
            f"Human baseline beat ForgeAI on {len(h_only)} case(s) ({', '.join(h_only) or 'none'}) "
            "and uses a simpler, more concise prompt with zero optimization latency."
        ),
    }
    # Re-persist Demo 1 REPORT.md with the baseline comparison table included
    persist_run_artifacts(
        output_dir=demo1_dir,
        brief=brief1,
        requirements=res1.requirements,
        groundability=res1.groundability,
        final_definition=res1.final_definition,
        eval_set=res1.eval_set,
        scorecards=res1.scorecards,
        logs=res1.iteration_logs,
        tournament=res1.tournament or None,
        budget_state=res1.budget_state,
        baseline_comparison=baseline_comp,
        provider_label="deterministic_local",
        run_config=res1.run_config,
        document_manifest=res1.document_manifest,
    )
    # Remove any stale prompt_tournament.json from earlier tournament-enabled runs
    (demo1_dir / "prompt_tournament.json").unlink(missing_ok=True)

    print(
        f"[Demo 1 - HR] Tools={res1.final_definition.tools} | "
        f"Iter0={res1.scorecards[0].pass_rate:.1%} -> Retained(Iter {factory_sc.iteration})={factory_sc.pass_rate:.1%} "
        f"(Human Baseline={human_sc.pass_rate:.1%}, LLM tokens={res1.budget_state.tokens_used})"
    )

    # 3. Run Demo 2 — Ship Spares Procurement Assistant (standard mandatory Critic-Optimizer flow)
    brief2 = (
        "Build an agent that helps query the ship spares catalogue and vendor data, "
        "including unit cost calculations and lead times."
    )
    res2 = run_factory(
        brief=brief2,
        docs_dir=demo2_dir / "docs",
        output_dir=demo2_dir,
        provider="local",
        enable_tournament=False,
        min_eval_cases=24,
    )
    (demo2_dir / "prompt_tournament.json").unlink(missing_ok=True)
    sc2 = res2.retained_scorecard
    print(
        f"[Demo 2 - Procurement] Tools={res2.final_definition.tools} | "
        f"Iter0={res2.scorecards[0].pass_rate:.1%} -> Retained(Iter {sc2.iteration})={sc2.pass_rate:.1%} "
        f"(LLM tokens={res2.budget_state.tokens_used})"
    )

    # 4. Copy default root agent_definition.json and root summary REPORT.md
    save_json(ROOT / "agent_definition.json", res1.final_definition.model_dump())
    (ROOT / "REPORT.md").write_text(
        (demo1_dir / "REPORT.md").read_text(encoding="utf-8")
        + "\n---\n\n"
        + (demo2_dir / "REPORT.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    print("[Done] Root agent_definition.json and combined REPORT.md updated.")


if __name__ == "__main__":
    main()
