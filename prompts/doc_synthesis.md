# Synthetic Demo Document Generation Prompts

Used to create clean, domain-realistic demo corpora for Demo 1 (HR Policy Assistant) and Demo 2 (Ship Spares Procurement Assistant).

## Demo 1 — HR Policy Assistant Synthesis Prompt
```text
Generate three distinct internal HR policy documents for a maritime company's shore staff (OceanAI Maritime Group):
1. Leave_Policy_2026.pdf: Annual leave entitlement (24 days for shore staff, 28 days after 5 years), sick leave (12 days paid, medical certificate required after 3 consecutive days), parental leave (16 weeks primary, 4 weeks secondary), carry-over cap (max 8 days into Q1), and leave application workflow via HRMS portal at least 10 working days in advance for leave > 5 days.
2. Benefits_and_Reimbursement_Handbook.pdf: Medical insurance coverage (shore staff + spouse + up to 2 dependents, USD 50,000 annual limit, dental cap USD 1,200), learning & certification stipend (USD 1,500/year with manager pre-approval), commuter allowance (USD 180/month), and explicit note that seafaring vessel crew are governed by the separate Maritime Collective Bargaining Agreement (not covered by this handbook).
3. Remote_Work_and_Conduct_Policy.pdf: Hybrid policy (up to 2 remote days/week after 90-day probation, core hours 10:00-15:00 local time), home-office stipend (USD 600 one-time), expense reimbursement deadline (within 30 days of expenditure with itemized receipts), and strict IT/confidentiality rules (no personal email forwarding of HR or vessel records).
```

## Demo 2 — Ship Spares Procurement Assistant Synthesis Prompt
```text
Generate a realistic marine spare-parts procurement corpus:
1. spares_catalogue.csv: 24 marine spare parts with columns: part_no, part_name, category, vessel_class, unit_price_usd, stock_qty, vendor_id, lead_time_days, warehouse.
2. Approved_Vendors_Directory.pdf: Vendor profiles (VND-01 Nordic Marine Engineering, VND-02 Singapore Pump & Valve Co, VND-03 Rotterdam Propulsion Systems, VND-04 Busan Electrical Marine), volume discounts (5% for orders >= USD 10,000; 10% for >= USD 25,000), payment terms (Net 30 / Net 45), emergency air-freight surcharge (+18% expedited fee, cuts lead time by 50%), and warranty terms (12-24 months).
3. Procurement_SOP.pdf: Purchase Order approval thresholds (< USD 2,500 Superintendent; USD 2,500-15,000 Fleet Procurement Manager; > USD 15,000 VP Technical Operations), minimum quote rules (1 quote < USD 2,500; 3 competitive quotes >= USD 5,000 unless sole-source OEM waiver), critical vessel-off-hire (AOG/VOH) emergency process, and explicit refusal of customs brokerage legal advice or non-approved cash purchases.
```
