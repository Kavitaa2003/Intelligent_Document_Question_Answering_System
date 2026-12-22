"""Create the reproducible, manually authored fictional evaluation set (50 questions)."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
labels={p.stem.split("_")[0]:p.name+"::Lines 1-"+str(len(p.read_text(encoding="utf-8").splitlines())) for p in (root/"samples").glob("*.txt")}
# Each row: category, question, evidence documents, expected answer, exact key phrases.
rows=[
("direct","What is the refund request period?",["refund"],"30 calendar days after delivery",["30 calendar days"]),
("direct","What condition must returned goods meet?",["refund"],"Unused with the original invoice",["unused","original invoice"]),
("direct","Which products cannot be returned?",["refund"],"Personalized products",["personalized products"]),
("direct","Where are refund requests submitted?",["refund"],"Customer support portal",["customer support portal"]),
("direct","How long does standard shipping take?",["shipping"],"3 to 5 business days",["3 to 5 business days"]),
("direct","How are tracking details sent?",["shipping"],"Email after dispatch",["email"]),
("direct","On which day is delivery unavailable?",["shipping"],"Sundays",["sundays"]),
("direct","What is required for supplier onboarding?",["supplier"],"Valid GST identification number and signed service agreement",["gst identification number","signed service agreement"]),
("direct","What must the supplier invoice include?",["supplier"],"Purchase order number",["purchase order number"]),
("direct","What defects does the electronic warranty cover?",["warranty"],"Manufacturing defects",["manufacturing defects"]),
("direct","What is excluded from product warranty?",["warranty"],"Accidental damage and normal wear",["accidental damage","normal wear"]),
("direct","What evidence is required for warranty claims?",["warranty"],"Proof of purchase and serial number",["proof of purchase","serial number"]),
("direct","Who approves international trips?",["travel"],"Department head",["department head"]),
("direct","What is required for remote access?",["security"],"Multi-factor authentication",["multi-factor authentication"]),
("direct","How can a customer open a support case?",["support"],"Email or support portal",["email","support portal"]),
("paraphrase","How long do I have to get my money back after receiving an order?",["refund"],"30 calendar days",["30 calendar days"]),
("paraphrase","Where does my money go after a return is approved?",["refund"],"Original payment method",["original payment method"]),
("paraphrase","How much must I spend to avoid regular delivery fees?",["shipping"],"Above INR 2,000",["inr 2,000"]),
("paraphrase","How many holiday days does a worker receive each year?",["leave"],"18 paid annual leave days",["18"]),
("paraphrase","Can a staff member save vacation days for next year?",["leave"],"Up to 6 unused annual leave days",["6"]),
("paraphrase","When will a vendor receive money for an accepted bill?",["supplier"],"45 calendar days",["45 calendar days"]),
("paraphrase","Can I claim money back for work-related journeys?",["travel"],"Approved business travel expenses with receipts",["receipts"]),
("paraphrase","How long after a cyber problem should a worker notify the company?",["security"],"2 hours",["2 hours"]),
("paraphrase","When are helpdesk staff available during the week?",["support"],"Monday through Friday 9 AM to 6 PM IST",["monday through friday","9 am to 6 pm"]),
("paraphrase","What details help service staff identify my purchase?",["support"],"Order identification number",["order identification number"]),
("numeric","How long does it take for an approved refund to be credited?",["refund"],"7 business days",["7 business days"]),
("numeric","What does express shipping cost?",["shipping"],"INR 250",["inr 250"]),
("numeric","How many sick leave days are provided?",["leave"],"10 sick leave days",["10 sick leave days"]),
("numeric","What is the daily meal allowance cap?",["travel"],"INR 800",["inr 800"]),
("numeric","What is the minimum password length?",["security"],"12 characters",["12 characters"]),
("multi","Compare customer refund request deadline with supplier invoice payment deadline.",["refund","supplier"],"30 calendar days and 45 calendar days",["30 calendar days","45 calendar days"]),
("multi","State standard shipping duration and the electronic warranty period.",["shipping","warranty"],"3 to 5 business days and 12 months",["3 to 5 business days","12-month"]),
("multi","How many annual leave days are granted and what is the hotel reimbursement cap?",["leave","travel"],"18 days and INR 3,500",["18","inr 3,500"]),
("multi","What is the remote access requirement and how can support cases be opened?",["security","support"],"Multi-factor authentication; email or support portal",["multi-factor authentication","support portal"]),
("multi","What must returned goods include and what must a supplier invoice include?",["refund","supplier"],"Original invoice and purchase order number",["original invoice","purchase order number"]),
("multi","What is the express shipping cost and meal reimbursement cap?",["shipping","travel"],"INR 250 and INR 800",["inr 250","inr 800"]),
("multi","How long do urgent support requests take to receive a response, and when must security incidents be reported?",["support","security"],"2 business hours and 2 hours",["2 business hours","2 hours"]),
("multi","How early should leave requests be submitted and when must travel claims be submitted?",["leave","travel"],"5 working days and 15 calendar days",["5 working days","15 calendar days"]),
("multi","What is the warranty duration for replacement units and when do late delivery penalties apply to suppliers?",["warranty","supplier"],"90 days or remaining warranty; delay greater than 10 business days",["90-day","10 business days"]),
("multi","What must users submit for warranty claims and for travel reimbursement?",["warranty","travel"],"Proof of purchase, serial number, and receipts",["proof of purchase","serial number","receipts"]),
("unanswerable","Who is the chief executive officer?",[],"Not found",[]),
("unanswerable","What is the head office address?",[],"Not found",[]),
("unanswerable","What is the exchange conversion rate for USD?",[],"Not found",[]),
("unanswerable","What is the stock ticker symbol?",[],"Not found",[]),
("unanswerable","What is the marketing budget?",[],"Not found",[]),
("unanswerable","What is the exact refund amount for order 789?",[],"Not found",[]),
("unanswerable","What is the name of the cybersecurity manager?",[],"Not found",[]),
("unanswerable","How much does the CEO earn annually?",[],"Not found",[]),
("unanswerable","What is the international express delivery price?",[],"Not found",[]),
("unanswerable","What is the current warehouse inventory count?",[],"Not found",[])
]
data=[{"id":f"q{i:02}","category":category,"question":question,"evidence":[labels[k] for k in keys],"expected":answer,"key_phrases":phrases} for i,(category,question,keys,answer,phrases) in enumerate(rows,1)]
assert len(data)==50
(root/"datasets/questions.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print("Created 50 labeled questions.")
