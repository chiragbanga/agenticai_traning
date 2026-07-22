import re
 
raw_page_text ="""
CONFIDENTIAL - Internal Use Only
Page 4 of 12
 
Employees are entitled to 15 days of paid leave per calender year.
Leave requests must be submitted at least 2 weeks in advance.
 
Acme Corp HR Handbook 2026
"""
 
def clean_text(text):
    text = re.sub(r"CONFIDENTIAL.*\n","", text)
    text = re.sub(r"Page \d+ of \d+","", text)
    text = re.sub(r"Acme Corp HR Handbook \d{4}","", text)
    text = re.sub(r"\n\s*\n+","\n", text)
    return text.strip()
 
cleaned = clean_text(raw_page_text)
print("cleaned text")
print(cleaned)
 
document_record ={
    "text":cleaned,
    "source":"HR_Handbook_2026.pdf",
    "page": 4,
    "section": "Leave Policy",
    "date_ingested": "2026-07-01",
}
 
print("document record (text + metadata)")
print(document_record)