from Day9.llm_client import ask
 
review = "This laptop is fast and the screen is gorgeous, but the battery dies too quickly."
 
print("step 1: extract the complaint")
complaint = ask("Extract only the negative point from this review, one sentence.", review)
print(complaint)
 
print("step 2: use the step1's output to draft a reply")
reply = ask("you are customer support. Write a short, apologetic reply addressing the complaint.", complaint)
 
 
print(reply)