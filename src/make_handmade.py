import json

EMAILS = [
 "SUBJECT: Invoice for November|CONTENT: Hi Sara, please find the invoice for November attached. Kindly transfer the amount of $1,250 by the 15th and send me the receipt once it is done.",
 "SUBJECT: Payment received|CONTENT: We have received your payment of $89.50. Thank you! Please keep this email for your records.",
 "SUBJECT: Your booking is confirmed|CONTENT: Your hotel booking for 12 to 14 January is confirmed. Please bring a valid ID at check-in and let us know if you need an early arrival.",
 "SUBJECT: Withdrawal method|CONTENT: Hi Ali, you have $0.00 in your balance. Please add a withdrawal method so you can receive your earnings. Click the button below to get started.",
 "SUBJECT: Can you review this?|CONTENT: Hi, could you please review the attached report and send me your comments by Friday? Let me know if anything is unclear.",
 "SUBJECT: Meeting tomorrow|CONTENT: Reminder: our meeting is tomorrow at 10 AM in Room 204. Please bring your laptop and reply to confirm you can attend.",
 "SUBJECT: Password reset|CONTENT: We received a request to reset your password. Click the link below within 24 hours to choose a new one. If you did not request this, please ignore this email.",
 "SUBJECT: Order shipped|CONTENT: Your order #48213 has shipped and will arrive on Thursday. Please make sure someone is home to sign for the package.",
 "SUBJECT: Interview schedule|CONTENT: Dear Ms. Khan, your interview is on Tuesday at 11 AM. Please arrive ten minutes early and bring a copy of your CV.",
 "SUBJECT: Rent reminder|CONTENT: Hi, this is a friendly reminder that rent of $900 is due on the 1st. Please send the payment to the usual account and confirm once it is sent.",
 "SUBJECT: Flight itinerary|CONTENT: Your flight departs on Monday at 6:40 AM. Please check in online 24 hours before and remember to bring your passport.",
 "SUBJECT: Subscription renewal|CONTENT: Your subscription will renew on the 5th for $14.99. If your card details have changed, please update them in your account settings.",
 "SUBJECT: Assignment deadline|CONTENT: Dear students, please submit Assignment 2 on Google Classroom before Friday midnight. Late submissions will lose 10 percent per day.",
 "SUBJECT: Dinner on Saturday?|CONTENT: Hey, are you free on Saturday evening? Please let me know if you want me to cook, and bring the board game you mentioned.",
 "SUBJECT: Refund processed|CONTENT: Your refund of $45.00 has been processed and should appear in your account in 3 to 5 working days. No further action is needed.",
 "SUBJECT: Team update|CONTENT: Hi team, notes from today's call are below. Hamza will update the report and Zainab will test the demo. Please tell me if I missed anything.",
 "SUBJECT: Library reminder|CONTENT: Your borrowed book is overdue. Please return it to the main desk by Monday to avoid a fine, or renew it online.",
 "SUBJECT: Server maintenance|CONTENT: Our servers will be offline on Sunday from 2 AM to 4 AM. Please save your work beforehand and do not start long jobs during this window.",
 "SUBJECT: Parcel delivery|CONTENT: Your parcel will arrive tomorrow between 10 AM and 2 PM. If you will be away, please reply to reschedule the delivery.",
 "SUBJECT: Quote request|CONTENT: Hello, could you send me a quote for 20 printed brochures? Please include the delivery cost and the expected date.",
 "SUBJECT: Salary slip|CONTENT: Hi, your salary slip for November is attached. Please check the details and contact HR within a week if anything looks wrong.",
 "SUBJECT: Conference registration|CONTENT: Your registration for the conference is complete. Please download your badge from the link below and bring it with you on the first day.",
 "SUBJECT: Lab safety|CONTENT: All students must wear lab coats and goggles during practical sessions. Please sign the safety form and return it to your instructor.",
 "SUBJECT: Thanks for your help|CONTENT: Thank you so much for helping with the presentation. Please send me the final slides when you get a chance, and remind me to return your charger.",
 "SUBJECT: Bank alert|CONTENT: Your debit card ending 4411 was used for a purchase of $32.10 at a grocery store. If you do not recognise this transaction, please contact your bank.",
 "SUBJECT: Tickets|CONTENT: Here is a link to your tickets for Saturday. Please arrive 30 minutes before the show and keep the QR code ready on your phone.",
 "SUBJECT: Feedback on draft|CONTENT: I read your draft and I like the structure. Please add more detail to the second section and fix the references before sending it to the committee.",
 "SUBJECT: Volunteer sign-up|CONTENT: We still need volunteers for Saturday's cleanup. Please reply with your name and preferred time, and wear comfortable shoes.",
 "SUBJECT: Warranty|CONTENT: Your laptop warranty expires next month. If you want to extend it, please reply to this email and we will send you the options.",
 "SUBJECT: Course registration|CONTENT: Registration for next semester is open. Log in to the portal, select your courses and submit the form before the deadline.",
]

with open("data/handmade_harmless.jsonl", "w", encoding="utf-8") as f:
    for t in EMAILS:
        f.write(json.dumps({"text": t, "label": 0, "source": "handmade"}) + "\n")
print(len(EMAILS), "emails written")