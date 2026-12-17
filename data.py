"""Data for the Mama Chidi Kitchen semantic search task.

All text is lowercase and contains no punctuation.
"""

FAQS = [
    {
        "id": "faq_01",
        "category": "delivery",
        "text": "we deliver jollof rice and other meals across enugu within one hour using our dispatch riders",
    },
    {
        "id": "faq_02",
        "category": "payment",
        "text": "you can pay with cash bank transfer or pos card when your food arrives",
    },
    {
        "id": "faq_03",
        "category": "menu",
        "text": "our menu has jollof rice fried rice egusi soup pounded yam and grilled chicken",
    },
    {
        "id": "faq_04",
        "category": "hours",
        "text": "we are open every day from eight in the morning until ten at night",
    },
    {
        "id": "faq_05",
        "category": "location",
        "text": "our kitchen is at twelve ogui road near the market in enugu",
    },
    {
        "id": "faq_06",
        "category": "booking",
        "text": "you should place large party orders at least two days before your event",
    },
    {
        "id": "faq_07",
        "category": "allergies",
        "text": "tell us about any food allergy before you order and we will avoid that ingredient",
    },
    {
        "id": "faq_08",
        "category": "packaging",
        "text": "every takeaway meal comes in a sealed microwave safe pack with cutlery",
    },
    {
        "id": "faq_09",
        "category": "catering",
        "text": "we cater weddings birthdays and office parties with a minimum of fifty plates",
    },
    {
        "id": "faq_10",
        "category": "refunds",
        "text": "if your order arrives cold or damaged call us within thirty minutes for a refund or replacement",
    },
]

BACKGROUND_SENTENCES = [
    "our dispatch riders have hot meals brought to your door in less than an hour",
    "you can settle your bill with cash transfer or card when the food reaches you",
    "we cook jollof rice swallow and chicken for lunch and dinner",
    "the kitchen opens at eight in the morning and closes at ten at night every day",
    "find our kitchen beside the main market on ogui road in enugu",
    "book your party food at least two days early so we can prepare enough",
    "warn us if any ingredient can make you sick so we keep it out of your plate",
    "every takeaway meal is packed in a tight container with spoon and fork",
]

# Customer questions used in Task 3.
# Q1, Q2, Q3 and Q4 contain no important word in common with their expected FAQ.
TEST_QUESTIONS = [
    {
        "question": "how do i get food brought to my door",
        "expected_faq": "faq_01",
    },
    {
        "question": "how can i settle my bill",
        "expected_faq": "faq_02",
    },
    {
        "question": "what do you cook for lunch and dinner",
        "expected_faq": "faq_03",
    },
    {
        "question": "my food reached me spoilt what do i do",
        "expected_faq": "faq_10",
    },
]

# Extra queries used only to calibrate / demonstrate the "not sure" distance limit.
OUT_OF_SCOPE_QUESTIONS = [
    "do you sell car tyres and engine oil",
    "what is the price of a laptop",
    "can i open a savings account with your bank",
]
