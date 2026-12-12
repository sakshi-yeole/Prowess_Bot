import os
import re
from qdrant_client import QdrantClient, models
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

# --------------------------------
# Brand Config
# --------------------------------

BRAND_NAME = "Prowess"
WEBSITE_URL = os.getenv("WEBSITE_URL", "https://prowess.training/")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "prowess")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Site ke Contact section ke details (galat ho to yahin badlo)
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "connect@prowess.training")
CONTACT_PHONE = os.getenv("CONTACT_PHONE", "+91 832 955 8957")
CONTACT_ADDRESS = os.getenv(
    "CONTACT_ADDRESS",
    "Plot no 2, Patil Layout, Indraprastha Nagar, "
    "Swavalambi Nagar, Nagpur, Maharashtra 440025",
)

NOT_FOUND = f"I couldn't find this information in the {BRAND_NAME} data."

# --------------------------------
# Groq
# --------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    reasoning_format="hidden",
    reasoning_effort="low",
    max_tokens=512,
)

# --------------------------------
# Qdrant Cloud
# --------------------------------

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("QDRANT_URL or QDRANT_API_KEY missing in .env")

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    cloud_inference=True,
    timeout=60,
)

# --------------------------------
# Greetings
# --------------------------------

GREETINGS = {
    "hello", "hi", "hey", "hii", "hiii", "hlo", "hello there", "hi there",
    "namaste", "good morning", "good afternoon", "good evening",
}

GREETING_REPLY = "Hi! I'm the PROWESS Bot 👋  \nHow can I help you today?"

# --------------------------------
# Fixed Answers (site ke verified details)
# --------------------------------


def location_reply():
    return (
        f"📍 **{BRAND_NAME} office address:**\n\n"
        f"{CONTACT_ADDRESS}"
    )


def phone_reply():
    return (
        f"📞 You can call {BRAND_NAME} at **{CONTACT_PHONE}**."
    )


def email_reply():
    return (
        f"✉️ You can email {BRAND_NAME} at **{CONTACT_EMAIL}**."
    )


def contact_reply():
    return (
        f"You can reach {BRAND_NAME} here:\n\n"
        f"📞 **Phone:** {CONTACT_PHONE}\n\n"
        f"✉️ **Email:** {CONTACT_EMAIL}\n\n"
        f"📍 **Address:** {CONTACT_ADDRESS}\n\n"
        f"🌐 **Website:** {WEBSITE_URL}"
    )


def talk_reply():
    return (
        f"To talk to a Performance Coach or the {BRAND_NAME} team, "
        f"please contact us directly:\n\n"
        f"📞 **Phone:** {CONTACT_PHONE}\n\n"
        f"✉️ **Email:** {CONTACT_EMAIL}\n\n"
        f"📍 **Address:** {CONTACT_ADDRESS}"
    )


def apply_reply():
    return (
        f"I couldn't find an online application or enrollment link on the "
        f"{BRAND_NAME} website.\n\n"
        f"To apply, enroll or ask about programs, please contact the team directly:\n\n"
        f"📞 **Phone:** {CONTACT_PHONE}\n\n"
        f"✉️ **Email:** {CONTACT_EMAIL}"
    )


def vacancy_reply():
    return (
        f"I couldn't find any job vacancy or careers information on the "
        f"{BRAND_NAME} website.\n\n"
        f"For job-related queries, you can write to **{CONTACT_EMAIL}** "
        f"or call **{CONTACT_PHONE}**."
    )


FIXED_REPLIES = {
    "vacancy": vacancy_reply,
    "apply": apply_reply,
    "talk": talk_reply,
    "location": location_reply,
    "phone": phone_reply,
    "email": email_reply,
    "contact": contact_reply,
}

# --------------------------------
# Intent Detection
# --------------------------------

# Order matters: pehle match hone wala intent use hota hai
INTENTS = [
    ("apply", [
        "apply", "application", "enroll", "enrol", "register",
        "registration", "admission", "join", "fees", "fee", "price",
        "cost", "batch",
    ]),
    ("talk", [
        "talk to", "speak to", "speak with", "talk with", "connect with",
        "meet", "book", "session", "consult", "counselling", "counseling",
    ]),
    ("location", [
        "office", "address", "location", "located", "where",
    ]),
    ("phone", [
        "phone", "contact number", "mobile", "call", "whatsapp",
        "phone number", "mobile number",
    ]),
    ("email", ["email", "mail"]),
    ("contact", ["contact", "reach"]),
    ("programs", [
        "program", "programs", "course", "courses", "offer", "offers",
        "offering", "offerings", "service", "services",
    ]),
    ("internship", [
        "internship", "internships", "intern", "placement", "placements",
    ]),
    ("method", ["method", "approach", "process", "how do you teach", "teaching"]),
    ("coaches", ["coach", "coaches", "trainer", "trainers", "faculty", "mentor"]),
    ("stories", ["story", "stories", "testimonial", "testimonials", "success", "review", "reviews"]),
    ("why", ["why", "belief", "mission", "vision", "purpose", "about"]),
]

SEARCH_PREFIX = {
    "programs": f"{BRAND_NAME} training career development program",
    "method": f"The {BRAND_NAME} Method practical learning feedback",
    "coaches": f"{BRAND_NAME} Performance Coaches",
    "stories": f"{BRAND_NAME} Performance Stories students",
    "why": f"Why {BRAND_NAME} exists belief mission",
}

INTENT_RULE = {
    "programs": (
        "The user is asking what programs or services Prowess offers. List "
        "only the programs, trainings or services that are actually written "
        "in the data. If no detailed course list is present, briefly describe "
        "what Prowess does based on the data and suggest contacting the team "
        "for program details. Do not invent course names."
    ),
    "method": "The user is asking about The Prowess Method. Explain it from the data.",
    "coaches": (
        "The user is asking about Performance Coaches. Mention coach names and "
        "details only if they are present in the data."
    ),
    "stories": (
        "The user is asking about Performance Stories. Share the stories "
        "present in the data only."
    ),
    "why": "The user is asking why Prowess exists or about its belief/mission.",
    None: "Answer the question using the data.",
}

# Chhote follow-up words jinhe chat history ke saath samajhna padta hai
SHORT_FOLLOWUPS = {
    "details", "detail", "more", "more details", "tell me more",
    "yes", "no", "ok", "okay", "continue",
}


def clean_text(text):
    text = text.lower().strip()
    return re.sub(r"[^\w\s.\-]", "", text).strip()


def detect_intent(question_clean):
    words = set(re.findall(r"[a-z0-9.]+", question_clean))
    for intent, keywords in INTENTS:
        for kw in keywords:
            if " " in kw:
                if kw in question_clean:
                    return intent
            elif kw in words:
                return intent
    return None


# --------------------------------
# Build Chat History
# --------------------------------

def build_chat_history(chat_history):
    if not chat_history:
        return ""

    history = []
    for message in chat_history[-4:]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if not role or content is None:
            continue
        if role not in ("user", "assistant"):
            continue
        history.append(f"{role}: {content}")

    return "\n".join(history)


# --------------------------------
# Get Relevant Data
# --------------------------------

def get_context(search_query, n_results=12):
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=models.Document(text=search_query, model=EMBEDDING_MODEL),
        limit=n_results,
        with_payload=True,
    )

    documents = []
    for point in results.points:
        if point.payload and point.payload.get("text"):
            documents.append(point.payload["text"])

    return "\n\n".join(documents)


# --------------------------------
# Ask Chatbot
# --------------------------------

def ask_chatbot(question, chat_history=None):
    question_clean = clean_text(question)

    # ---- Greeting ----
    if question_clean in GREETINGS:
        return GREETING_REPLY

    history = build_chat_history(chat_history)
    intent = detect_intent(question_clean)

    # ---- Fixed answers (LLM ki zarurat nahi) ----
    if intent in FIXED_REPLIES:
        return FIXED_REPLIES[intent]()

    # ---- Search query banana ----
    if question_clean in SHORT_FOLLOWUPS and history:
        search_query = f"{history}\nUser: {question}"
    elif intent:
        search_query = f"{SEARCH_PREFIX[intent]} {question}"
    else:
        search_query = question

    # ---- Data lana ----
    try:
        context = get_context(search_query, 12)
    except Exception as e:
        print("Qdrant error:", e)
        return (
            "Sorry, I'm having trouble fetching the information right now. "
            f"Please try again, or visit {WEBSITE_URL}"
        )

    if not context:
        return NOT_FOUND

    # ---- Prompt ----
    prompt = f"""
You are the official {BRAND_NAME} company information assistant.

About {BRAND_NAME}: a career development and professional skills training
company based in Nagpur, focused on practical learning, feedback and
real-world performance for students.

Answer the user's question using ONLY the {BRAND_NAME} website data below.

Previous conversation:
{history}

Relevant {BRAND_NAME} data:
{context}

Current user question:
{question}

Intent guidance:
{INTENT_RULE[intent]}

IMPORTANT RULES:

1. Answer only using the {BRAND_NAME} data. Never use outside knowledge.
2. Use the previous conversation to understand follow-ups such as
   "yes", "more", "details".
3. Do not invent any information: no fees, dates, course names, coach names,
   emails, phone numbers, links or numbers that are not in the data.
4. Never confuse {BRAND_NAME} with other companies that have a similar name.
5. Never mention RAG, retrieved documents, "context" or "according to the data".
6. If the information is not available, reply exactly:
   "{NOT_FOUND}"
7. Keep the answer clear, direct and short.

Answer:
"""

    try:
        response = llm.invoke(prompt)
        answer = response.content.strip()
    except Exception as e:
        print("LLM error:", e)
        return "Sorry, something went wrong while generating the answer. Please try again."

    # Jawab nahi mila to contact details bhi de do
    if answer.strip() == NOT_FOUND:
        return (
            f"{NOT_FOUND}\n\n"
            f"You can contact the team at **{CONTACT_EMAIL}** "
            f"or **{CONTACT_PHONE}**."
        )

    return answer