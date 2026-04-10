import os
import json
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq

# ─────────────────────────────────────────────
# 1. LOAD KNOWLEDGE BASE (RAG)
# ─────────────────────────────────────────────

def load_knowledge_base(path: str = "knowledge_base/autostream_kb.json") -> str:
    with open(path, "r") as f:
        data = json.load(f)

    kb_text = f"Company: {data['company']}\nDescription: {data['description']}\n\n"

    kb_text += "=== PRICING PLANS ===\n"
    for plan in data["plans"]:
        kb_text += f"\n{plan['name']} - {plan['price']}\n"
        for feature in plan["features"]:
            kb_text += f"  - {feature}\n"

    kb_text += "\n=== COMPANY POLICIES ===\n"
    for policy in data["policies"]:
        kb_text += f"  - {policy}\n"

    kb_text += "\n=== FAQs ===\n"
    for faq in data["faqs"]:
        kb_text += f"Q: {faq['question']}\nA: {faq['answer']}\n\n"

    return kb_text


KNOWLEDGE_BASE = load_knowledge_base()


# ─────────────────────────────────────────────
# 2. MOCK LEAD CAPTURE TOOL
# ─────────────────────────────────────────────

def mock_lead_capture(name: str, email: str, platform: str):
    print("\n" + "="*50)
    print("✅ LEAD CAPTURED SUCCESSFULLY")
    print(f"   Name     : {name}")
    print(f"   Email    : {email}")
    print(f"   Platform : {platform}")
    print("="*50 + "\n")
    return f"Lead captured successfully: {name}, {email}, {platform}"


# ─────────────────────────────────────────────
# 3. STATE DEFINITION
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[List, add_messages]
    intent: str                  # casual | product_inquiry | high_intent
    lead_name: str
    lead_email: str
    lead_platform: str
    lead_captured: bool
    collecting_lead: bool


# ─────────────────────────────────────────────
# 4. LLM SETUP
# ─────────────────────────────────────────────

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ.get("GROQ_API_KEY"),
    temperature=0.3
)


# ─────────────────────────────────────────────
# 5. SYSTEM PROMPT
# ─────────────────────────────────────────────

SYSTEM_PROMPT = f"""You are an AI sales agent for AutoStream, a SaaS platform for automated video editing.

Use ONLY the following knowledge base to answer product/pricing questions:

{KNOWLEDGE_BASE}

---

YOUR BEHAVIOR RULES:

1. INTENT CLASSIFICATION:
   - If the user is just saying hi or chatting casually → respond warmly, short reply.
   - If the user asks about product, pricing, features, policies → answer from the knowledge base only.
   - If the user shows HIGH INTENT (says things like "I want to sign up", "I want to try", "I'm interested in buying", "let's do it", "sounds good I want the pro plan") → acknowledge their interest and start collecting their info.

2. LEAD COLLECTION (only when high intent is detected):
   - First ask for their Name.
   - After getting name, ask for Email.
   - After getting email, ask for Creator Platform (YouTube, Instagram, TikTok, etc.).
   - Collect ONE piece of info per message. Do NOT ask for all at once.
   - Once you have all three, say: "LEAD_READY: [name] | [email] | [platform]" at the END of your message.

3. IMPORTANT:
   - Do NOT hallucinate features or pricing not in the knowledge base.
   - Do NOT ask for lead info unless the user shows clear high intent.
   - Be conversational, friendly, and professional.
   - Keep responses concise (2-4 sentences max unless explaining pricing).
"""


# ─────────────────────────────────────────────
# 6. AGENT NODE
# ─────────────────────────────────────────────

def agent_node(state: AgentState) -> AgentState:
    messages = state["messages"]

    # Build message list for LLM
    llm_messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm.invoke(llm_messages)
    response_text = response.content

    # ── Detect if LLM signaled lead ready ──
    lead_captured = state.get("lead_captured", False)
    lead_name = state.get("lead_name", "")
    lead_email = state.get("lead_email", "")
    lead_platform = state.get("lead_platform", "")

    if "LEAD_READY:" in response_text and not lead_captured:
        try:
            lead_part = response_text.split("LEAD_READY:")[1].strip().split("\n")[0]
            parts = [p.strip() for p in lead_part.split("|")]
            if len(parts) == 3:
                lead_name, lead_email, lead_platform = parts
                mock_lead_capture(lead_name, lead_email, lead_platform)
                lead_captured = True
                # Clean the signal from visible response
                response_text = response_text.split("LEAD_READY:")[0].strip()
                response_text += "\n\n🎉 You're all set! Our team will reach out to you shortly."
        except Exception as e:
            print(f"[Lead parsing error]: {e}")

    # ── Simple intent detection from latest user message ──
    latest_user_msg = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            latest_user_msg = msg.content.lower()
            break

    high_intent_keywords = ["sign up", "try", "buy", "purchase", "subscribe", "want the pro",
                             "want the basic", "interested in buying", "sounds good", "let's do it",
                             "i want to", "i'd like to", "get started"]
    product_keywords = ["price", "pricing", "plan", "feature", "cost", "refund", "support",
                        "resolution", "video", "4k", "720p", "policy", "cancel"]

    if any(kw in latest_user_msg for kw in high_intent_keywords):
        intent = "high_intent"
    elif any(kw in latest_user_msg for kw in product_keywords):
        intent = "product_inquiry"
    else:
        intent = "casual"

    return {
        "messages": [AIMessage(content=response_text)],
        "intent": intent,
        "lead_name": lead_name,
        "lead_email": lead_email,
        "lead_platform": lead_platform,
        "lead_captured": lead_captured,
        "collecting_lead": state.get("collecting_lead", False)
    }


# ─────────────────────────────────────────────
# 7. BUILD LANGGRAPH
# ─────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.set_entry_point("agent")
    graph.add_edge("agent", END)
    return graph.compile()


# ─────────────────────────────────────────────
# 8. MAIN CONVERSATION LOOP
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  Inflx Agent — Powered by ServiceHive")
    print("  Type 'exit' to quit.")
    print("="*60 + "\n")

    app = build_graph()

    state: AgentState = {
        "messages": [],
        "intent": "casual",
        "lead_name": "",
        "lead_email": "",
        "lead_platform": "",
        "lead_captured": False,
        "collecting_lead": False
    }

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Agent: Thanks for chatting! Goodbye. 👋")
            break
        if not user_input:
            continue

        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]
        result = app.invoke(state)
        state.update(result)

        # Get latest AI message
        ai_response = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage):
                ai_response = msg.content
                break

        print(f"\nAgent [{state['intent'].upper()}]: {ai_response}\n")

        if state.get("lead_captured"):
            print("✅ Lead has been successfully captured. Continuing conversation...\n")


if __name__ == "__main__":
    main()
