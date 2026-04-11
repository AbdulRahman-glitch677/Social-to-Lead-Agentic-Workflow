# Inflx AI Agent
**Social-to-Lead Agentic Workflow Assignment**



## What This Is

A conversational AI sales agent for a fictional SaaS platform for automated video editing tools. The agent handles product and pricing questions, detects when a user is ready to sign up, and collects their details to trigger a lead capture.

Built with LangGraph, LangChain, and LLaMA 3.3 70B via Groq.



## Project Structure


Inflx-agent/
├── knowledge_base/
│   └── autostream_kb.json     # Product knowledge base (pricing, policies, FAQs)
├── agent.py                   # Core agent logic (RAG, intent detection, lead capture)
├── run.py                     # Entry point — loads .env and starts the agent
├── requirements.txt           # Python dependencies
├── .env.example               # API key template
└── README.md




## How to Run Locally

**You'll need:** Python 3.9+, and a free Groq API key from [console.groq.com](https://console.groq.com)

### 1. Clone the repo


git clone https://github.com/YOUR_USERNAME/Social-to-Lead-Agentic-Workflow.git
cd Inflx-agent


### 2. Create a virtual environment


python -m venv venv
# Activate it
venv\Scripts\activate        # Windows
# OR
source venv/bin/activate     # Mac/Linux


### 3. Install dependencies


pip install numpy --only-binary=:all:
pip install langchain==0.3.7 --no-deps
pip install langgraph==0.2.28 langchain-core==0.3.15 python-dotenv==1.0.1 langsmith langchain-text-splitters SQLAlchemy aiohttp pydantic tenacity PyYAML jsonpatch packaging typing-extensions
pip install langchain-groq


> Note: `--only-binary=:all:` is required for numpy on Python 3.13+. Without it, pip tries to compile from source and fails.

### 4. Set your API key


cp .env.example .env


Open `.env` and add your Groq API key:

GROQ_API_KEY=your_key_here


### 5. Run


python run.py




## Architecture

I used LangGraph over AutoGen because this is a single-agent, linear workflow — the user asks questions, signals intent, provides their details, and the lead gets captured. LangGraph gives you explicit control over state transitions, which is exactly what's needed here. AutoGen is designed for multi-agent systems where agents communicate with each other, which is overkill for this use case.

State is managed through a typed `AgentState` dictionary that persists across conversation turns. It tracks intent (`casual`, `product_inquiry`, `high_intent`), the three lead fields (name, email, platform), and a `lead_captured` boolean to make sure the mock tool only fires once. LangGraph merges the updated state after each node, so nothing is lost between messages.

RAG is done by loading `servicehive_kb.json` at startup and injecting the full content into the system prompt. For a small, static knowledge base like this, that's enough. In production I'd replace this with FAISS or ChromaDB — embed the docs, store vectors, retrieve by similarity at runtime.

Intent detection combines keyword matching on the user's message with LLM reasoning guided by the system prompt. The lead capture tool only triggers after all three fields are confirmed. If something's missing, the agent keeps asking before calling `mock_lead_capture()`.



## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp:

**Step 1 — WhatsApp Business API**
Register on [Meta for Developers](https://developers.facebook.com/), create a WhatsApp Business app, and get a phone number and access token.

**Step 2 — Webhook endpoint**
Wrap the agent in a FastAPI server:


from fastapi import FastAPI, Request

app = FastAPI()

@app.post("/webhook")
async def webhook(request: Request):
    body = await request.json()
    user_message = body["entry"][0]["changes"][0]["value"]["messages"][0]["text"]["body"]
    sender_id = body["entry"][0]["changes"][0]["value"]["messages"][0]["from"]

    response = run_agent(sender_id, user_message)
    send_whatsapp_message(sender_id, response)
    return {"status": "ok"}


**Step 3 — Per-user session state**
The current in-memory state handles one session at a time. For WhatsApp with multiple users, move state to Redis keyed by `sender_id` so each user maintains their own conversation thread independently.

**Step 4 — Register and deploy**
Register your webhook URL in the Meta Developer Console and complete the GET challenge-response verification. Host on Railway, Render, or any server with HTTPS — Meta won't send messages to non-HTTPS endpoints.



## Example Conversation

You: hi tell me your pricing

Agent [PRODUCT_INQUIRY]: We have two plans: the Basic Plan is $29/month, which includes 10 videos per month, 720p resolution, and basic editing tools. The Pro Plan is $79/month, which offers unlimited videos, 4K resolution, AI captions, and advanced editing tools. Both plans have different support options, with the Pro Plan offering 24/7 support. Would you like to know more about our features or is there something specific you're looking for?

You: That sounds good, I want to try the Pro plan for my YouTube channel

Agent [HIGH_INTENT]: The Pro plan is a great choice for content creators, especially with the unlimited video editing and 4K resolution. We actually offer a 7-day free trial for the Pro plan, so you can try it out before committing. Since you're interested in signing up, can you please tell me your name?

You: Abdul Rahman

Agent [CASUAL]: Nice to meet you, Abdul Rahman. Now that I have your name, I'd like to collect your email address to get you set up with the Pro plan trial. What's your email address?

You: rahmanabdul45287@gmail.com

Agent [CASUAL]: I've got your email address, Abdul Rahman. Now, I just need to know which creator platform you'll be using AutoStream with - you mentioned YouTube, is that correct?

You: yes

==================================================
✅ LEAD CAPTURED SUCCESSFULLY
   Name     : Abdul Rahman
   Email    : rahmanabdul45287@gmail.com
   Platform : YouTube
==================================================


Agent [CASUAL]: So, to recap, I have: Name - Abdul Rahman, Email - rahmanabdul45287@gmail.com, and Platform - YouTube.  

🎉 You're all set! Our team will reach out to you shortly.  

✅ Lead has been successfully captured. Continuing conversation...

You: quit
Agent: Thanks for chatting! Goodbye. 👋

## Notes

- Gemini API free tier returns quota errors (`limit: 0`) in some regions. Switched to Groq which is free and works without billing. To swap back to Gemini or Claude, change the import and `llm` initialization in `agent.py` — about 4 lines.
- The Pydantic V1 deprecation warning on startup is a known LangChain 0.3.x + Python 3.13/3.14 compatibility issue. It doesn't affect anything.
