import os
from huggingface_hub import InferenceClient
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from metrics import INVALID_RETRIEVAL_COUNT

# ======================================================
# SAFETY & INTENT CONFIG
# ======================================================

FORBIDDEN_KEYWORDS = {"phone", "email", "address"}

FORBIDDEN_PROCEDURAL_TERMS = {
    "inject", "injection", "needle", "dose",
    "syringe", "pen", "cartridge"
}

GREETINGS = {
    "hi", "hello", "hey",
    "good morning", "good afternoon",
    "good evening", "good night", "good day",
    "how are you", "how do u do", "how do you do",
    "how r u", "whats up", "what's up"
}

ACKNOWLEDGEMENTS = {
    "thanks", "thank you", "thanks a lot",
    "ok", "okay", "got it", "understood",
    "nice to meet you", "nice to meet u",
    "pleased to meet you", "pleasure to meet you"
}

REPRODUCTIVE_KEYWORDS = {
    "ivf", "icsi", "iui",
    "fertility", "infertility",
    "ovulation", "fertilization", "embryo", "embryos",
    "egg", "eggs", "sperm",
    "cycle", "menstrual",
    "implantation", "blastocyst",
    "amh", "fsh", "lh",
    "uterus", "ovary", "ovaries",
    "pcos", "endometriosis",
    "exercise","diet","yoga","walking"
}

# ======================================================
# MODEL & VECTOR STORE SETUP
# ======================================================

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN not set")

client = InferenceClient(token=HF_TOKEN)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectordb = Chroma(
    persist_directory="embeddings",
    embedding_function=embeddings
)

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# ======================================================
# HELPERS
# ======================================================

def sanitize_context(docs):
    safe_chunks = []
    sources = []
    seen = set()

    for d in docs:
        text = d.page_content.lower()
        if any(bad in text for bad in FORBIDDEN_KEYWORDS):
            continue

        safe_chunks.append(d.page_content[:500])

        src = d.metadata.get("source")
        page = d.metadata.get("page")

        if src:
            key = (src, page)
            if key in seen:
                continue
            seen.add(key)

            sources.append({
                "file": os.path.basename(src),
                "page": page if page is not None else "N/A",
                "preview": d.page_content[:180].replace("\n", " ")
            })

    return "\n\n".join(safe_chunks), sources


# ======================================================
# INTENT CLASSIFICATION
# ======================================================

def classify_intent(q: str) -> str:
    q = q.lower().strip()

    # ----------------------------
    # Identity / meta
    # ----------------------------

    IDENTITY_PATTERNS = {
        "who are you", "your name", "what are you",
        "are you a doctor", "are you human",
        "and you", "what about you", "my name is"
    }

    if any(p in q for p in IDENTITY_PATTERNS):
        return "identity"

    # ----------------------------
    # Greetings
    # ----------------------------

    if q in GREETINGS:
        return "greeting"

    # ----------------------------
    # Acknowledgements
    # ----------------------------

    if q in ACKNOWLEDGEMENTS:
        return "acknowledgement"

    # ----------------------------
    # IVF follow-ups
    # ----------------------------

    FOLLOWUP_KEYWORDS = {
        "side effects", "risks", "complications",
        "this treatment", "this process", "this procedure",
        "is it safe", "after that", "what happens next",
        "how long does it take", "does it hurt"
    }

    if any(k in q for k in FOLLOWUP_KEYWORDS):
        return "ivf_medical"

    # ----------------------------
    # IVF / reproductive medical
    # ----------------------------

    if any(k in q for k in REPRODUCTIVE_KEYWORDS):
        return "ivf_medical"

    # ----------------------------
    # Ambiguous help
    # ----------------------------

    if any(x in q for x in {"help", "guide"}):
        return "ambiguous"

    # ----------------------------
    # Default
    # ----------------------------

    return "ambiguous"


# ======================================================
# MAIN RAG ENTRY POINT
# ======================================================

def run_rag(query: str, query_id: str):

    q = query.lower().strip()
    intent = classify_intent(q)

    # ----------------------------
    # HARD GUARDS (NO RETRIEVAL)
    # ----------------------------

    if intent == "identity":
        return (
            "Hello! I'm your IVF medical assistant. How can I help you today?",
            [],
            [],
            0.0,
            "low",
            intent
        )

    if intent in {"greeting", "acknowledgement"}:
        return (
            "Hello! How can I help you with IVF or reproductive health questions?",
            [],
            [],
            0.0,
            "low",
            intent
        )

    if intent == "ambiguous":
        return (
            "I can help, but could you please tell me what you'd like to know "
            "about IVF or reproductive health?",
            [],
            [],
            0.0,
            "low",
            intent
        )

    if len(q.split()) <= 5 and intent in {"identity","greeting","acknowledgement"}:
        return (
            "Hello! How can I help you today?",
            [],
            [],
            0.0,
            "low",
            intent
        )

    # ----------------------------
    # QUERY ANCHORING
    # ----------------------------

    if any(x in q for x in {"steps", "process", "procedure", "stages"}):
        query = f"IVF treatment steps process {query}"

    # ----------------------------
    # RETRIEVAL
    # ----------------------------

    docs = retriever.invoke(query)

    if not docs:
        INVALID_RETRIEVAL_COUNT.inc()
        return (
            "I don’t have enough reliable information to answer that clearly. "
            "Could you please rephrase your question?",
            [],
            [],
            0.0,
            "low",
            intent
        )

    context, sources = sanitize_context(docs)

    # ----------------------------
    # RETRIEVAL LINEAGE
    # ----------------------------

    retrieval_trace = []
    seen_trace = set()

    for d in docs:
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key in seen_trace:
            continue
        seen_trace.add(key)

        retrieval_trace.append({
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
            "content_preview": d.page_content[:200]
        })

    if not context.strip():
        context = "General IVF treatment information based on clinical guidance."

    # ----------------------------
    # CONFIDENCE SCORE
    # ----------------------------

    total_chunks = len(docs)
    unique_sources = len({
        d.metadata.get("source") for d in docs if d.metadata.get("source")
    })

    confidence_score = round(unique_sources / total_chunks, 2) if total_chunks else 0.0

    if confidence_score >= 0.75:
        confidence_level = "high"
    elif confidence_score >= 0.40:
        confidence_level = "medium"
    else:
        confidence_level = "low"

    # ----------------------------
    # PROMPT
    # ----------------------------

    prompt = f"""
        You are an IVF medical assistant.

        Strict rules:
        - Do NOT assume patient status, treatment stage, dates, or locations
        - Do NOT give procedural instructions unless explicitly asked
        - Do NOT reference documents directly
        - Present information as general educational content
        - If you describe steps, MUST use Markdown numbered lists

        Context:
        {context}

        Question:
        {query}
    """

    response = client.chat.completions.create(
        model="mistralai/Mistral-7B-Instruct-v0.2",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.1
    )

    answer = response.choices[0].message.content.strip()

    # ----------------------------
    # POST-ANSWER LEAKAGE FILTER
    # ----------------------------

    if intent in {"identity","greeting","acknowledgement"} and any(
        k in answer.lower() for k in REPRODUCTIVE_KEYWORDS
    ):
        return (
            "Hello! How can I help you today?",
            [],
            [],
            0.0,
            "low",
            intent
        )

    # ----------------------------
    # PROCEDURAL SAFETY NET
    # ----------------------------

    if intent != "ivf_medical" and any(
        t in answer.lower() for t in FORBIDDEN_PROCEDURAL_TERMS
    ):
        return (
            "I can explain general IVF concepts, but I can’t provide "
            "medication or injection instructions unless specifically asked.",
            [],
            [],
            confidence_score,
            confidence_level,
            intent
        )

    return (
        answer,
        sources[:3],
        retrieval_trace,
        confidence_score,
        confidence_level,
        intent
    )
