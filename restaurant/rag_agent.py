import os, re, time, uuid, json, logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union

import streamlit as st
import stripe
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from google.cloud import firestore

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_firestore import FirestoreChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("restaurantgpt")

_use_rapidfuzz = False
rf_process = None
rf_fuzz = None
fz_process = None
try:
    from rapidfuzz import process as _rf_process
    from rapidfuzz import fuzz as _rf_fuzz
    rf_process = _rf_process
    rf_fuzz = _rf_fuzz
    _use_rapidfuzz = True
except Exception:
    try:
        from fuzzywuzzy import process as _fz_process
        fz_process = _fz_process
        _use_rapidfuzz = False
    except Exception:
        fz_process = None

load_dotenv()
stripe.api_key = os.getenv("STRIPE_API_KEY")
assert stripe.api_key, "STRIPE_API_KEY is not set"
CURRENCY = os.getenv("STRIPE_CURRENCY", "eur")

CURRENCY_SYMBOL = {"eur": "€", "usd": "$", "hrk": "kn"}.get(CURRENCY.lower(), CURRENCY.upper())
def fmt_money(amount: float) -> str:
    try:
        return f"{CURRENCY_SYMBOL}{float(amount):.2f}"
    except Exception:
        return f"{CURRENCY_SYMBOL}{amount}"

try:
    with open("product_price_id_mapping.json", "r", encoding="utf-8") as f:
        PRODUCT_PRICE_ID_MAPPING: Dict[str, str] = json.load(f)
except FileNotFoundError:
    PRODUCT_PRICE_ID_MAPPING = {}
try:
    with open("menu_prices.json", "r", encoding="utf-8") as f:
        MENU_PRICES: Dict[str, float] = json.load(f)
except FileNotFoundError:
    MENU_PRICES = {}

PROJECT_ID = os.getenv("GCP_PROJECT", "langchain-f849f")
CHAT_COLLECTION = "chat_history"
ORDERS_COLLECTION = "orders"
METRICS_COLLECTION = "metrics"

@st.cache_resource
def init_firestore():
    return firestore.Client(project=PROJECT_ID)

client = init_firestore()

@st.cache_resource
def generate_session_id():
    return str(uuid.uuid4())

if "SESSION_ID" not in st.session_state:
    st.session_state["SESSION_ID"] = generate_session_id()
SESSION_ID = st.session_state["SESSION_ID"]

@st.cache_resource
def init_chat_history():
    return FirestoreChatMessageHistory(
        session_id=SESSION_ID, collection=CHAT_COLLECTION, client=client
    )
chat_history = init_chat_history()

def _paths():
    cur = os.path.dirname(os.path.abspath(__file__))
    db_dir = os.path.join(cur, "db")
    return os.path.join(cur, "database"), os.path.join(db_dir, "chroma_db")

def build_vector_store():
    database_dir, persistent_directory = _paths()
    if not os.path.exists(database_dir):
        raise FileNotFoundError(f"Missing database dir: {database_dir}")
    docs_all = []
    for fname in os.listdir(database_dir):
        if fname.endswith(".txt"):
            loader = TextLoader(os.path.join(database_dir, fname), encoding="utf-8")
            docs = loader.load()
            for d in docs:
                d.metadata = {"source": fname}
                docs_all.append(d)
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=100)
    chunks = splitter.split_documents(docs_all)
    emb = MistralAIEmbeddings(model="mistral-embed")
    return Chroma.from_documents(chunks, emb, persist_directory=persistent_directory)

@st.cache_resource
def init_vector_store():
    database_dir, persistent_directory = _paths()
    if not os.path.exists(persistent_directory):
        return build_vector_store()
    emb = MistralAIEmbeddings(model="mistral-embed")
    return Chroma(persist_directory=persistent_directory, embedding_function=emb)

db = init_vector_store()
base_retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 6})

@st.cache_resource
def init_llm():
    return ChatMistralAI(model="open-mistral-7b", temperature=0.2, max_retries=4)
llm = init_llm()

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You help reformulate user questions for a Croatian restaurant.\n"
     "Given chat history and the latest user turn, rewrite the query as a standalone search query.\n"
     "Do NOT answer; only rewrite (or return as-is if already standalone)."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])
history_aware_retriever = create_history_aware_retriever(llm, base_retriever, contextualize_q_prompt)

qa_system = (
    "You answer ONLY using the provided restaurant menu/context. "
    "If the answer is not explicitly in the context, say you don’t have that info. "
    "Never invent dishes, prices, or preparation steps; never output cooking recipes. "
    "Be concise.\n\n{context}"
)
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])
qa_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

SUPPORTED_LANGS = {"hr","en","fr","it"}
HR_WORDS = {'želim','naručiti','salata','juha','dostavi','adresa','račun','hvala'}
EN_WORDS = {'order','please','thanks','salad','soup','address','pay','card','cash'}
FR_WORDS = {'bonjour','merci','salade','adresse','payer','carte','espèces'}
IT_WORDS = {'ciao','grazie','insalata','indirizzo','pagare','carta','contanti'}

def detect_lang(text: str) -> str:
    t = text.lower()
    scores = {
        "hr": sum(1 for w in HR_WORDS if w in t),
        "en": sum(1 for w in EN_WORDS if w in t),
        "fr": sum(1 for w in FR_WORDS if w in t),
        "it": sum(1 for w in IT_WORDS if w in t),
    }
    return max(scores, key=scores.get) if any(scores.values()) else "en"

def translate(text: str, source: str, target: str) -> str:
    if source == target:
        return text
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are a precise translator. Translate from {source} to {target}. Keep formatting."),
        ("human", "{text}")
    ])
    chain = prompt | llm
    return chain.invoke({"text": text}).content.strip()

class OrderItem(BaseModel):
    name: str
    quantity: int
    price_per_item: float
    customizations: List[str] = Field(default_factory=list)

class ConversationMemory(BaseModel):
    delivery_address: str = ""
    address_valid: bool = False
    address_city: str = ""
    postal_code: str = ""
    phone_number: str = ""
    payment_method: str = ""
    order_items: List[OrderItem] = Field(default_factory=list)
    total_price: float = 0.0
    payment_link: str = ""
    stripe_session_id: str = ""
    language: str = "en"
    last_intent: Optional[str] = None
    awaiting_confirmation: bool = False
    conversation_context: str = ""
    order_id: Optional[str] = None
    order_status: str = "draft"

    def add_item(self, item: OrderItem):
        for ex in self.order_items:
            if ex.name.lower() == item.name.lower():
                ex.quantity += item.quantity
                for c in item.customizations:
                    if c not in ex.customizations:
                        ex.customizations.append(c)
                self.calculate_total()
                return
        self.order_items.append(item)
        self.calculate_total()

    def remove_item(self, name: str) -> bool:
        before = len(self.order_items)
        self.order_items = [i for i in self.order_items if i.name.lower() != name.lower()]
        if len(self.order_items) < before:
            self.calculate_total()
            return True
        return False

    def calculate_total(self):
        self.total_price = sum(i.quantity * i.price_per_item for i in self.order_items)

    def as_order_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "status": self.order_status,
            "items": [i.model_dump() for i in self.order_items],
            "total": self.total_price,
            "address": self.delivery_address,
            "address_valid": self.address_valid,
            "address_city": self.address_city,
            "postal_code": self.postal_code,
            "phone_number": self.phone_number,
            "payment_method": self.payment_method,
            "payment_link": self.payment_link,
            "stripe_session_id": self.stripe_session_id,
            "currency": CURRENCY,
            "session_id": SESSION_ID,
            "updated_at": datetime.utcnow().isoformat(),
        }

def ensure_order(memory: ConversationMemory):
    if memory.order_id:
        return memory.order_id
    oid = str(uuid.uuid4())
    memory.order_id = oid
    doc_ref = client.collection(ORDERS_COLLECTION).document(oid)
    doc_ref.set({
        **memory.as_order_dict(),
        "created_at": datetime.utcnow().isoformat(),
    })
    log.info(f"Order created: {oid}")
    return oid

def save_order(memory: ConversationMemory):
    if not memory.order_id:
        return ensure_order(memory)
    doc_ref = client.collection(ORDERS_COLLECTION).document(memory.order_id)
    doc_ref.set(memory.as_order_dict(), merge=True)
    log.info(f"Order saved: {memory.order_id} | status={memory.order_status} | total={memory.total_price}")
    return memory.order_id

NOISE_TAIL = ["to my order","please","molim","hvala","thanks","thank you","for me","for 1","for one"]
MEAT_WORDS = {"beef","chicken","pork","ham","prosciutto","sausage","kulen","bacon","drumstick","thigh","medallions","steak","ribs","meat"}

ALIASES: Dict[str, List[str]] = {
    "Grilled Beef Steak": ["steak","beef steak","grilled steak","biftek","odrezak","juneći odrezak"],
    "Pommes Frites": ["fries","pommes","chips","krumpirići","pomfrit","pom frit"],
    "Baked Potatoes": ["baked potatoes","pečeni krumpir","pečeni krumpiri","baked potato"],
    "Flatbread": ["flatbread","lepinja","somun","pita bread"],
    "Shopska Salad": ["shopska","šopska","šopska salata"],
    "Seasonal Salad": ["seasonal salad","sezonska salata","sezonska"],
    "Rocket and Cherry Tomatoes": ["rocket salad","rukola salata","rukola","rocket and cherry tomatoes"],
    "PODROOM Platter": ["podroom platter","mixed grill","miješano meso","plata","podroom plata","platter podroom"],
    "Platter for Two": ["platter for two","cold platter","hladno predjelo"],
    "BBQ Ribs": ["ribs","bbq ribs","rebarca","svinjska rebra"],
    "Podroom": ["podroom pizza","podroom pizza pie"],
}

CATEGORY_SYNONYMS: Dict[str, List[str]] = {
    "SALADS": ["salad","salads","salata","salate"],
    "PIZZAS": ["pizza","pizzas","pizze"],
    "BURGERS": ["burger","burgers"],
    "SIDE DISHES": ["sides","side","prilog","prilozi","side dishes"],
    "SOUP": ["soup","juha"],
    "HOT APPETIZERS": ["hot appetizer","hot appetizers"],
    "COLD APPETIZERS": ["cold appetizer","cold appetizers"],
    "DESSERTS": ["dessert","desserts","deserti","desserts menu"],
    "LESKOVAC GRILL SPECIALTIES": ["grill","leskovac","roštilj"],
}

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    for tail in NOISE_TAIL:
        s = re.sub(rf"\b{re.escape(tail)}\b", "", s).strip()
    return re.sub(r"\s+", " ", s)

def extract_category_sections(menu_context: str, allow: List[str]) -> List[Tuple[str, List[Tuple[str,str,str]]]]:
    sections = []
    buf_cat, buf_lines = None, []
    lines = [ln.rstrip() for ln in menu_context.splitlines()]

    def flush():
        nonlocal buf_cat, buf_lines, sections
        if not buf_cat:
            buf_lines = []
            return
        items: List[Tuple[str,str,str]] = []

        joined = " ".join([ln.strip() for ln in buf_lines if ln.strip()])
        parts = re.split(r"\bDish name:\s*", joined)
        for p in parts[1:]:
            m = re.match(r"([^:]+?)\s+Description:\s*(.+?)\s+Price:\s*([^ ]+)", p)
            if m:
                items.append((m.group(1).strip(), m.group(2).strip(), m.group(3).strip()))

        if not items:
            for ln in buf_lines:
                if not ln.strip():
                    continue
                if ln.strip().upper() in CATEGORY_SYNONYMS.keys() or ln.strip().startswith("FOOD CATEGORY"):
                    continue
                name = ln.split("—")[0].strip() if "—" in ln else ln.split(" - ")[0].strip()
                desc = ""
                if "—" in ln:
                    parts2 = [p.strip() for p in ln.split("—")]
                    if len(parts2) > 1:
                        desc = " — ".join(parts2[1:-1]) if len(parts2) > 2 else parts2[1]
                price_match = re.search(r"(\d+[.,]\d+)", ln)
                price = price_match.group(1) if price_match else ""
                if name and (desc or price):
                    items.append((name, desc, price))

        if items:
            sections.append((buf_cat, items))
        buf_cat, buf_lines = None, []

    allow_upper = {a.upper() for a in allow}
    for ln in lines:
        stripped = ln.strip()
        m = re.match(r"FOOD CATEGORY:\s*(.+)", stripped, flags=re.I)
        is_header = False
        cat_name = None
        if m:
            cat_name = m.group(1).strip()
            is_header = True
        else:
            up = stripped.upper()
            if up in CATEGORY_SYNONYMS.keys():
                cat_name = stripped
                is_header = True
        if is_header:
            if buf_cat is not None:
                flush()
            buf_cat = cat_name if (not allow or (cat_name and cat_name.upper() in allow_upper)) else None
        else:
            if buf_cat is not None:
                buf_lines.append(ln)

    if buf_cat is not None:
        flush()
    return sections

def filter_vegetarian(menu_context: str) -> List[Tuple[str,str,str]]:
    items: List[Tuple[str,str,str]] = []
    parts = re.split(r"\bDish name:\s*", " ".join([ln.strip() for ln in menu_context.splitlines() if ln.strip()]))
    for p in parts[1:]:
        m = re.match(r"([^:]+?)\s+Description:\s*(.+?)\s+Price:\s*([^ ]+)", p)
        if m:
            title, desc, price = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if not any(w in f"{title} {desc}".lower() for w in MEAT_WORDS):
                items.append((title, desc, price))
    if items:
        return items
    for ln in [l for l in menu_context.splitlines() if l.strip()]:
        if ln.strip().upper() in CATEGORY_SYNONYMS.keys() or ln.strip().startswith("FOOD CATEGORY"):
            continue
        if any(w in ln.lower() for w in MEAT_WORDS):
            continue
        price_match = re.search(r"(\d+[.,]\d+)", ln)
        price = price_match.group(1) if price_match else ""
        name = ln.split("—")[0].strip() if "—" in ln else ln.split(" - ")[0].strip()
        if name and len(name) <= 60 and not name.lower().startswith(("sources", "what would you like")):
            items.append((name, ln.replace(name, "").strip(" —-"), price))
    return items

def fuzzy_one(query: str, choices: List[str]) -> Tuple[str, int]:
    if _use_rapidfuzz and rf_process is not None:
        best = rf_process.extractOne(query, choices)
        return (best[0], int(best[1])) if best else ("", 0)
    elif fz_process is not None:
        best = fz_process.extractOne(query, choices)
        return best if best else ("", 0)
    else:
        for c in choices:
            if c.lower() in query.lower():
                return c, 100
        return ("", 0)

def fuzzy_contains(text: str, keywords: List[str], threshold: int = 80) -> bool:
    t = text.lower()
    if _use_rapidfuzz and rf_fuzz is not None:
        for k in keywords:
            try:
                if rf_fuzz.partial_ratio(t, k.lower()) >= threshold:
                    return True
            except Exception:
                continue
        return False
    else:
        return any(k.lower() in t for k in keywords)

def parse_item_names_from_text(text: str) -> List[str]:
    names = set()
    for m in re.finditer(r"\bDish name:\s*([^\n:]+)", text, flags=re.I):
        names.add(m.group(1).strip())
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.upper() in CATEGORY_SYNONYMS.keys() or ln.startswith("FOOD CATEGORY"):
            continue
        if "—" in ln:
            names.add(ln.split("—")[0].strip())
        elif " - " in ln:
            names.add(ln.split(" - ")[0].strip())
    return [n for n in names if 2 <= len(n) <= 60]

class Intent:
    GREETING="greeting"; BROWSE="browse_menu"; ADD="add_item"; MODIFY="modify_order"
    ASK="ask_question"; ADDRESS="provide_address"; PAY="provide_payment"
    CHECKOUT="checkout"; CONFIRM="confirm_order"; UNKNOWN="unknown"

intent_prompt = PromptTemplate(
    template=(
        "Classify the user intent for a restaurant chat. Choose one:\n"
        "greeting, browse_menu, add_item, modify_order, ask_question, provide_address, provide_payment, checkout, confirm_order, unknown\n\n"
        "User: {user_input}\nContext: {context}\nOrder: {order_status}\n\nIntent:"),
    input_variables=["user_input","context","order_status"]
)
intent_chain = intent_prompt | llm

def classify_intent(user_input: str, ctx: str, order_status: str) -> str:
    try:
        out = intent_chain.invoke({"user_input": user_input, "context": ctx, "order_status": order_status}).content.strip().lower()
        valid = {v for v in vars(Intent).values() if isinstance(v, str)}
        return out if out in valid else Intent.ASK
    except Exception:
        return Intent.UNKNOWN

stage_prompt = PromptTemplate(
    template=(
        "Decide conversation stage (1..8) based on memory + history:\n"
        "1 Greeting, 2 Order Type, 3 Menu Guidance, 4 Order Taking, 5 Objection Handling, "
        "6 Address & Payment, 7 Upsell, 8 Payment & Farewell\n\n"
        "{conversation_memory}\n{chat_history}\n\nOnly return a single number."),
    input_variables=["chat_history","conversation_memory"]
)
stage_chain = stage_prompt | llm

def decide_stage(mem: ConversationMemory) -> str:
    formatted_hist = " ".join([("Customer: " if isinstance(m,HumanMessage) else "Assistant: ")+m.content for m in chat_history.messages])
    cm = (
        f"Status:{mem.order_status} | Items:{[(i.name,i.quantity) for i in mem.order_items]} "
        f"| Address:{bool(mem.delivery_address)} | Pay:{mem.payment_method or '-'} | AwaitConfirm:{mem.awaiting_confirmation}"
    )
    try:
        num = stage_chain.invoke({"chat_history": formatted_hist, "conversation_memory": cm}).content.strip()
        return num if num in list("12345678") else "3"
    except Exception:
        return "3"

def enforce_stage(intent: str, stage_num: str, mem: ConversationMemory) -> str:
    try:
        s = int(stage_num or "3")
    except Exception:
        s = 3
    if s < 3 and intent in {Intent.ADD, Intent.MODIFY}:
        return Intent.BROWSE
    if s < 6 and intent in {Intent.CHECKOUT, Intent.CONFIRM}:
        if not mem.delivery_address:
            return Intent.ADDRESS
        if not mem.payment_method:
            return Intent.PAY
    return intent

DELIVERY_CITY_ALLOWLIST = {"slavonski brod"}
ADDRESS_RE = re.compile(
    r"^\s*([A-Za-zČĆŽŠĐčćžšđ\s\-\.'’]+)\s+(\d+[A-Za-z]?)\s*,\s*(\d{4,5})\s+([A-Za-zČĆŽŠĐčćžšđ\s\-\.'’]+)\s*$",
    flags=re.I
)
PHONE_RE = re.compile(
    r"(\+?\s*385|\+?\s*\d{2,3})?\s*\(?\d{1,3}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}"
)

def validate_address(addr: str) -> Tuple[bool, str, str, str]:
    m = ADDRESS_RE.match(addr.strip())
    if not m:
        return False, addr.strip(), "", ""
    street, number, postal, city = m.groups()
    norm = f"{street.strip()} {number.strip()}, {postal.strip()} {city.strip()}"
    return True, norm, postal.strip(), city.strip().lower()

ADDRESS_PATTERNS = [
    r'\b(?:my\s+address\s+is|moja\s+adresa\s+je|adresa\s+je)\s*(.+)',
    r'\b(?:deliver\s+to|ship\s+to|send\s+to|dostavi\s+na|isporuči\s+na|isporuci\s+na)\s*(.+)',
    r'([A-Za-zČĆŽŠĐčćžšđ\s\-\.\'"]+\s+\d+[A-Za-z]?\s*,\s*\d{4,5}\s+[A-Za-zČĆŽŠĐčćžšđ\s\-\.\'"]+)',
]
_ADDR_TAILS = re.compile(r'\s*(?:,?\s*(please|molim|hvala|remember it|zapamti|save it)[\.\!]?)+\s*$', re.I)

def passive_extract_address(s: str) -> Optional[str]:
    t = s.strip()
    for p in ADDRESS_PATTERNS:
        m = re.search(p, t, flags=re.I)
        if m:
            addr = m.group(1).strip().rstrip(".")
            addr = _ADDR_TAILS.sub("", addr)
            return addr
    return None

def passive_extract_payment(s: str) -> Optional[str]:
    t = s.lower()
    if any(k in t for k in ["card","kartica","karticom"]): return "card"
    if any(k in t for k in ["cash","gotovina","gotovinom"]): return "cash"
    return None

def passive_extract_phone(s: str) -> Optional[str]:
    m = PHONE_RE.search(s)
    if not m: return None
    ph = m.group(0)
    ph = re.sub(r"\s+", " ", ph).strip()
    return ph

CHECKOUT_KEYWORDS = [
    "checkout","finalize","finalise","finish order","complete order",
    "završi narudžbu","zavrsi narudzbu","dovrši narudžbu","plati","kupi",
    "payment link","pay link","checkout link","create payment link",
    "link za plaćanje","link za placanje","stvori link za plaćanje"
]
CONFIRM_KEYWORDS = ["confirm","yes confirm","i confirm","potvrdi","potvrđujem","da, potvrđujem"]

def _aliases_for(base_name: str) -> List[str]:
    out = [base_name]
    for base, al in ALIASES.items():
        if base.lower() == base_name.lower():
            out.extend(al)
            break
    return out

def _fallback_price_from_text(name: str, text: str) -> Optional[float]:
    if not text:
        return None
    candidates = _aliases_for(name)
    for cand in candidates:
        pat = re.compile(rf"(?i){re.escape(cand)}.*?(?:price\s*:|large\s*:|jumbo\s*:|:\s*)\s*([\d\.,]+)")
        m = pat.search(text)
        if m:
            try:
                return float(m.group(1).replace(",", "."))
            except Exception:
                pass
    for cand in candidates:
        for ln in text.splitlines():
            if ln.lower().startswith(cand.lower()):
                m = re.search(r"([\d\.,]+)", ln[:200])
                if m:
                    try: return float(m.group(1).replace(",", "."))
                    except: pass
    return None

def extract_items(user_input: str) -> List[Tuple[str,int,List[str]]]:
    ui = normalize_text(user_input)
    qty = 1
    m_qty = re.search(r"(?:make it|make|to|set|x)?\s*(\d+)\s*x\b", ui)
    if m_qty:
        try: qty = int(m_qty.group(1))
        except: qty = 1
    parsed_names = st.session_state.get("menu_item_names", []) or []
    base_names = list(PRODUCT_PRICE_ID_MAPPING.keys()) or list(MENU_PRICES.keys()) or parsed_names
    if not base_names:
        return []
    alias_to_base = {normalize_text(b): b for b in base_names}
    for base, alist in ALIASES.items():
        if base in base_names:
            for a in alist: alias_to_base[normalize_text(a)] = base
    candidates = []
    for a_norm, base in alias_to_base.items():
        if a_norm and a_norm in ui: candidates.append(base)
    if candidates:
        uniq = list(set(candidates))
        if len(uniq) > 1:
            best,_ = fuzzy_one(ui, uniq); uniq=[best]
        return [(uniq[0], qty, _extract_custom(ui))]
    cand,score = fuzzy_one(ui, list(set(base_names)))
    if score >= 60:
        return [(cand, qty, _extract_custom(ui))]
    return []

def _extract_custom(txt: str) -> List[str]:
    out=[]
    if "bez" in txt or "without" in txt:
        if any(k in txt for k in ["sir","sira","cheese"]): out.append("bez sira")
        if any(k in txt for k in ["slanina","bacon"]): out.append("bez slanine")
    if "extra" in txt or "s ekstra" in txt:
        if any(k in txt for k in ["sir","sira","cheese"]): out.append("s ekstra sirom")
    return out

def lookup_price(name: str) -> Optional[float]:
    try:
        price_id = PRODUCT_PRICE_ID_MAPPING.get(name)
        if price_id:
            p = stripe.Price.retrieve(price_id)
            amt = (p.unit_amount or 0)/100.0
            return amt if amt > 0 else None
        if name in MENU_PRICES:
            return float(MENU_PRICES[name])
        menu_text = st.session_state.get("last_menu_text", "")
        return _fallback_price_from_text(name, menu_text)
    except Exception as e:
        log.error(f"lookup_price error for '{name}': {e}")
        return None

def build_checkout(memory: ConversationMemory) -> Optional[str]:
    if not memory.order_items:
        return None
    line_items = []
    for it in memory.order_items:
        unit_amount = int(round(it.price_per_item*100))
        line_items.append({
            "price_data": {"currency": CURRENCY, "unit_amount": unit_amount, "product_data": {"name": it.name}},
            "quantity": it.quantity,
        })
    oid = ensure_order(memory)
    try:
        session = stripe.checkout.Session.create(
            payment_method_types=["card"],
            line_items=line_items,
            mode="payment",
            success_url="https://example.com/success",
            cancel_url="https://example.com/cancel",
            metadata={"order_id": oid}
        )
    except stripe.error.APIConnectionError as e:
        st.error("We couldn’t reach Stripe to create your payment link. Please try again in a moment or choose cash on delivery.")
        log.exception(f"Stripe APIConnectionError: {e}")
        st.session_state["stripe_error"] = "connection"
        return None
    except stripe.error.StripeError as e:
        st.error("We couldn’t create the payment link. Please review your order and try again, or choose cash on delivery.")
        log.exception(f"Stripe error: {e}")
        st.session_state["stripe_error"] = "stripe"
        return None
    except Exception as e:
        st.error("Unexpected error while creating your payment link. You can retry or pay with cash.")
        log.exception(f"Stripe unexpected error: {e}")
        st.session_state["stripe_error"] = "unknown"
        return None

    memory.payment_link = session.url
    memory.stripe_session_id = getattr(session, "id", "")
    memory.awaiting_confirmation = True
    memory.order_status = "awaiting_payment"
    save_order(memory)
    return session.url

def remove_item_fuzzy(memory: ConversationMemory, target_text: str) -> Tuple[bool,str]:
    if not memory.order_items: return False, target_text
    names = [i.name for i in memory.order_items]
    best,score = fuzzy_one(target_text, names)
    if score>=70:
        ok = memory.remove_item(best); return ok,best
    return False,target_text

def process_user_input(user_input: str, memory: ConversationMemory) -> Tuple[str,str]:
    try:
        rag_res = rag_chain.invoke({"input": user_input, "chat_history": chat_history.messages})
        sources = []
        ctx_docs = []
        if isinstance(rag_res, dict):
            ctx = rag_res.get("context", [])
            if isinstance(ctx, list):
                for d in ctx:
                    try:
                        src = (d.metadata or {}).get("source")
                        if src: sources.append(src)
                        ctx_docs.append(d.page_content)
                    except Exception:
                        pass
            menu_context = "\n".join(ctx_docs)
        else:
            menu_context = ""
        st.session_state["last_sources"] = sorted(list(set(sources)))[:5]
    except Exception:
        menu_context = ""
        st.session_state["last_sources"] = []

    st.session_state["last_menu_text"] = menu_context
    st.session_state["menu_item_names"] = parse_item_names_from_text(menu_context)

    maybe_addr = passive_extract_address(user_input)
    if maybe_addr:
        valid, norm, postal, city_l = validate_address(maybe_addr)
        memory.delivery_address = norm if valid else maybe_addr
        memory.address_valid = valid
        memory.postal_code = postal
        memory.address_city = city_l
        if valid and city_l and (city_l not in DELIVERY_CITY_ALLOWLIST):
            st.session_state["address_warning"] = f"We may not deliver to '{city_l.title()}'."
        else:
            st.session_state["address_warning"] = ""
    maybe_phone = passive_extract_phone(user_input)
    if maybe_phone:
        memory.phone_number = maybe_phone
    maybe_pay = passive_extract_payment(user_input)
    if maybe_pay:
        memory.payment_method = maybe_pay

    low = user_input.lower()

    if re.search(r'\b(cart|basket|order list|my items|stavke|košarica|kosarica)\b', low):
        return Intent.CHECKOUT, menu_context

    if maybe_addr:
        intent = Intent.ADDRESS
    elif fuzzy_contains(low, CHECKOUT_KEYWORDS, threshold=78):
        intent = Intent.CHECKOUT
    elif maybe_pay:
        intent = Intent.PAY
    elif fuzzy_contains(low, CONFIRM_KEYWORDS, threshold=78) and (memory.awaiting_confirmation or memory.last_intent == Intent.CHECKOUT):
        intent = Intent.CONFIRM
    else:
        intent = classify_intent(user_input, memory.conversation_context, f"{[(i.name,i.quantity) for i in memory.order_items]} | {memory.payment_method}")

    stage_num = decide_stage(memory)
    intent = enforce_stage(intent, stage_num, memory)

    if any(p in low for p in ["cancel my order","clear order","reset order","otkaži narudžbu","obriši narudžbu","obrisi narudzbu"]):
        memory.order_items = []; memory.calculate_total()
        memory.payment_link=""; memory.awaiting_confirmation=False
        memory.order_status="draft"; save_order(memory)
        memory.last_intent = Intent.MODIFY
        return Intent.MODIFY, menu_context

    memory.last_intent = intent

    if intent == Intent.ADD:
        items = extract_items(user_input)
        for name,qty,custom in items:
            price = lookup_price(name)
            if price is None:
                st.warning(f"No price for '{name}'. Add Stripe price, menu_prices.json, or ensure the menu text includes it.")
                continue
            memory.add_item(OrderItem(name=name, quantity=qty, price_per_item=price, customizations=custom))
        if memory.order_items: ensure_order(memory); save_order(memory)

    elif intent == Intent.MODIFY:
        mrem = re.search(r'(?:ukloni|remove|delete|obriši|obrisi)\s+(.+)$', user_input, flags=re.I)
        if mrem:
            ok, rm = remove_item_fuzzy(memory, mrem.group(1).strip())
            st.session_state["mod_result"] = f"Removed '{rm}'." if ok else f"Item '{rm}' not found."
            save_order(memory)
        mqty = re.search(r'(?:make it|make|change to|promijeni na|postavi na)\s*(\d+)\s*x?', user_input, flags=re.I)
        if mqty and memory.order_items:
            q = max(1, int(mqty.group(1)))
            memory.order_items[-1].quantity = q
            memory.calculate_total()
            st.session_state["mod_result"] = f"Quantity updated to {q}x."
            save_order(memory)

    elif intent == Intent.ADDRESS:
        ensure_order(memory); save_order(memory)

    elif intent == Intent.PAY:
        ensure_order(memory); save_order(memory)
        if memory.payment_method == "cash":
            if memory.order_items and memory.address_valid:
                memory.order_status = "confirmed"
                save_order(memory)
        elif (memory.payment_method == "card") and memory.order_items and memory.address_valid and not memory.payment_link:
            build_checkout(memory)

    elif intent == Intent.CHECKOUT:
        if memory.payment_method == "cash":
            if memory.order_items and memory.address_valid:
                memory.order_status = "confirmed"
                save_order(memory)
        elif memory.order_items and memory.address_valid and (memory.payment_method=="card") and not memory.payment_link:
            build_checkout(memory)

    elif intent == Intent.CONFIRM:
        if memory.payment_method == "cash":
            ensure_order(memory)
            memory.order_status = "confirmed"
            save_order(memory)
        memory.awaiting_confirmation = False

    memory.conversation_context = f"{memory.conversation_context}\nUser: {user_input}"[-1200:]
    return intent, menu_context

def _eta_text() -> str:
    return "≈ 30–50 minutes"

def format_items(items: List[Tuple[str,str,str]], title: str) -> str:
    out = [f"**{title}**"]
    for (n,d,p) in items[:10]: out.append(f"- **{n}** — {d} — *{p}*")
    return "\n".join(out)

def order_summary(memory: ConversationMemory) -> str:
    if not memory.order_items:
        return "Nema stavki." if memory.language=="hr" else "No items."
    items = ", ".join([f"{i.quantity}x {i.name} ({fmt_money(i.price_per_item)})" for i in memory.order_items])
    return f"Items: {items}\nTotal: {fmt_money(memory.total_price)}"

def full_summary(memory: ConversationMemory) -> str:
    phone_line = f"\nPhone: {memory.phone_number}" if memory.phone_number else ""
    return f"Address: {memory.delivery_address or '—'}\nPayment: {memory.payment_method or '—'}{phone_line}\n{order_summary(memory)}"

def generate_response(intent: str, user_input: str, memory: ConversationMemory, menu_context: str) -> str:
    lang = memory.language
    low = user_input.lower()

    if intent == Intent.BROWSE:
        if any(k in low for k in ["vegetarian","vegan","vegetar","bez mesa","allergen","allergy","alergen"]):
            veg_raw = filter_vegetarian(menu_context)
            if not veg_raw:
                return ("Trenutno ne vidim vegetarijanske stavke."
                        if lang=="hr" else "I don’t see vegetarian items right now.")
            norm: List[Tuple[str,str,str]] = []
            for (n,d,p) in veg_raw:
                p_clean = re.sub(r'^\$ ?', '', p)
                try:
                    price_num = float(re.sub(r'[^\d\.,]', '', p_clean).replace(',', '.'))
                    norm.append((n, d, fmt_money(price_num)))
                except Exception:
                    norm.append((n, d, p))
            body = format_items(norm, "Vegetarian options")
            return body + ("\n\nŠto želite naručiti?" if lang=="hr" else "\n\nWhat would you like to order?")
        cat = None
        for c,syns in CATEGORY_SYNONYMS.items():
            if any(s in low for s in syns): cat=c; break
        if cat:
            sections = extract_category_sections(menu_context, [cat])
            if sections:
                blocks = [format_items(items, c) for (c,items) in sections]
                return "\n\n".join(blocks) + ("\n\nŠto želite naručiti?" if lang=="hr" else "\n\nWhat would you like to order?")
        try:
            ans = rag_chain.invoke({"input": user_input, "chat_history": chat_history.messages})
            return (ans.get("answer","").strip() or ("Možete li pojasniti?" if lang=="hr" else "Could you clarify?"))
        except Exception:
            return ("Možete li pojasniti?" if lang=="hr" else "Could you clarify?")

    if intent == Intent.ADD:
        if not memory.order_items:
            return "Nisam mogao dodati stavke. Recite točno što želite." if lang=="hr" else "I couldn’t add items. What would you like exactly?"
        return (f"Odlično! Dodao sam u narudžbu.\n\n{order_summary(memory)}\n\nŽelite li još nešto?"
                if lang=="hr" else f"Great—added to your order.\n\n{order_summary(memory)}\n\nAnything else?")

    if intent == Intent.MODIFY:
        msg = st.session_state.get("mod_result","")
        st.session_state["mod_result"] = ""
        return (msg + "\n\nAžurirao sam narudžbu." if lang=="hr" else (msg + "\n\nI updated your order.")).strip()

    if intent == Intent.ADDRESS:
        hint = ""
        warn = st.session_state.get("address_warning","")
        if warn:
            hint = f"\n\n{warn}"
        if not memory.address_valid:
            hint += ("\nMolim unesite adresu u formatu: Ulica 1, 35000 Grad."
                     if lang=="hr" else "\nPlease enter address like: Street 1, 35000 City.")
        return (f"Hvala! Zabilježio sam adresu: {memory.delivery_address}.{hint}\nKako ćete platiti?"
                if lang=="hr" else f"Thanks! Noted the address: {memory.delivery_address}.{hint}\nHow would you like to pay?")

    if intent == Intent.PAY:
        if memory.payment_method == "cash":
            if memory.order_items and memory.address_valid:
                return ("Gotovo! Vaša narudžba je potvrđena (gotovina). Procijenjeno vrijeme dostave "
                        f"{_eta_text()}.\n\n{full_summary(memory)}"
                        if lang=="hr" else
                        f"Done! Your order is confirmed (cash). Estimated delivery {_eta_text()}.\n\n{full_summary(memory)}")
            need = []
            if not memory.order_items: need.append("stavke" if lang=="hr" else "items")
            if not memory.address_valid: need.append("adresu" if lang=="hr" else "a valid address")
            need_txt = ", ".join(need)
            return (f"Skoro gotovo—još trebam: {need_txt}."
                    if lang=="hr" else f"Almost there—I still need: {need_txt}.")
        return ("U redu, zabilježeno. Želite li finalizirati narudžbu?"
                if lang=="hr" else "Got it. Would you like to finalize your order?")

    if intent == Intent.CHECKOUT:
        if not memory.order_items:
            return "Narudžba je prazna." if lang=="hr" else "Your cart is empty."
        if not memory.address_valid:
            return "Molim unesite valjanu adresu (Ulica 1, 35000 Grad)." if lang=="hr" else "Please provide a valid address (Street 1, 35000 City)."
        if not memory.payment_method:
            return "Molim odaberite način plaćanja." if lang=="hr" else "Please choose a payment method."

        if memory.payment_method == "cash":
            body = (f"Evo vaše finalne narudžbe (gotovina):\n\n{full_summary(memory)}\n\n"
                    f"Potvrđeno. Procijenjeno vrijeme dostave {_eta_text()}."
                    if lang=="hr" else
                    f"Here’s your final order (cash):\n\n{full_summary(memory)}\n\n"
                    f"Confirmed. Estimated delivery {_eta_text()}.")
            return body

        stripe_error = st.session_state.get("stripe_error","")
        body = (f"Evo vaše finalne narudžbe:\n\n{full_summary(memory)}\n\n"
                f"Link za plaćanje: {memory.payment_link or '—'}"
                if lang=="hr" else
                f"Here’s your final order:\n\n{full_summary(memory)}\n\n"
                f"Payment link: {memory.payment_link or '—'}")
        if stripe_error and not memory.payment_link:
            body += ("\n\nNismo mogli izraditi link za plaćanje. Pokušajte ponovno ili odaberite gotovinu."
                     if lang=="hr" else "\n\nWe couldn’t create the payment link. Please try again or choose cash on delivery.")
        else:
            body += ("\n\nPotvrdite?" if lang=="hr" else "\n\nConfirm?")
        return body

    if intent == Intent.CONFIRM:
        if memory.payment_method == "cash":
            return ("Hvala na potvrdi! Vaša narudžba (gotovina) je poslana. "
                    f"Dostava {_eta_text()}." if lang=="hr" else
                    f"Thanks for confirming! Your cash order is placed. Delivery {_eta_text()}.")
        return ("Hvala na potvrdi! Vaša narudžba je poslana."
                if lang=="hr" else "Thanks for confirming! Your order has been placed.")

    try:
        ans = rag_chain.invoke({"input": user_input, "chat_history": chat_history.messages})
        text = ans.get("answer","").strip()
        if text:
            return text
    except Exception:
        pass
    return "Kako mogu pomoći?" if lang=="hr" else "How can I help?"

def webhook_app():
    try:
        from fastapi import FastAPI, Request, HTTPException
    except Exception:
        return None
    app = FastAPI()
    endpoint_secret = os.getenv("STRIPE_WEBHOOK_SECRET","")

    @app.post("/stripe/webhook")
    async def stripe_hook(request: Request):
        payload = await request.body()
        sig = request.headers.get("stripe-signature","")
        try:
            event = stripe.Webhook.construct_event(payload, sig, endpoint_secret) if endpoint_secret else json.loads(payload)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        if (event.get("type") == "checkout.session.completed" or
            event.get("type") == "checkout.session.async_payment_succeeded"):
            data = event["data"]["object"]
            oid = (data.get("metadata") or {}).get("order_id")
            if oid:
                doc = client.collection(ORDERS_COLLECTION).document(oid)
                doc.set({
                    "status": "paid",
                    "paid_at": datetime.utcnow().isoformat(),
                    "stripe_session_id": data.get("id","")
                }, merge=True)
                log.info(f"Order marked paid via webhook: {oid}")
        return {"ok": True}
    return app

def main():
    st.title("RestaurantAgent")

    if "memory" not in st.session_state:
        st.session_state["memory"] = ConversationMemory()
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "mod_result" not in st.session_state:
        st.session_state["mod_result"] = ""
    if "last_sources" not in st.session_state:
        st.session_state["last_sources"] = []

    memory: ConversationMemory = st.session_state["memory"]
    ui_messages: List[Union[HumanMessage, AIMessage]] = st.session_state["messages"]

    for msg in ui_messages:
        with st.chat_message("user" if isinstance(msg,HumanMessage) else "assistant"):
            st.markdown(msg.content)

    prompt = st.chat_input("Type here…")
    if prompt:
        user_lang = detect_lang(prompt)
        pivot = "hr" if user_lang == "hr" else "en"
        normalized = translate(prompt, user_lang, pivot)

        ui_messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            ph = st.empty()
            try:
                t0 = time.time()

                intent, menu_context = process_user_input(normalized, memory)

                memory.language = user_lang

                reply_pivot = generate_response(intent, normalized, memory, menu_context)

                reply = translate(reply_pivot, pivot, user_lang)

                ph.markdown(reply)

                ui_messages.append(AIMessage(content=reply))
                chat_history.add_user_message(HumanMessage(content=prompt))
                chat_history.add_ai_message(AIMessage(content=reply))

                try:
                    latency = time.time()-t0
                    client.collection(METRICS_COLLECTION).document(SESSION_ID).set({
                        "session_id": SESSION_ID,
                        "last_ts": datetime.utcnow().isoformat(),
                    }, merge=True)
                    client.collection(METRICS_COLLECTION).document(SESSION_ID).update({
                        "latency": firestore.ArrayUnion([latency])
                    })
                except Exception:
                    pass
            except Exception as e:
                st.error(f"Error: {e}")
                log.exception("Top-level error while handling user input")
                st.warning("Please try again.")

    with st.sidebar:
        st.subheader("Order")
        st.text(full_summary(memory))
        if memory.payment_link:
            st.markdown(f"[Complete payment]({memory.payment_link})", unsafe_allow_html=True)

        if st.button("Clear order"):
            st.session_state["memory"] = ConversationMemory()
            st.session_state["messages"] = []
            st.rerun()

        st.markdown("---")
        st.caption(f"Session: {SESSION_ID}")

if __name__ == "__main__":
    main()
