"""
AI Chatbox for College Inventory Management
--------------------------------------------
Data-science powered chatbot:
  - TF-IDF + Logistic Regression intent classification (NLP)
  - Keyword/fuzzy entity extraction (item name + quantity)
  - CRUD on inventory via chat (add / update / remove)
  - Low-stock alerts
  - Demand forecasting via linear trend on synthetic usage history

Run locally with:
    streamlit run app.py
"""

import re
import difflib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="College Inventory Chatbot", page_icon="🎓", layout="wide")

# ------------------------------------------------------------------
# 1. SYNTHETIC COLLEGE INVENTORY DATA
# ------------------------------------------------------------------

ITEM_CATALOG = [
    ("Office Chair", "Furniture", "Admin"),
    ("Study Table", "Furniture", "Library"),
    ("Whiteboard Marker", "Stationery", "Academic"),
    ("A4 Paper Ream", "Stationery", "Admin"),
    ("Projector", "Electronics", "Academic"),
    ("HDMI Cable", "Electronics", "IT"),
    ("Desktop Computer", "IT", "Computer Lab"),
    ("Wireless Mouse", "IT", "Computer Lab"),
    ("Lab Beaker", "Lab Equipment", "Chemistry Lab"),
    ("Microscope", "Lab Equipment", "Biology Lab"),
    ("Bunsen Burner", "Lab Equipment", "Chemistry Lab"),
    ("Football", "Sports", "Sports Dept"),
    ("Cricket Bat", "Sports", "Sports Dept"),
    ("Badminton Racket", "Sports", "Sports Dept"),
    ("First Aid Kit", "Medical", "Health Center"),
    ("Fire Extinguisher", "Safety", "Facilities"),
    ("LED Bulb", "Electrical", "Facilities"),
    ("Extension Cord", "Electrical", "Facilities"),
    ("Printer Toner", "Stationery", "Admin"),
    ("Notebook Pack", "Stationery", "Academic"),
]


@st.cache_data
def generate_inventory(seed=42):
    np.random.seed(seed)
    rows = []
    for i, (name, category, dept) in enumerate(ITEM_CATALOG, start=1):
        quantity = np.random.randint(2, 120)
        reorder_level = np.random.randint(5, 25)
        unit_cost = round(np.random.uniform(2, 400), 2)
        rows.append({
            "item_id": i,
            "item_name": name,
            "category": category,
            "department": dept,
            "quantity": int(quantity),
            "reorder_level": int(reorder_level),
            "unit_cost": unit_cost,
        })
    return pd.DataFrame(rows)


@st.cache_data
def generate_usage_history(inventory_df, months=12, seed=42):
    np.random.seed(seed)
    rows = []
    for _, item in inventory_df.iterrows():
        base_demand = np.random.uniform(1, 10)
        trend = np.random.uniform(-0.3, 0.5)
        for m in range(1, months + 1):
            consumed = max(0, base_demand + trend * m + np.random.normal(0, 1.5))
            rows.append({
                "item_id": item["item_id"],
                "item_name": item["item_name"],
                "month": m,
                "consumed_qty": round(consumed, 1),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 2. INTENT TRAINING DATA + CLASSIFIER
# ------------------------------------------------------------------

INTENT_EXAMPLES = {
    "check_stock": [
        "how many {item} do we have", "what is the stock of {item}",
        "check quantity of {item}", "how much {item} is left",
        "current stock for {item}", "do we have {item} in stock",
        "tell me the count of {item}", "stock level of {item}",
        "how many {item} are left", "how many {item} remaining",
        "is there any {item} available",
    ],
    "add_item": [
        "add a new item {item}", "create new inventory item {item}",
        "register {item} as a new item", "add {item} to inventory",
        "we got a new item called {item}", "please add a new product {item}",
        "create a new entry for {item}", "introduce a new item {item} into inventory",
    ],
    "update_stock": [
        "we received {qty} more {item}", "add {qty} {item} to stock",
        "restock {qty} {item}", "we used {qty} {item}",
        "issue {qty} {item} to lab", "reduce {item} stock by {qty}",
        "increase {item} stock by {qty}", "{qty} {item} were consumed",
        "log usage of {qty} {item}", "received a shipment of {qty} {item}",
        "update {item} quantity by {qty}",
    ],
    "remove_item": [
        "delete {item} from inventory", "remove {item} completely",
        "we no longer stock {item}", "discontinue {item}",
        "delete the item {item} from the system", "get rid of {item} entirely",
        "remove {item} from the catalog", "permanently delete {item}",
    ],
    "low_stock_alert": [
        "show me low stock items", "which items need reordering",
        "list items below reorder level", "what is running out of stock",
        "give me the low stock alert", "which items are critical",
        "what should we reorder soon", "show items that are running low",
        "any items below threshold", "what's about to run out",
        "list critical stock items", "show reorder list",
    ],
    "forecast_demand": [
        "forecast demand for {item}", "predict next month usage of {item}",
        "how much {item} will we need next month", "estimate future demand for {item}",
        "forecast reorder quantity for {item}",
        "what will our {item} usage look like next month",
        "project future consumption of {item}", "predict how much {item} we will use",
    ],
    "list_inventory": [
        "show me the full inventory", "list all items", "display inventory",
        "show all stock", "give me the complete inventory list",
        "what items do we have in total", "show entire stock list",
        "display all inventory items",
    ],
    "greeting": [
        "hi", "hello", "hey there", "good morning", "hey", "hiya",
        "good afternoon", "yo", "hello there", "hi there",
    ],
    "help": [
        "what can you do", "help", "how do i use this", "what commands are available",
        "what can you help me with", "show me what you can do", "i need help",
        "how does this chatbot work",
    ],
}


@st.cache_resource
def train_intent_classifier(item_names, n_per_template=4, seed=42):
    rng = np.random.RandomState(seed)
    texts, labels = [], []
    for intent, templates in INTENT_EXAMPLES.items():
        for template in templates:
            if "{item}" in template or "{qty}" in template:
                for _ in range(n_per_template):
                    item = rng.choice(item_names)
                    qty = rng.randint(1, 50)
                    text = template.format(item=item.lower(), qty=qty)
                    texts.append(text)
                    labels.append(intent)
            else:
                texts.append(template)
                labels.append(intent)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=3.0)
    clf.fit(X, labels)
    return vectorizer, clf


def predict_intent(text, vectorizer, clf):
    X = vectorizer.transform([text])
    probs = clf.predict_proba(X)[0]
    classes = clf.classes_
    best_idx = np.argmax(probs)
    return classes[best_idx], probs[best_idx]


# ------------------------------------------------------------------
# 3. ENTITY EXTRACTION
# ------------------------------------------------------------------

def extract_quantity(text):
    match = re.search(r"\d+", text)
    return int(match.group()) if match else None


def _normalize_word(word):
    word = word.lower()
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


def extract_item_name(text, known_items):
    text_lower = text.lower()
    for item in known_items:
        if item.lower() in text_lower:
            return item

    text_words = set(_normalize_word(w) for w in re.findall(r"[a-zA-Z]+", text_lower))
    best_item, best_overlap = None, 0
    for item in known_items:
        item_words = [_normalize_word(w) for w in item.lower().split() if len(w) > 3]
        overlap = sum(1 for w in item_words if w in text_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_item = item
    if best_item:
        return best_item

    words = text_lower.split()
    candidates = [" ".join(words[i:i + 3]) for i in range(len(words))]
    best_match, best_score = None, 0
    for cand in candidates:
        matches = difflib.get_close_matches(cand, [x.lower() for x in known_items], n=1, cutoff=0.6)
        if matches:
            score = difflib.SequenceMatcher(None, cand, matches[0]).ratio()
            if score > best_score:
                best_score = score
                best_match = matches[0]
    if best_match:
        for item in known_items:
            if item.lower() == best_match:
                return item
    return None


def extract_new_item_name(text):
    """For add_item intent: try to pull a plausible new item name out of free text."""
    text_clean = re.sub(
        r"\b(add|a|new|item|create|inventory|register|as|to|please|product|entry|for|"
        r"we|got|called|introduce|into)\b", "", text, flags=re.IGNORECASE
    )
    text_clean = text_clean.strip(" .,!?")
    return text_clean.title() if text_clean else None


# ------------------------------------------------------------------
# 4. FORECASTING
# ------------------------------------------------------------------

def forecast_next_month(usage_df, item_name):
    item_usage = usage_df[usage_df["item_name"] == item_name].sort_values("month")
    if item_usage.empty:
        return None
    x = item_usage["month"].values
    y = item_usage["consumed_qty"].values
    coeffs = np.polyfit(x, y, 1)
    next_month = x.max() + 1
    predicted = max(0, coeffs[0] * next_month + coeffs[1])
    return predicted, item_usage


# ------------------------------------------------------------------
# 5. SESSION STATE INIT
# ------------------------------------------------------------------

if "inventory_df" not in st.session_state:
    base_inventory = generate_inventory()
    st.session_state.inventory_df = base_inventory.copy()
    st.session_state.usage_df = generate_usage_history(base_inventory)
    st.session_state.next_item_id = int(base_inventory["item_id"].max()) + 1

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": (
            "Hi! I'm your college inventory assistant. Ask me things like:\n"
            "- *'how many projectors do we have'*\n"
            "- *'we received 20 more markers'*\n"
            "- *'show me low stock items'*\n"
            "- *'forecast demand for lab beaker'*\n"
            "- *'add a new item Table Lamp'*"
        )}
    ]

vectorizer, clf = train_intent_classifier(tuple(st.session_state.inventory_df["item_name"].tolist()))

# ------------------------------------------------------------------
# 6. RESPONSE HANDLERS
# ------------------------------------------------------------------

def handle_check_stock(item_name):
    df = st.session_state.inventory_df
    if item_name is None:
        return "Which item would you like to check? Please mention the item name."
    row = df[df["item_name"] == item_name]
    if row.empty:
        return f"I couldn't find '{item_name}' in the inventory."
    row = row.iloc[0]
    status = "🔴 Below reorder level!" if row["quantity"] <= row["reorder_level"] else "🟢 OK"
    return (
        f"**{item_name}** — Quantity: **{row['quantity']}**, "
        f"Reorder level: {row['reorder_level']}, Status: {status}"
    )


def handle_add_item(text):
    new_name = extract_new_item_name(text)
    if not new_name:
        return "What should the new item be called? Try: 'add a new item Table Lamp'."
    df = st.session_state.inventory_df
    if new_name in df["item_name"].values:
        return f"'{new_name}' already exists in inventory."
    new_id = st.session_state.next_item_id
    new_row = {
        "item_id": new_id, "item_name": new_name, "category": "Uncategorized",
        "department": "Unassigned", "quantity": 0, "reorder_level": 5, "unit_cost": 0.0,
    }
    st.session_state.inventory_df = pd.concat(
        [df, pd.DataFrame([new_row])], ignore_index=True
    )
    st.session_state.next_item_id += 1
    return (
        f"Added **{new_name}** to inventory (starting quantity 0, default reorder level 5). "
        f"You can now say 'add 20 {new_name.lower()} to stock'."
    )


def handle_update_stock(text, item_name, qty):
    df = st.session_state.inventory_df
    if item_name is None:
        return "Which item's stock should I update? Please mention the item name."
    if qty is None:
        return f"How many units of {item_name} should I update? Please include a number."

    decrease_keywords = ["used", "issue", "reduce", "consumed", "remove"]
    is_decrease = any(k in text.lower() for k in decrease_keywords)

    idx = df.index[df["item_name"] == item_name]
    if len(idx) == 0:
        return f"I couldn't find '{item_name}' in the inventory."
    idx = idx[0]

    if is_decrease:
        new_qty = max(0, df.at[idx, "quantity"] - qty)
        action = "removed from"
    else:
        new_qty = df.at[idx, "quantity"] + qty
        action = "added to"

    st.session_state.inventory_df.at[idx, "quantity"] = new_qty
    reorder = df.at[idx, "reorder_level"]
    alert = " ⚠️ This is now at/below reorder level!" if new_qty <= reorder else ""
    return f"{qty} units {action} **{item_name}**. New quantity: **{new_qty}**.{alert}"


def handle_remove_item(item_name):
    df = st.session_state.inventory_df
    if item_name is None:
        return "Which item should I remove? Please mention the item name."
    if item_name not in df["item_name"].values:
        return f"I couldn't find '{item_name}' in the inventory."
    st.session_state.inventory_df = df[df["item_name"] != item_name].reset_index(drop=True)
    return f"Removed **{item_name}** from inventory."


def handle_low_stock_alert():
    df = st.session_state.inventory_df
    low = df[df["quantity"] <= df["reorder_level"]]
    if low.empty:
        return "✅ No items are currently below their reorder level.", None
    return (
        f"⚠️ {len(low)} item(s) at/below reorder level:\n\n" +
        "\n".join(f"- **{r.item_name}**: {r.quantity} left (reorder at {r.reorder_level})"
                  for r in low.itertuples()),
        low
    )


def handle_forecast(item_name):
    if item_name is None:
        return "Which item should I forecast demand for? Please mention the item name.", None
    result = forecast_next_month(st.session_state.usage_df, item_name)
    if result is None:
        return f"No usage history found for '{item_name}'.", None
    predicted, item_usage = result
    df = st.session_state.inventory_df
    current_qty = df.loc[df["item_name"] == item_name, "quantity"]
    current_qty = int(current_qty.iloc[0]) if not current_qty.empty else None

    msg = f"📈 Predicted next month's usage of **{item_name}**: **{predicted:.1f} units**."
    if current_qty is not None:
        if predicted > current_qty:
            reorder_qty = int(np.ceil(predicted - current_qty))
            msg += f" Current stock ({current_qty}) may not cover this — consider reordering ~{reorder_qty} units."
        else:
            msg += f" Current stock ({current_qty}) should comfortably cover this."
    return msg, item_usage


def handle_list_inventory():
    return "Here is the full inventory:", st.session_state.inventory_df


HELP_TEXT = (
    "Here's what I can help with:\n"
    "- **Check stock**: \"how many projectors do we have\"\n"
    "- **Add item**: \"add a new item Table Lamp\"\n"
    "- **Update stock**: \"we received 15 more markers\" / \"we used 5 footballs\"\n"
    "- **Remove item**: \"remove cricket bat from inventory\"\n"
    "- **Low stock alert**: \"show me low stock items\"\n"
    "- **Forecast demand**: \"forecast demand for lab beaker\"\n"
    "- **List inventory**: \"show me the full inventory\""
)


def route_message(text):
    intent, confidence = predict_intent(text, vectorizer, clf)
    known_items = st.session_state.inventory_df["item_name"].tolist()
    item_name = extract_item_name(text, known_items)
    qty = extract_quantity(text)

    extra_df = None

    if intent == "check_stock":
        reply = handle_check_stock(item_name)
    elif intent == "add_item":
        reply = handle_add_item(text)
    elif intent == "update_stock":
        reply = handle_update_stock(text, item_name, qty)
    elif intent == "remove_item":
        reply = handle_remove_item(item_name)
    elif intent == "low_stock_alert":
        reply, extra_df = handle_low_stock_alert()
    elif intent == "forecast_demand":
        reply, extra_df = handle_forecast(item_name)
    elif intent == "list_inventory":
        reply, extra_df = handle_list_inventory()
    elif intent == "greeting":
        reply = "Hello! 👋 Ask me about stock levels, updates, alerts, or forecasts."
    elif intent == "help":
        reply = HELP_TEXT
    else:
        reply = "I'm not sure I understood that. Type 'help' to see what I can do."

    return reply, extra_df, intent, confidence


# ------------------------------------------------------------------
# 7. UI — SIDEBAR
# ------------------------------------------------------------------

st.sidebar.title("🎓 College Inventory Chatbot")
st.sidebar.caption("NLP intent classification + entity extraction + forecasting")

with st.sidebar.expander("📦 Current Inventory", expanded=False):
    st.dataframe(st.session_state.inventory_df, use_container_width=True, hide_index=True)

with st.sidebar.expander("ℹ️ Example things to ask", expanded=False):
    st.markdown(HELP_TEXT)

if st.sidebar.button("🔄 Reset inventory & chat"):
    for key in ["inventory_df", "usage_df", "next_item_id", "chat_history"]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

st.sidebar.caption(
    "All inventory data is synthetically generated for demonstration. "
    "Changes made via chat persist only for this browser session."
)

# ------------------------------------------------------------------
# 8. UI — MAIN CHAT
# ------------------------------------------------------------------

st.title("🎓 College Inventory Management Chatbot")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("df") is not None:
            st.dataframe(msg["df"], use_container_width=True, hide_index=True)
        if msg.get("chart_item") is not None:
            item_usage = msg["chart_item"]
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(item_usage["month"], item_usage["consumed_qty"], marker="o")
            ax.set_xlabel("Month")
            ax.set_ylabel("Consumed qty")
            ax.set_title("Historical usage")
            st.pyplot(fig)

user_input = st.chat_input("Ask about inventory... (e.g. 'how many projectors do we have')")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    reply, extra_df, intent, confidence = route_message(user_input)

    chart_item = extra_df if (intent == "forecast_demand" and extra_df is not None) else None
    table_df = extra_df if intent in ("low_stock_alert", "list_inventory") else None

    with st.chat_message("assistant"):
        st.markdown(reply)
        st.caption(f"_Detected intent: `{intent}` (confidence {confidence:.0%})_")
        if table_df is not None:
            st.dataframe(table_df, use_container_width=True, hide_index=True)
        if chart_item is not None:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(chart_item["month"], chart_item["consumed_qty"], marker="o")
            ax.set_xlabel("Month")
            ax.set_ylabel("Consumed qty")
            ax.set_title("Historical usage")
            st.pyplot(fig)

    st.session_state.chat_history.append({
        "role": "assistant", "content": reply, "df": table_df, "chart_item": chart_item
    })
