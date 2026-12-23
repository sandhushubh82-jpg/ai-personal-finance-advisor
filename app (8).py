import sqlite3
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DB_PATH = Path(__file__).with_name("finance_advisor.db")
CATEGORIES = ["Food", "Transport", "Shopping", "Bills", "Education",
              "Health", "Entertainment", "Rent", "Savings", "Other"]

st.set_page_config(page_title="AI Personal Finance Advisor", page_icon="💰", layout="wide")


# --------------------------- DATABASE LAYER ---------------------------
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def initialise_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_date TEXT NOT NULL,
                description TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount > 0),
                tx_type TEXT NOT NULL CHECK(tx_type IN ('Income', 'Expense')),
                category TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS budgets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount >= 0),
                UNIQUE(month, category)
            )
        """)
        conn.commit()


def load_transactions():
    with get_connection() as conn:
        df = pd.read_sql_query(
            "SELECT id, tx_date, description, amount, tx_type, category "
            "FROM transactions ORDER BY tx_date DESC, id DESC", conn
        )
    if not df.empty:
        df["tx_date"] = pd.to_datetime(df["tx_date"])
    return df


def add_transaction(tx_date, description, amount, tx_type, category):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO transactions(tx_date, description, amount, tx_type, category) "
            "VALUES (?, ?, ?, ?, ?)",
            (tx_date.isoformat(), description.strip(), float(amount), tx_type, category)
        )
        conn.commit()


def delete_transaction(tx_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM transactions WHERE id = ?", (int(tx_id),))
        conn.commit()


def save_budget(month, category, amount):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO budgets(month, category, amount) VALUES (?, ?, ?)
            ON CONFLICT(month, category) DO UPDATE SET amount=excluded.amount
        """, (month, category, float(amount)))
        conn.commit()


def load_budgets(month=None):
    with get_connection() as conn:
        if month:
            df = pd.read_sql_query(
                "SELECT id, month, category, amount FROM budgets WHERE month=? ORDER BY category",
                conn, params=(month,)
            )
        else:
            df = pd.read_sql_query(
                "SELECT id, month, category, amount FROM budgets ORDER BY month DESC, category",
                conn
            )
    return df


def delete_budget(budget_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM budgets WHERE id=?", (int(budget_id),))
        conn.commit()


# --------------------------- AI / ML LAYER ---------------------------
@st.cache_resource
def train_demo_classifier():
    """Train a small demonstration text classifier on illustrative examples.
    Replace/extend these examples with a properly labelled dataset for formal evaluation.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        examples = {
            "Food": ["restaurant dinner lunch cafe coffee pizza grocery supermarket meal",
                     "breakfast snacks takeaway food delivery bakery"],
            "Transport": ["bus train taxi uber ola petrol fuel metro parking",
                          "cab ride auto rickshaw railway ticket"],
            "Shopping": ["clothes shoes electronics online shopping mall purchase",
                         "amazon order household items accessories"],
            "Bills": ["electricity water internet mobile phone recharge gas bill",
                      "broadband utility subscription payment"],
            "Education": ["college tuition books course fees stationery exam",
                          "online learning education class training"],
            "Health": ["doctor hospital medicine pharmacy medical checkup",
                       "clinic health insurance dental treatment"],
            "Entertainment": ["movie cinema concert gaming music streaming",
                              "outing amusement park event"],
            "Rent": ["house rent apartment room landlord accommodation",
                     "monthly house lease"],
            "Savings": ["savings deposit recurring deposit fixed deposit investment",
                        "transfer to savings account"],
        }
        texts, labels = [], []
        for category, phrases in examples.items():
            for phrase in phrases:
                texts.append(phrase)
                labels.append(category)
        model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42))
        ])
        model.fit(texts, labels)
        return model
    except Exception:
        return None


def suggest_category(description):
    model = train_demo_classifier()
    if model is not None:
        try:
            return str(model.predict([description])[0]), "ML demo model"
        except Exception:
            pass
    text = description.lower()
    rules = {
        "Food": ["food", "lunch", "dinner", "restaurant", "grocery", "coffee"],
        "Transport": ["bus", "train", "taxi", "petrol", "fuel", "uber", "metro"],
        "Shopping": ["shopping", "clothes", "shoes", "amazon", "mall"],
        "Bills": ["electricity", "water", "internet", "recharge", "bill"],
        "Education": ["college", "book", "course", "tuition", "exam"],
        "Health": ["doctor", "medicine", "hospital", "pharmacy"],
        "Entertainment": ["movie", "cinema", "game", "concert"],
        "Rent": ["rent", "landlord", "apartment"],
        "Savings": ["saving", "deposit", "investment"],
    }
    for category, words in rules.items():
        if any(word in text for word in words):
            return category, "keyword fallback"
    return "Other", "keyword fallback"


def make_insights(df, selected_month):
    if df.empty:
        return ["Add a few transactions to receive spending insights."]
    month_df = df[(df["tx_date"].dt.strftime("%Y-%m") == selected_month) &
                  (df["tx_type"] == "Expense")]
    if month_df.empty:
        return ["No expenses recorded for this month yet."]
    category_totals = month_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    tips = []
    if not category_totals.empty:
        top_cat = category_totals.index[0]
        top_amount = category_totals.iloc[0]
        tips.append(f"Your highest expense category this month is **{top_cat}** "
                    f"(₹{top_amount:,.2f}). Review whether any spending can be reduced.")
    budgets = load_budgets(selected_month)
    if not budgets.empty:
        spent = month_df.groupby("category")["amount"].sum().to_dict()
        for _, row in budgets.iterrows():
            used = spent.get(row["category"], 0)
            limit = row["amount"]
            if limit > 0 and used >= 0.9 * limit:
                tips.append(f"**{row['category']}** has used {used/limit:.0%} of its budget. "
                            "Consider checking remaining planned expenses.")
    if len(category_totals) >= 2:
        tips.append("Compare category totals with your needs and priorities before changing your budget.")
    return tips or ["Your spending is recorded. Continue adding transactions for more useful insights."]


# ---------------------- SMART FINANCE CHATBOT ----------------------
def _chat_month(question):
    """Resolve a month from common natural-language phrases; default to this month."""
    q = question.lower()
    today = date.today()
    if re.search(r"\b(last|previous|past) month\b", q):
        first = today.replace(day=1)
        previous = first - pd.Timedelta(days=1)
        return previous.strftime("%Y-%m")
    match = re.search(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])\b", q)
    if match:
        return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}"
    month_names = {name.lower(): i for i, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], 1)}
    for name, number in month_names.items():
        if re.search(rf"\b{name}\b", q):
            year_match = re.search(r"\b(20\d{2})\b", q)
            year = int(year_match.group(1)) if year_match else today.year
            return f"{year:04d}-{number:02d}"
    return today.strftime("%Y-%m")


def finance_chat_response(question, transactions):
    """Answer common finance questions from the app's own SQLite-backed data."""
    q = question.lower().strip()
    if transactions.empty:
        return ("I don't have any transactions to analyse yet. Add a few income and expense "
                "records first, then ask me again.")

    month = _chat_month(q)
    month_df = transactions[transactions["tx_date"].dt.strftime("%Y-%m") == month].copy()
    expenses = month_df[month_df["tx_type"] == "Expense"]
    income = month_df[month_df["tx_type"] == "Income"]
    total_expense = float(expenses["amount"].sum())
    total_income = float(income["amount"].sum())
    balance = total_income - total_expense
    month_label = datetime.strptime(month, "%Y-%m").strftime("%B %Y")

    category = next((c for c in CATEGORIES if re.search(rf"\b{re.escape(c.lower())}\b", q)), None)

    if any(w in q for w in ["hello", "hi", "hey"]):
        return ("Hello! I'm your Finance Assistant. Ask me about monthly spending, income, "
                "balance, categories, budgets or saving ideas.")

    if any(w in q for w in ["budget", "limit", "overspend", "remaining"]):
        budgets = load_budgets(month)
        if budgets.empty:
            return f"You haven't set any budgets for {month_label}. Open the Budgets page to add one."
        spent_by_category = expenses.groupby("category")["amount"].sum().to_dict() if not expenses.empty else {}
        if category:
            match = budgets[budgets["category"] == category]
            if match.empty:
                return f"There is no {category} budget saved for {month_label}."
            limit = float(match.iloc[0]["amount"])
            spent = float(spent_by_category.get(category, 0))
            remaining = limit - spent
            if limit == 0:
                return f"Your {category} budget for {month_label} is ₹0. Set a positive limit to track it."
            status = "over budget" if remaining < 0 else "within budget"
            return (f"{category} budget for {month_label}: ₹{limit:,.2f}. "
                    f"Spent: ₹{spent:,.2f}. Remaining: ₹{remaining:,.2f}. "
                    f"You are {status}.")
        lines = []
        for row in budgets.itertuples():
            spent = float(spent_by_category.get(row.category, 0))
            limit = float(row.amount)
            lines.append(f"• {row.category}: ₹{spent:,.2f} spent of ₹{limit:,.2f} budget")
        return f"Your {month_label} budget summary:\n" + "\n".join(lines)

    if any(w in q for w in ["highest", "most", "top", "maximum", "biggest"]) and any(
        w in q for w in ["category", "spend", "expense", "money"]
    ):
        if expenses.empty:
            return f"No expenses are recorded for {month_label}."
        totals = expenses.groupby("category")["amount"].sum().sort_values(ascending=False)
        return (f"Your highest expense category in {month_label} is {totals.index[0]} "
                f"at ₹{totals.iloc[0]:,.2f}.")

    if category and any(w in q for w in ["spend", "spent", "expense", "how much", "total"]):
        amount = float(expenses.loc[expenses["category"] == category, "amount"].sum())
        return f"Your {category} expenses in {month_label} total ₹{amount:,.2f}."

    if any(w in q for w in ["income", "earned", "salary", "earning"]):
        return f"Your recorded income for {month_label} is ₹{total_income:,.2f}."

    if any(w in q for w in ["balance", "left", "remaining money", "net"]):
        return (f"For {month_label}, recorded income is ₹{total_income:,.2f} and expenses are "
                f"₹{total_expense:,.2f}. Your net balance is ₹{balance:,.2f}.")

    if any(w in q for w in ["save", "saving", "reduce", "cut", "tips", "advice"]):
        if expenses.empty:
            return f"There are no recorded expenses for {month_label} yet, so I can't identify a saving opportunity."
        totals = expenses.groupby("category")["amount"].sum().sort_values(ascending=False)
        top_cat, top_amount = str(totals.index[0]), float(totals.iloc[0])
        advice = (f"Your largest expense category is {top_cat} (₹{top_amount:,.2f}) in {month_label}. "
                  f"Review non-essential {top_cat.lower()} purchases and compare prices before buying.")
        budgets = load_budgets(month)
        if not budgets.empty:
            for row in budgets.itertuples():
                spent = float(totals.get(row.category, 0))
                if row.amount > 0 and spent >= 0.9 * float(row.amount):
                    advice += f" Your {row.category} spending has reached {spent / float(row.amount):.0%} of its budget."
        return advice + " These are general budgeting suggestions, not professional financial advice."

    if any(w in q for w in ["expense", "spent", "spending", "spend", "total"]):
        return f"Your total expenses for {month_label} are ₹{total_expense:,.2f}."

    return ("I can help with your recorded finances. Try asking: 'How much did I spend this month?', "
            "'What is my highest expense category?', 'Show my budget status', "
            "'How much income did I receive?' or 'Give me saving tips'.")


def render_finance_chatbot(transactions):
    st.subheader("🤖 Smart AI Finance Assistant")
    st.caption("Ask questions about your saved transactions and budgets. Answers are calculated from your app data.")
    if "finance_chat_history" not in st.session_state:
        st.session_state.finance_chat_history = []

    for message in st.session_state.finance_chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about your spending, income, budgets or savings...")
    if prompt:
        st.session_state.finance_chat_history.append({"role": "user", "content": prompt})
        answer = finance_chat_response(prompt, transactions)
        st.session_state.finance_chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.finance_chat_history:
        if st.button("Clear chat", key="clear_finance_chat"):
            st.session_state.finance_chat_history = []
            st.rerun()
    else:
        st.markdown("**Try asking:**")
        examples = ["How much did I spend this month?", "Which category did I spend the most on?",
                    "Show my budget status", "How much income did I receive?", "Give me saving tips"]
        cols = st.columns(2)
        for i, example in enumerate(examples):
            cols[i % 2].button(example, key=f"chat_example_{i}",
                               on_click=lambda text=example: st.session_state.update(
                                   finance_chat_history=[{"role": "user", "content": text},
                                       {"role": "assistant", "content": finance_chat_response(text, transactions)}]))
        if st.session_state.finance_chat_history:
            st.rerun()


# --------------------------- APPLICATION UI ---------------------------
initialise_database()
st.title("💰 AI Personal Finance Advisor")
st.caption("A personal budgeting and spending-analysis application | Educational project prototype")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a section", [
        "Dashboard", "Add Transaction", "Transactions", "Budgets",
        "AI Insights", "AI Finance Assistant", "About Project"
    ])
    st.divider()
    st.caption("Data is stored locally in finance_advisor.db on this computer.")
    if st.button("Refresh data"):
        st.rerun()

df = load_transactions()
today = date.today()
default_month = today.strftime("%Y-%m")
months_in_data = []
if not df.empty:
    months_in_data = sorted(df["tx_date"].dt.strftime("%Y-%m").unique().tolist(), reverse=True)
month_options = sorted(set([default_month] + months_in_data), reverse=True)

if page == "Dashboard":
    st.subheader("Financial overview")
    selected_month = st.selectbox("Select month", month_options, key="dash_month")
    month_df = df[df["tx_date"].dt.strftime("%Y-%m") == selected_month] if not df.empty else df
    income = month_df.loc[month_df["tx_type"] == "Income", "amount"].sum() if not month_df.empty else 0
    expenses = month_df.loc[month_df["tx_type"] == "Expense", "amount"].sum() if not month_df.empty else 0
    balance = income - expenses
    c1, c2, c3 = st.columns(3)
    c1.metric("Total income", f"₹{income:,.2f}")
    c2.metric("Total expenses", f"₹{expenses:,.2f}")
    c3.metric("Net balance", f"₹{balance:,.2f}", delta=f"₹{balance:,.2f}")
    st.divider()
    left, right = st.columns(2)
    expense_df = month_df[month_df["tx_type"] == "Expense"] if not month_df.empty else month_df
    with left:
        st.markdown("#### Expenses by category")
        if not expense_df.empty:
            cat = expense_df.groupby("category", as_index=False)["amount"].sum()
            fig = px.pie(cat, names="category", values="amount", hole=0.35)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No expense data for this month. Add a transaction to begin.")
    with right:
        st.markdown("#### Budget progress")
        budgets = load_budgets(selected_month)
        if budgets.empty:
            st.info("No budgets set for this month yet. Open the Budgets section to add one.")
        else:
            spent = expense_df.groupby("category")["amount"].sum().to_dict() if not expense_df.empty else {}
            for _, row in budgets.iterrows():
                used = float(spent.get(row["category"], 0))
                limit = float(row["amount"])
                ratio = min(used / limit, 1.0) if limit > 0 else 0
                st.write(f"**{row['category']}** — ₹{used:,.0f} / ₹{limit:,.0f}")
                st.progress(ratio)
                if limit > 0 and used > limit:
                    st.warning(f"{row['category']} budget exceeded by ₹{used-limit:,.2f}")
    st.markdown("#### Recent transactions")
    if df.empty:
        st.info("No transactions available yet.")
    else:
        st.dataframe(df.head(8), use_container_width=True, hide_index=True)

elif page == "Add Transaction":
    st.subheader("Add a transaction")
    with st.form("add_transaction_form", clear_on_submit=True):
        tx_type = st.selectbox("Transaction type", ["Expense", "Income"])
        tx_date = st.date_input("Date", value=today, max_value=today)
        description = st.text_input("Description", placeholder="e.g. Lunch at college canteen")
        amount = st.number_input("Amount (₹)", min_value=0.01, value=100.0, step=10.0)
        suggested, source = suggest_category(description) if description.strip() else ("Food", "default")
        category_options = CATEGORIES
        default_index = category_options.index(suggested) if suggested in category_options else category_options.index("Other")
        category = st.selectbox("Category", category_options, index=default_index)
        st.caption(f"Suggested category: {suggested} ({source}). You can change it before saving.")
        submitted = st.form_submit_button("Save transaction", type="primary")
        if submitted:
            if not description.strip():
                st.error("Please enter a description.")
            elif amount <= 0:
                st.error("Amount must be greater than zero.")
            else:
                add_transaction(tx_date, description, amount, tx_type, category)
                st.success("Transaction saved successfully.")
                st.rerun()

elif page == "Transactions":
    st.subheader("Transaction history")
    if df.empty:
        st.info("No transactions have been added yet.")
    else:
        f1, f2 = st.columns(2)
        categories = ["All"] + sorted(df["category"].unique().tolist())
        chosen_cat = f1.selectbox("Filter by category", categories)
        chosen_type = f2.selectbox("Filter by type", ["All", "Expense", "Income"])
        filtered = df.copy()
        if chosen_cat != "All":
            filtered = filtered[filtered["category"] == chosen_cat]
        if chosen_type != "All":
            filtered = filtered[filtered["tx_type"] == chosen_type]
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.markdown("#### Delete a transaction")
        tx_options = {f"#{int(row.id)} | {row.description} | ₹{row.amount:.2f}": int(row.id)
                      for row in filtered.itertuples()}
        if tx_options:
            selected_label = st.selectbox("Select transaction", list(tx_options.keys()))
            if st.button("Delete selected transaction", type="secondary"):
                delete_transaction(tx_options[selected_label])
                st.success("Transaction deleted.")
                st.rerun()

elif page == "Budgets":
    st.subheader("Monthly budgets")
    with st.form("budget_form"):
        budget_month = st.text_input("Month (YYYY-MM)", value=default_month)
        budget_category = st.selectbox("Category", CATEGORIES)
        budget_amount = st.number_input("Monthly limit (₹)", min_value=0.0, value=2000.0, step=100.0)
        budget_submit = st.form_submit_button("Save / Update budget", type="primary")
        if budget_submit:
            try:
                datetime.strptime(budget_month, "%Y-%m")
                save_budget(budget_month, budget_category, budget_amount)
                st.success("Budget saved.")
                st.rerun()
            except ValueError:
                st.error("Enter month in YYYY-MM format, for example 2026-11.")
    budgets_all = load_budgets()
    st.markdown("#### Saved budgets")
    if budgets_all.empty:
        st.info("No budgets saved yet.")
    else:
        st.dataframe(budgets_all, use_container_width=True, hide_index=True)
        budget_ids = {f"#{int(row.id)} | {row.month} | {row.category}": int(row.id)
                      for row in budgets_all.itertuples()}
        selected_budget = st.selectbox("Select budget to delete", list(budget_ids.keys()))
        if st.button("Delete selected budget"):
            delete_budget(budget_ids[selected_budget])
            st.success("Budget deleted.")
            st.rerun()

elif page == "AI Insights":
    st.subheader("AI-powered spending insights")
    selected_month = st.selectbox("Select month", month_options, key="insight_month")
    for tip in make_insights(df, selected_month):
        st.markdown(f"- {tip}")
    st.divider()
    st.markdown("#### Simple spending estimate")
    if df.empty:
        st.info("Add transactions before generating an estimate.")
    else:
        exp = df[df["tx_type"] == "Expense"].copy()
        if exp.empty:
            st.info("No expense records available.")
        else:
            exp["month"] = exp["tx_date"].dt.to_period("M").astype(str)
            monthly = exp.groupby("month")["amount"].sum().sort_index()
            if len(monthly) >= 2:
                estimate = monthly.tail(3).mean()
                st.metric("Estimated next-month expenses (simple 3-month average)",
                          f"₹{estimate:,.2f}")
                st.caption("This is a basic historical average, not a guaranteed prediction.")
            else:
                st.info("At least two months of expense history are needed for this estimate.")

elif page == "AI Finance Assistant":
    render_finance_chatbot(df)

elif page == "About Project":
    st.subheader("About the project")
    st.write("""
    **AI Personal Finance Advisor** is an educational project prototype designed to help users
    record income and expenses, organise spending, set budgets and review understandable insights.

    **Technologies:** Python, Streamlit, Pandas, Scikit-learn, SQLite and Plotly.

    **AI/ML note:** The category suggestion uses a small illustrative text-classification model
    trained from sample phrases included in the source code. It is a demonstration only and
    should be improved and evaluated using a larger, properly labelled dataset before making
    performance claims.

    **Privacy:** This local prototype does not connect to bank accounts or request bank passwords.
    It is not professional financial, investment, tax or legal advice.
    """)
    st.info("Student: Shubhdeep Singh | University Roll No.: 2430332 | B.Tech CSE")
