# To Run Streamlit - streamlit run fintech.py 

import streamlit as st, pandas as pd, joblib
from features import add_features

st.set_page_config(page_title="FinTech Churn Predictor", page_icon="🏦", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("outputs/churn_risk_report.csv")

@st.cache_data
def load_importance():
    return pd.read_csv("outputs/feature_importance.csv", index_col=0)

bundle = load_model()
model, thr = bundle["pipeline"], bundle["threshold"]
data = load_data()

def risk_label(p):
    return "High" if p >= thr else "Medium" if p >= 0.5 else "Low"

st.sidebar.title("🏦 FinTech Churn")
page = st.sidebar.radio("Go to", ["Customer Churn Prediction", "Business Insights & Recommendations"])
st.sidebar.caption(f"Model: {bundle['model_name']}\n\nHigh-risk threshold: {thr}")

# =====================================================================
# PAGE 1: CHURN PREDICTION AND CUSTOMER DETAILS
# =====================================================================
if page == "Customer Churn Prediction":
    st.title("🔮 Customer Churn Prediction")
    tab1, tab2 = st.tabs(["Predict for a customer", "Look up an existing customer"])

    with tab1:
        st.write("Enter the customer's details to get the 90-day churn probability.")
        c1, c2, c3 = st.columns(3)
        age = c1.slider("Age", 18, 80, 35)
        region = c1.selectbox("Region", sorted(data["region"].unique()))
        emp = c1.selectbox("Employment type", sorted(data["employment_type"].unique()))
        income = c1.number_input("Annual income (₹)", 0, 10_000_000, 600000, step=10000)
        goal = c1.checkbox("Has savings goal", True)
        tenure = c2.slider("Account tenure (months)", 0, 240, 24)
        plan = c2.selectbox("App plan", sorted(data["app_plan"].unique()))
        seg = c2.selectbox("Risk segment", sorted(data["risk_segment"].unique()))
        txns = c2.slider("Monthly transactions", 0, 100, 8)
        auto = c2.checkbox("Auto-save enabled", True)
        spend = c3.number_input("Monthly spend (₹)", 0, 1_000_000, 800, step=100)
        bal = c3.number_input("Average balance (₹)", 0, 10_000_000, 9000, step=500)
        failed = c3.slider("Failed payments (6m)", 0, 10, 0)
        tickets = c3.slider("Support tickets (6m)", 0, 10, 1)
        login = c3.slider("Days since last login", 0, 180, 5)

        if st.button("Predict churn risk", type="primary"):
            row = pd.DataFrame([{"age": age, "region": region, "employment_type": emp,
                "annual_income_inr": income, "account_tenure_months": tenure, "app_plan": plan,
                "risk_segment": seg, "monthly_transactions": txns, "monthly_spend_inr": spend,
                "average_balance_inr": bal, "failed_payments_6m": failed,
                "support_tickets_6m": tickets, "days_since_last_login": login,
                "has_savings_goal": int(goal), "auto_save_enabled": int(auto)}])
            caps = {"age": (18, 64), "annual_income_inr": (0, 129908), "monthly_transactions": (0, 16),
                    "monthly_spend_inr": (0, 1681.72), "average_balance_inr": (0, 18853.18),
                    "failed_payments_6m": (0, 2.5), "support_tickets_6m": (0, 2.5),
                    "days_since_last_login": (0, 28.5)}
            for col_name, (lo, hi) in caps.items():
                row[col_name] = row[col_name].clip(lo, hi)
            p = model.predict_proba(add_features(row))[0, 1]
            risk = risk_label(p)
            m1, m2 = st.columns(2)
            m1.metric("Churn probability", f"{p:.1%}")
            m2.metric("Risk category", risk)
            st.progress(float(min(p, 1.0)))
            if risk == "High":
                st.error("High risk: immediate personal outreach, a retention offer, and fix any payment failures.")
            elif risk == "Medium":
                st.warning("Medium risk: engagement nudges, savings-goal prompts, and encourage auto-save.")
            else:
                st.success("Low risk: keep engaged with loyalty rewards and plan-upgrade offers.")

    with tab2:
        st.write("Look up the stored churn details of an existing customer.")
        cid = st.text_input("Customer ID", placeholder="e.g. FS100000")
        if cid:
            match = data[data["customer_id"].str.upper() == cid.strip().upper()]
            if match.empty:
                st.error("Customer ID not found.")
            else:
                r = match.iloc[0]
                a, b, c = st.columns(3)
                a.metric("Churn probability", f"{r['churn_probability']:.1%}")
                b.metric("Risk category", r["risk_category"])
                c.metric("Actual churn (90d)", "Yes" if r["churn_90d"] == 1 else "No")
                st.dataframe(match.T.astype(str).rename(columns={match.index[0]: "value"}))

    st.divider()
    st.subheader("Portfolio risk overview")
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(data):,}")
    b.metric("Actual churn rate", f"{data['churn_90d'].mean():.1%}")
    c.metric("High-risk customers", f"{(data['risk_category'] == 'High').sum():,}")
    d.metric("Medium-risk customers", f"{(data['risk_category'] == 'Medium').sum():,}")
    st.bar_chart(data["risk_category"].value_counts())

# =====================================================================
# PAGE 2: BUSINESS INSIGHTS AND RECOMMENDATIONS
# =====================================================================
else:
    st.title("💡 Business Insights & Recommendations")

    st.subheader("1. What drives churn")
    fi = load_importance()
    st.bar_chart(fi.head(10))
    st.caption("Permutation importance on validation data (higher = the model relies on it more).")

    st.subheader("2. Churn patterns in the data")
    col = st.selectbox("Churn rate (%) by:", ["risk_segment", "has_savings_goal", "auto_save_enabled",
                                              "app_plan", "region", "employment_type"])
    st.bar_chart(data.groupby(col)["churn_90d"].mean() * 100)

    st.markdown("""
**Key findings from EDA and modelling**
- Overall churn is **5%**, a heavily imbalanced target.
- Customers in the **High risk segment churn at about 12%**, versus about 3.5% for Low.
- **Failed payments** are the strongest signal: churners average 0.78 failures versus 0.34 for stayers.
- **Newer customers leave sooner**: churners average 27 months of tenure versus 37.
- **More support tickets** and **longer gaps since last login** go with higher churn.
- **Auto-save users churn less**: about 3.8% versus 5.7% without it.
- Age, region and employment type show little relationship with churn.
""")

    st.subheader("3. Retention recommendations by risk level")
    n_high = (data["risk_category"] == "High").sum()
    n_med = (data["risk_category"] == "Medium").sum()
    n_low = (data["risk_category"] == "Low").sum()
    h, m, l = st.columns(3)
    with h:
        st.error(f"**High risk: {n_high:,} customers**")
        st.markdown("- Personal call from a relationship manager\n- Targeted cashback or higher interest offer\n- Resolve failed payments and open support tickets first")
    with m:
        st.warning(f"**Medium risk: {n_med:,} customers**")
        st.markdown("- Push and email nudges\n- Prompt to set a savings goal\n- Encourage turning on auto-save")
    with l:
        st.success(f"**Low risk: {n_low:,} customers**")
        st.markdown("- Loyalty rewards\n- Offer upgrade to Plus or Premium\n- Keep communication light")

    st.markdown("""
**Other actions**
- Build an **onboarding programme for the first 6 to 12 months**, since early-tenure customers churn more.
- Add **payment-failure alerts and quick fixes**, as failed payments are the top driver.
- Promote **auto-save and savings goals** at sign-up.
""")

    st.subheader("4. Highest-risk customers")
    top = data.sort_values("churn_probability", ascending=False).head(50)
    st.dataframe(top)
    st.download_button("Download full risk report (CSV)", data.to_csv(index=False),
                       "churn_risk_report.csv", "text/csv")