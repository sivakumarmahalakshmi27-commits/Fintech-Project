def add_features(df):
    d = df.copy()
    d["spend_per_txn"] = d["monthly_spend_inr"] / (d["monthly_transactions"] + 1)
    d["balance_to_income"] = d["average_balance_inr"] / (d["annual_income_inr"] + 1)
    d["failed_payment_ratio"] = d["failed_payments_6m"] / (d["monthly_transactions"] * 6 + 1)
    d["tickets_per_tenure"] = d["support_tickets_6m"] / (d["account_tenure_months"] + 1)
    d["inactive_14d"] = (d["days_since_last_login"] > 14).astype(int)
    return d
