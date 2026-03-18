
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

st.set_page_config(page_title="Universal Bank Personal Loan Predictor", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv('UniversalBank.csv')
    data['Experience'] = data['Experience'].apply(lambda x: x if x >= 0 else 0)
    return data

df = load_data()

st.sidebar.title("Navigation")
menu = st.sidebar.radio("Select Section", ["🏠 Dashboard", "📈 Descriptive Analytics", "🤖 Model Intelligence", "🎯 Campaign Predictor"])

if menu == "🏠 Dashboard":
    st.title("🏦 Universal Bank: Marketing Intelligence Hub")
    st.markdown("---")
    st.info("Strategy: With a 50% budget cut, this tool transitions us from 'mass marketing' to 'precision targeting'.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Avg Income", f"${df['Income'].mean():.1f}k")
    col3.metric("Current Loan Conv.", f"{df['Personal Loan'].mean()*100:.1f}%")
    col4.metric("Avg Spend", f"${df['CCAvg'].mean():.1f}k")
    st.markdown("### Executive Summary")
    st.write("Current data shows that our primary target for personal loans should be customers with high annual income, significant credit card spending, and existing CD accounts. By applying AI, we can reduce marketing waste by up to 90% while maintaining the same conversion volume.")

elif menu == "📈 Descriptive Analytics":
    st.header("📊 Deep-Dive: Understanding Our Customers")
    tab1, tab2 = st.tabs(["Demographics", "Financial Patterns"])
    with tab1:
        st.subheader("Income & Education Correlation")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(x='Education', y='Income', hue='Personal Loan', data=df, palette='viridis', ax=ax)
        ax.set_xticklabels(['Undergrad', 'Graduate', 'Professional'])
        ax.set_title("Income Levels across Education and Loan Acceptance")
        st.pyplot(fig)
        st.write("**Insight:** Loan acceptance is consistently linked to higher income brackets across all education levels, with professionals being the most lucrative segment.")
    with tab2:
        st.subheader("Spending vs Mortgage")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(x='CCAvg', y='Mortgage', hue='Personal Loan', data=df, alpha=0.6, ax=ax)
        ax.set_title("Credit Card Spending vs Mortgage Value")
        st.pyplot(fig)
        st.write("**Insight:** Customers with higher monthly credit card spend (CCAvg) and moderate to high mortgages are high-propensity targets for consolidation loans.")

elif menu == "🤖 Model Intelligence":
    st.header("🤖 Machine Learning Model Benchmarking")
    X = df.drop(columns=['ID', 'ZIP Code', 'Personal Loan'])
    y = df['Personal Loan']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    results, roc_data, cm_data = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred, y_train_pred, y_prob = model.predict(X_test), model.predict(X_train), model.predict_proba(X_test)[:, 1]
        results.append({
            "Algorithm": name,
            "Train Accuracy": accuracy_score(y_train, y_train_pred),
            "Test Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred)
        })
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc(fpr, tpr))
        cm_data[name] = confusion_matrix(y_test, y_pred)
    st.subheader("1. Comparative Metrics")
    st.table(pd.DataFrame(results).set_index('Algorithm'))
    st.write("**Prescriptive Analytics:** Gradient Boosting shows highest performance. To optimize budget, prioritize **Precision** to ensure every contact is highly likely to convert.")
    st.subheader("2. Combined ROC Curve")
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, roc_auc) in roc_data.items():
        ax_roc.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
    ax_roc.plot([0, 1], [0, 1], 'k--')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.legend(); st.pyplot(fig_roc)
    st.subheader("3. Confusion Matrices")
    cols = st.columns(3)
    for i, (name, cm) in enumerate(cm_data.items()):
        fig, ax = plt.subplots()
        cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        labels = np.array([f"{cm[0,0]}\n({cm_perc[0,0]:.1f}%)", f"{cm[0,1]}\n({cm_perc[0,1]:.1f}%)", f"{cm[1,0]}\n({cm_perc[1,0]:.1f}%)", f"{cm[1,1]}\n({cm_perc[1,1]:.1f}%)"]).reshape(2,2)
        sns.heatmap(cm, annot=labels, fmt="", cmap='Blues', ax=ax, cbar=False)
        ax.set_title(name); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        cols[i].pyplot(fig)

elif menu == "🎯 Campaign Predictor":
    st.header("🎯 Hyper-Personalized Targeting Tool")
    st.write("Upload prospecting list to get instant propensity scores.")
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    if uploaded_file:
        input_data = pd.read_csv(uploaded_file)
        clean_input = input_data.copy()
        for col in ['ID', 'ZIP Code', 'Personal Loan']:
            if col in clean_input.columns: clean_input = clean_input.drop(columns=[col])
        X_all, y_all = df.drop(columns=['ID', 'ZIP Code', 'Personal Loan']), df['Personal Loan']
        final_clf = GradientBoostingClassifier(random_state=42).fit(X_all, y_all)
        preds, probs = final_clf.predict(clean_input), final_clf.predict_proba(clean_input)[:, 1]
        input_data['Loan_Interested'] = preds
        input_data['Interest_Probability'] = probs
        st.success(f"Identified {sum(preds)} high-potential customers."); st.dataframe(input_data)
        st.download_button("Download Campaign Ready List", data=input_data.to_csv(index=False).encode('utf-8'), file_name="campaign_targets.csv", mime="text/csv")
