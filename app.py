import io
import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
st.markdown(
    """
    <style>
    .metric-container > div {background:#0e1117;border-radius:8px;padding:12px;margin-bottom:8px}
    .stMetric {text-align:center}
    .css-1d391kg, .stApp {background-color:#0e1117}
    .stButton>button {background:#2b6cb0;color:#fff;border-radius:6px}
    .stDownloadButton>button {background:#805AD5;color:#fff;border-radius:6px}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Fraud Detection Dashboard")

with st.sidebar:
    st.header("Données")
    uploaded_file = st.file_uploader("CSV des transactions", type=["csv"])
    st.header("Modèles")
    use_log = st.checkbox("Régression Logistique", value=True)
    use_svm = st.checkbox("SVM", value=True)
    balanced = st.checkbox("Class weight balanced", value=True)
    svm_kernel = st.selectbox("SVM kernel", ["linear", "rbf"], index=0)
    svm_C = st.slider("SVM C", 0.01, 10.0, 1.0, 0.01)
    log_max_iter = st.slider("LogReg max_iter", 200, 2000, 1000, 100)
    st.header("Seuil & Coûts")
    cost_fp = st.number_input("Coût Faux Positif", min_value=0.0, value=1.0)
    cost_fn = st.number_input("Coût Faux Négatif", min_value=0.0, value=5.0)
    st.header("Affichage")
    palette = st.selectbox("Palette", ["Indigo", "Turquoise", "Orange", "Rose"], index=0)

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    if "Timestamp" in df.columns:
        try:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        except Exception:
            pass
        if pd.api.types.is_datetime64_any_dtype(df["Timestamp"]):
            df["Hour"] = df["Timestamp"].dt.hour
            df["Day"] = df["Timestamp"].dt.day
            df["Month"] = df["Timestamp"].dt.month
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    imputer = SimpleImputer(strategy="mean")
    df[num_cols] = imputer.fit_transform(df[num_cols])
    to_drop = [
        "Transaction_ID",
        "User_ID",
        "Timestamp",
        "Location",
        "Merchant_Category",
        "Device_Type",
        "Authentication_Method",
    ]
    existing = [c for c in to_drop if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
    df = pd.get_dummies(df, drop_first=True)
    return df

def train_and_evaluate(df: pd.DataFrame, use_log=True, use_svm=True, balanced=True, svm_kernel="linear", svm_C=1.0, log_max_iter=1000):
    X = df.drop("Fraud_Label", axis=1)
    y = df["Fraud_Label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    log_model = None
    y_pred_log = None
    y_proba_log = None
    if use_log:
        log_model = LogisticRegression(max_iter=log_max_iter, class_weight=("balanced" if balanced else None))
        log_model.fit(X_train_s, y_train)
        y_pred_log = log_model.predict(X_test_s)
        y_proba_log = log_model.predict_proba(X_test_s)[:, 1]
    svm_model = None
    y_pred_svm = None
    y_proba_svm = None
    if use_svm:
        svm_model = SVC(kernel=svm_kernel, C=svm_C, probability=True, class_weight=("balanced" if balanced else None), random_state=42)
        svm_model.fit(X_train_s, y_train)
        y_pred_svm = svm_model.predict(X_test_s)
        y_proba_svm = svm_model.predict_proba(X_test_s)[:, 1]
    fpr_lr = tpr_lr = auc_lr = None
    fpr_svm = tpr_svm = auc_svm = None
    if y_proba_log is not None:
        fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_log)
        auc_lr = roc_auc_score(y_test, y_proba_log)
    if y_proba_svm is not None:
        fpr_svm, tpr_svm, _ = roc_curve(y_test, y_proba_svm)
        auc_svm = roc_auc_score(y_test, y_proba_svm)
    best_threshold_lr = None
    best_threshold_svm = None
    if y_proba_log is not None:
        bf1 = 0.0
        bt = 0.5
        for th in np.arange(0.1, 0.9, 0.01):
            f1 = f1_score(y_test, (y_proba_log >= th).astype(int))
            if f1 > bf1:
                bf1 = f1
                bt = th
        best_threshold_lr = bt
    if y_proba_svm is not None:
        bf1 = 0.0
        bt = 0.5
        for th in np.arange(0.1, 0.9, 0.01):
            f1 = f1_score(y_test, (y_proba_svm >= th).astype(int))
            if f1 > bf1:
                bf1 = f1
                bt = th
        best_threshold_svm = bt
    rows = []
    if y_pred_log is not None and y_proba_log is not None:
        rows.append([
            "Régression Logistique",
            accuracy_score(y_test, y_pred_log),
            precision_score(y_test, y_pred_log),
            recall_score(y_test, y_pred_log),
            f1_score(y_test, y_pred_log),
        ])
        rows.append([
            "Régression Logistique (optimisé)",
            accuracy_score(y_test, (y_proba_log >= best_threshold_lr).astype(int)),
            precision_score(y_test, (y_proba_log >= best_threshold_lr).astype(int)),
            recall_score(y_test, (y_proba_log >= best_threshold_lr).astype(int)),
            f1_score(y_test, (y_proba_log >= best_threshold_lr).astype(int)),
        ])
    if y_pred_svm is not None and y_proba_svm is not None:
        rows.append([
            "SVM",
            accuracy_score(y_test, y_pred_svm),
            precision_score(y_test, y_pred_svm),
            recall_score(y_test, y_pred_svm),
            f1_score(y_test, y_pred_svm),
        ])
        rows.append([
            "SVM (optimisé)",
            accuracy_score(y_test, (y_proba_svm >= best_threshold_svm).astype(int)),
            precision_score(y_test, (y_proba_svm >= best_threshold_svm).astype(int)),
            recall_score(y_test, (y_proba_svm >= best_threshold_svm).astype(int)),
            f1_score(y_test, (y_proba_svm >= best_threshold_svm).astype(int)),
        ])
    final_df = pd.DataFrame(rows, columns=["Modèle", "Accuracy", "Precision", "Recall", "F1-Score"]) if rows else pd.DataFrame(columns=["Modèle", "Accuracy", "Precision", "Recall", "F1-Score"])
    X_s_full = scaler.transform(X)
    y_proba_log_full = None
    y_proba_svm_full = None
    if log_model is not None:
        y_proba_log_full = log_model.predict_proba(X_s_full)[:, 1]
    if svm_model is not None:
        y_proba_svm_full = svm_model.predict_proba(X_s_full)[:, 1]
    return {
        "X": X,
        "y_test": y_test,
        "y_pred_log": y_pred_log,
        "y_proba_log": y_proba_log,
        "y_pred_svm": y_pred_svm,
        "y_proba_svm": y_proba_svm,
        "y_proba_log_full": y_proba_log_full,
        "y_proba_svm_full": y_proba_svm_full,
        "fpr_lr": fpr_lr,
        "tpr_lr": tpr_lr,
        "fpr_svm": fpr_svm,
        "tpr_svm": tpr_svm,
        "auc_lr": auc_lr,
        "auc_svm": auc_svm,
        "final_df": final_df,
        "best_threshold_lr": best_threshold_lr,
        "best_threshold_svm": best_threshold_svm,
        "svm_model": svm_model,
        "log_model": log_model,
    }

if uploaded_file is None:
    st.info("Importez un CSV pour construire le dashboard.")
else:
    raw = uploaded_file.read()
    df = pd.read_csv(io.BytesIO(raw))
    if palette == "Indigo":
        primary, accent = "#2b6cb0", "#805AD5"
        sns.set_palette(["#2b6cb0", "#805AD5", "#63B3ED", "#B794F4"])
    elif palette == "Turquoise":
        primary, accent = "#2C7A7B", "#38B2AC"
        sns.set_palette(["#2C7A7B", "#38B2AC", "#81E6D9", "#285E61"])
    elif palette == "Orange":
        primary, accent = "#DD6B20", "#ED8936"
        sns.set_palette(["#DD6B20", "#ED8936", "#F6AD55", "#9A3412"])
    else:
        primary, accent = "#D53F8C", "#F687B3"
        sns.set_palette(["#D53F8C", "#F687B3", "#FED7E2", "#97266D"])
    st.markdown(
        f"""
        <style>
        .stApp {{background-color:#0e1117}}
        .stButton>button {{background: linear-gradient(90deg,{primary},{accent}); color:#fff; border:none; border-radius:10px; padding:10px 16px}}
        .stDownloadButton>button {{background:{accent}; color:#fff; border:none; border-radius:10px; padding:10px 16px}}
        .stTabs [role="tab"] {{background:#0e1117; color:#cbd5e1; border:none; padding:10px 16px; border-radius:8px}}
        .stTabs [role="tab"][aria-selected="true"] {{background:{primary}; color:white}}
        .stMetric {{text-align:center}}
        </style>
        """,
        unsafe_allow_html=True,
    )
    data = preprocess(df.copy())
    if "Fraud_Label" not in data.columns:
        st.error("La colonne 'Fraud_Label' est requise.")
    else:
        filt_df = df.copy()
        with st.sidebar:
            st.header("Filtres")
            amt_min = float(filt_df["Transaction_Amount"].min()) if "Transaction_Amount" in filt_df.columns else 0.0
            amt_max = float(filt_df["Transaction_Amount"].max()) if "Transaction_Amount" in filt_df.columns else 1.0
            if amt_max <= amt_min:
                amt_max = amt_min + 1.0
            r = st.slider("Montant", amt_min, amt_max, (amt_min, amt_max))
            mask = pd.Series(True, index=filt_df.index)
            if "Transaction_Amount" in filt_df.columns:
                mask &= (filt_df["Transaction_Amount"].between(r[0], r[1]))
            if "Transaction_Type" in filt_df.columns:
                opts = ["Tous"] + sorted(filt_df["Transaction_Type"].unique().tolist())
                val = st.selectbox("Type de transaction", opts)
                if val != "Tous":
                    mask &= (filt_df["Transaction_Type"] == val)
            if "Card_Type" in filt_df.columns:
                opts = ["Tous"] + sorted(filt_df["Card_Type"].unique().tolist())
                val = st.selectbox("Type de carte", opts)
                if val != "Tous":
                    mask &= (filt_df["Card_Type"] == val)
            if "Is_Weekend" in filt_df.columns:
                w = st.selectbox("Week-end", ["Tous", "Oui", "Non"], index=0)
                if w == "Oui":
                    mask &= (filt_df["Is_Weekend"] == 1)
                elif w == "Non":
                    mask &= (filt_df["Is_Weekend"] == 0)
        view_df = filt_df[mask]
        res = train_and_evaluate(data, use_log=use_log, use_svm=use_svm, balanced=balanced, svm_kernel=svm_kernel, svm_C=svm_C, log_max_iter=log_max_iter)
        tabs = st.tabs(["Aperçu", "Modélisation", "Seuil", "Importance", "Transactions", "Export"])
        with tabs[0]:
            col1, col2, col3 = st.columns(3, gap="small")
            with col1:
                st.metric("Taille", f"{len(df):,}")
            with col2:
                rate = df["Fraud_Label"].mean() if "Fraud_Label" in df.columns else 0
                st.metric("Taux de fraude", f"{rate:.2%}")
            with col3:
                st.metric("Meilleur F1", f"{res['final_df']['F1-Score'].max() if len(res['final_df']) else 0:.3f}")
            st.dataframe(view_df.head(20), use_container_width=True)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            sns.countplot(x="Fraud_Label", data=df, ax=ax)
            st.pyplot(fig)
        with tabs[1]:
            st.dataframe(res["final_df"].round(3), use_container_width=True)
            norm = st.radio("Normalisation", ["aucune", "true", "pred", "all"], index=0)
            fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
            if res["y_pred_log"] is not None:
                cm_lr = confusion_matrix(res["y_test"], res["y_pred_log"], normalize=(None if norm=="aucune" else norm))
                sns.heatmap(cm_lr, annot=True, cmap="Blues", ax=ax2[0])
                ax2[0].set_title("LogReg")
            if res["y_pred_svm"] is not None:
                cm_svm = confusion_matrix(res["y_test"], res["y_pred_svm"], normalize=(None if norm=="aucune" else norm))
                sns.heatmap(cm_svm, annot=True, cmap="Reds", ax=ax2[1])
                ax2[1].set_title("SVM")
            st.pyplot(fig2)
            fig3, ax3 = plt.subplots(figsize=(6, 4.5))
            if res["fpr_lr"] is not None:
                ax3.plot(res["fpr_lr"], res["tpr_lr"], label=f"LogReg (AUC={res['auc_lr']:.3f})")
            if res["fpr_svm"] is not None:
                ax3.plot(res["fpr_svm"], res["tpr_svm"], label=f"SVM (AUC={res['auc_svm']:.3f})")
            ax3.plot([0,1],[0,1], linestyle="--")
            ax3.legend(loc="lower right")
            ax3.grid(alpha=0.3)
            st.pyplot(fig3)
        with tabs[2]:
            choice = st.selectbox("Modèle", [m for m in ["SVM", "Régression Logistique"] if (m=="SVM" and res["y_proba_svm"] is not None) or (m=="Régression Logistique" and res["y_proba_log"] is not None)])
            default_th = res["best_threshold_svm"] if choice == "SVM" else res["best_threshold_lr"]
            th = st.slider("Seuil", 0.0, 1.0, float(default_th if default_th is not None else 0.5), 0.01)
            y_true = res["y_test"]
            y_proba = res["y_proba_svm"] if choice == "SVM" else res["y_proba_log"]
            y_pred_th = (y_proba >= th).astype(int)
            colm1, colm2, colm3, colm4 = st.columns(4)
            colm1.metric("Accuracy", f"{accuracy_score(y_true, y_pred_th):.3f}")
            colm2.metric("Precision", f"{precision_score(y_true, y_pred_th):.3f}")
            colm3.metric("Recall", f"{recall_score(y_true, y_pred_th):.3f}")
            colm4.metric("F1", f"{f1_score(y_true, y_pred_th):.3f}")
            fig4, ax4 = plt.subplots(figsize=(5, 4))
            cm_opt = confusion_matrix(y_true, y_pred_th)
            sns.heatmap(cm_opt, annot=True, fmt="d", cmap="Purples", ax=ax4)
            st.pyplot(fig4)
            ts = np.arange(0.05, 0.95, 0.01)
            costs = []
            for t in ts:
                yp = (y_proba >= t).astype(int)
                cm = confusion_matrix(y_true, yp)
                fp = cm[0,1]
                fn = cm[1,0]
                costs.append(fp*cost_fp + fn*cost_fn)
            figc, axc = plt.subplots(figsize=(6, 3.5))
            axc.plot(ts, costs, color=accent)
            axc.axvline(th, color=primary, linestyle="--")
            st.pyplot(figc)
        with tabs[3]:
            if svm_kernel == "linear" and res["svm_model"] is not None:
                coeffs = res["svm_model"].coef_
                imp = np.mean(np.abs(coeffs), axis=0)
                imp_df = pd.DataFrame({"Feature": res["X"].columns, "Importance": imp}).sort_values("Importance", ascending=False)
                fig5, ax5 = plt.subplots(figsize=(7, 5))
                sns.barplot(x="Importance", y="Feature", data=imp_df.head(15), ax=ax5)
                st.pyplot(fig5)
            else:
                st.info("Importance disponible avec SVM linéaire.")
        with tabs[4]:
            model_choice = st.selectbox("Probabilité selon", [m for m in ["SVM", "Régression Logistique"] if (m=="SVM" and res["y_proba_svm_full"] is not None) or (m=="Régression Logistique" and res["y_proba_log_full"] is not None)])
            proba = res["y_proba_svm_full"] if model_choice == "SVM" else res["y_proba_log_full"]
            tsel = st.slider("Seuil décision", 0.0, 1.0, float((res["best_threshold_svm"] if model_choice=="SVM" else res["best_threshold_lr"]) or 0.5), 0.01)
            pred = (proba >= tsel).astype(int)
            out = view_df.copy()
            out = out.assign(Probabilité=proba, Décision=pred)
            topn = st.slider("Top N à risque", 10, 500, 50, 10)
            st.dataframe(out.sort_values("Probabilité", ascending=False).head(topn), use_container_width=True)
        with tabs[5]:
            if res["final_df"] is not None:
                st.download_button("Télécharger comparaison modèles (CSV)", data=res["final_df"].to_csv(index=False), file_name="model_comparison.csv")
            model_choice = "SVM" if res["y_proba_svm_full"] is not None else "Régression Logistique"
            proba = res["y_proba_svm_full"] if model_choice == "SVM" else res["y_proba_log_full"]
            if proba is not None:
                export = df.copy().assign(Probabilité=proba)
                st.download_button("Télécharger prédictions complètes (CSV)", data=export.to_csv(index=False), file_name="predictions.csv")