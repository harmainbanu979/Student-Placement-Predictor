import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Student Placement Predictor", page_icon="🎓", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "placement_data.csv"
FEATURES = ["cgpa", "aptitude_score", "coding_score", "communication_score",
            "projects", "internships", "backlogs", "certifications"]

@st.cache_resource
def load_model():
    data = pd.read_csv(DATA_PATH)
    X, y = data[FEATURES], data["placed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=250, max_depth=8,
                                               min_samples_leaf=3, random_state=42,
                                               class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    return model, score, data

model, test_accuracy, dataset = load_model()

st.title("🎓 Student Placement Predictor")
st.caption("An academic machine-learning project to estimate placement readiness from student profile inputs.")
st.info("This is an educational demonstration trained on an illustrative synthetic dataset. It does not represent a real employer's selection process and must not be used for actual hiring decisions.")

with st.sidebar:
    st.header("About the project")
    st.write("Enter academic, aptitude, technical and experience details. The model returns an estimated placement probability and improvement suggestions.")
    st.metric("Training records", f"{len(dataset):,}")
    st.metric("Hold-out accuracy", f"{test_accuracy*100:.1f}%")
    st.caption("Accuracy is measured on the included synthetic dataset; it is not evidence of real-world performance.")

tab1, tab2, tab3 = st.tabs(["🔮 Predict placement", "📊 Dataset overview", "ℹ️ Project guide"])

with tab1:
    st.subheader("Student details")
    c1,c2,c3 = st.columns(3)
    with c1:
        cgpa_val=st.number_input("CGPA (out of 10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
        aptitude=st.slider("Aptitude score (%)",0,100,70)
        coding=st.slider("Coding score (%)",0,100,65)
    with c2:
        communication=st.slider("Communication score (%)",0,100,70)
        projects=st.number_input("Completed projects",0,20,2)
        internships=st.number_input("Internships",0,10,1)
    with c3:
        backlogs=st.number_input("Active / historical backlogs",0,20,0)
        certifications=st.number_input("Relevant certifications",0,30,2)
        st.write("")
        st.write("")

    if st.button("Predict placement probability", type="primary", use_container_width=True):
        row=pd.DataFrame([[cgpa_val,aptitude,coding,communication,projects,internships,backlogs,certifications]],columns=FEATURES)
        probability=float(model.predict_proba(row)[0][1])
        st.divider()
        st.subheader("Prediction result")
        st.metric("Estimated placement probability", f"{probability*100:.1f}%")
        st.progress(int(round(probability*100)))
        if probability >= .70:
            st.success("The model estimates a higher placement likelihood based on these inputs.")
        elif probability >= .40:
            st.warning("The model estimates a moderate placement likelihood. Focus on the improvement areas below.")
        else:
            st.error("The model estimates a lower placement likelihood. Use the suggestions as a preparation guide.")
        tips=[]
        if cgpa_val<7: tips.append("Work toward improving CGPA and strengthening core subject knowledge.")
        if aptitude<65: tips.append("Practise quantitative aptitude, logical reasoning and verbal ability.")
        if coding<65: tips.append("Practise programming fundamentals, DSA and timed coding problems.")
        if communication<65: tips.append("Improve communication through mock interviews and presentations.")
        if projects<2: tips.append("Build at least two complete projects and be ready to explain your contribution.")
        if internships<1: tips.append("Seek internships, virtual experience or practical industry projects.")
        if backlogs>0: tips.append("Clear pending backlogs and maintain a consistent academic record.")
        if certifications<2: tips.append("Complete relevant courses and certifications, prioritising practical skills.")
        st.markdown("**Suggested improvement plan**")
        if tips:
            for tip in tips: st.write("• "+tip)
        else:
            st.write("Keep practising interviews, updating your portfolio and applying consistently.")
        st.caption("The percentage is a model estimate, not a guarantee or a calibrated real-world probability.")

with tab2:
    st.subheader("Included dataset")
    a,b=st.columns(2)
    a.metric("Total records",len(dataset))
    b.metric("Placement label rate",f"{dataset['placed'].mean()*100:.1f}%")
    st.write("Feature summary")
    st.dataframe(dataset[FEATURES].describe().round(2),use_container_width=True)
    st.write("Sample records")
    st.dataframe(dataset.head(12),use_container_width=True)
    st.bar_chart(dataset["placed"].value_counts().rename(index={0:"Not placed",1:"Placed"}))

with tab3:
    st.subheader("How the system works")
    st.markdown("""
    1. **Input:** Student enters academic performance, aptitude, coding, communication and experience details.
    2. **Preprocessing:** Missing values are handled using median imputation.
    3. **Model:** A Random Forest classifier is trained using the included CSV dataset.
    4. **Output:** The app displays an estimated placement probability and actionable preparation suggestions.

    **Technology:** Python, Streamlit, Pandas, NumPy and Scikit-learn.

    **Project structure**
    - `app.py` – Streamlit website and prediction interface
    - `data/placement_data.csv` – illustrative training dataset
    - `requirements.txt` – required Python packages
    - `README.md` – installation and execution guide
    """)
    st.warning("The included dataset is synthetic and intended only for demonstrating the workflow. Replace it with a properly collected, consented and representative dataset before making research claims.")
