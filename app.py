import streamlit as st
import pandas as pd
import joblib

# ===============================
# Load ML objects
# ===============================
model = joblib.load("model.pkl")
mlb = joblib.load("mlb_skills.pkl")
feature_names = joblib.load("feature_names.pkl")   
# encoders are no longer needed because we are using key-to-value mapping
# encoders = joblib.load("encoders.pkl")             

# ===============================
# Key-to-Value Maps for Categorical Features
# ===============================
education_map = {
    'B.Sc': 1,    
    'M.Tech': 2,
    'MBA': 3,
    'B.Tech': 4,
    'PhD': 5
}

job_role_map = {
    'Cybersecurity Analyst': 1,  
    'Data Scientist': 2,
    'AI Researcher': 3,
    'Software Engineer': 4 
}

cert_map = {
    'Google ML': 4,          
    'Deep Learning Specialization': 3,
    'AWS Certified': 2,
    'None': 1               
}

# ===============================
# Streamlit UI Layout
# ===============================
st.set_page_config(page_title="AI Resume Screening", page_icon="🤖", layout="wide")

st.markdown(
    """
    <div style="background-color:#4CAF50;padding:10px;border-radius:10px">
    <h2 style="color:white;text-align:center;">🤖 AI Resume Screening App</h2>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("Enter the candidate details to get a hiring prediction.")

# -------------------------------
# Input Columns
# -------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    experience = st.slider("Experience (Years)", 0, 20, 3)
    ai_score = st.slider("AI Score (0-100)", 0, 100, 70)

with col2:
    projects = st.number_input("Projects Count", 0, 20, 5)
    education_input = st.selectbox("Education", list(education_map.keys()))

with col3:
    job_role_input = st.selectbox("Job Role", list(job_role_map.keys()))
    certification_input = st.selectbox("Certifications", list(cert_map.keys()))

# -------------------------------
# Skills Section
# -------------------------------
st.markdown("### 🛠 Select Candidate Skills")
selected_skills = st.multiselect("Skills", mlb.classes_)

# -------------------------------
# Prediction Button
# -------------------------------
st.markdown("---")
if st.button("Predict"):

    # ---------------------------
    # Preprocessing Input
    # ---------------------------
    # Map strings to numbers for the model
    input_data = pd.DataFrame({
        "Experience_(Years)": [experience],
        "Education": [education_map[education_input]],
        "Certifications": [cert_map[certification_input]],
        "Job_Role": [job_role_map[job_role_input]],
        "Projects_Count": [projects],
        "AI_Score_(0-100)": [ai_score],
    })

    # Encode skills
    skills_df = pd.DataFrame(
        mlb.transform([selected_skills]),
        columns=mlb.classes_
    )

    # Combine all features
    final_input = pd.concat([input_data, skills_df], axis=1)

    # Reorder columns as in training
    final_input = final_input.reindex(columns=feature_names, fill_value=0)

    # ---------------------------
    # Make Prediction
    # ---------------------------
    prediction = model.predict(final_input)[0]
    prediction_proba = model.predict_proba(final_input)[0]

    # ---------------------------
    # Display Results
    # ---------------------------
    st.markdown("### 🏆 Prediction Result")
    if prediction == 1:
        st.success("✅ Candidate Recommended: **Hire**")
    else:
        st.error("❌ Candidate Not Recommended: **Reject**")

    st.markdown("### 📊 Prediction Probabilities")
    st.write(f"Probability Hire: {prediction_proba[1]*100:.2f}%")
    st.write(f"Probability Reject: {prediction_proba[0]*100:.2f}%")

    # ---------------------------
    # Display Candidate Info
    # ---------------------------
    st.markdown("### 📝 Candidate Details")
    st.write({
        "Education": education_input,
        "Job Role": job_role_input,
        "Certifications": certification_input,
        "Experience (Years)": experience,
        "Projects Count": projects,
        "AI Score": ai_score,
        "Skills": selected_skills
    })
