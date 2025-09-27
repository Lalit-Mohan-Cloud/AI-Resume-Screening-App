# 🤖 AI Resume Screening App

This project is a **Streamlit-based web application** that uses a trained machine learning model to assist recruiters in screening resumes and predicting whether a candidate is recommended for hiring.

The app takes candidate details such as **education, certifications, job role, skills, experience, projects, and AI assessment score**, processes the inputs, and outputs a **Hire/Reject recommendation** along with probabilities.

---

## 🚀 Features

* **Interactive Web Interface** using Streamlit
* Collects structured candidate information (Education, Job Role, Certifications, Skills, etc.)
* **Encodes categorical data** using key-to-value mappings and MultiLabelBinarizer
* Supports **multi-skill selection** with dynamic encoding
* Displays **prediction result (Hire/Reject)** with probability scores
* Shows entered candidate details for review

---

## 🛠️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/ai-resume-screening.git
cd ai-resume-screening
```

### 2. Install Dependencies

Make sure you have Python 3.8+ installed. Install all required packages:

```bash
pip install -r requirements.txt
```

### 3. Model Files

Ensure the following trained model and preprocessing objects are present in the project folder:

* `model.pkl` → Trained machine learning model
* `mlb_skills.pkl` → MultiLabelBinarizer fitted on skills
* `feature_names.pkl` → List of feature names used during training

---

## ▶️ Running the App

Run the Streamlit app locally:

```bash
streamlit run app.py
```

Then, open the provided local URL in your browser.

---

## 📂 Project Structure

```
ai-resume-screening/
│── app.py                 # Main Streamlit application
│── model.pkl              # Trained ML model
│── mlb_skills.pkl         # MultiLabelBinarizer for skills
│── feature_names.pkl      # Feature ordering from training
│── requirements.txt       # Project dependencies
│── README.md              # Documentation
```

---

## 🧠 Model Workflow

1. **Input Features Collected**:

   * Experience (Years)
   * Education (mapped via `education_map`)
   * Job Role (mapped via `job_role_map`)
   * Certifications (mapped via `cert_map`)
   * AI Score (0–100)
   * Projects Count
   * Skills (encoded using `mlb_skills.pkl`)

2. **Preprocessing**:

   * Numerical and categorical values mapped to training values
   * Skills encoded into a binary vector
   * Features aligned with training feature order (`feature_names.pkl`)

3. **Prediction**:

   * Model predicts `Hire (1)` or `Reject (0)`
   * Probability of each outcome displayed

---

## 🖥️ Usage

1. Enter candidate details (experience, education, job role, certification, skills, etc.).
2. Click **Predict**.
3. View prediction results:

   * ✅ **Hire** → Candidate recommended
   * ❌ **Reject** → Candidate not recommended
4. Review probability breakdown and entered candidate details.

---

## 📦 Requirements

* Python 3.8+
* Streamlit
* pandas
* scikit-learn
* joblib

Install via:

```bash
pip install streamlit pandas scikit-learn joblib
```

---

## 🌟 Future Enhancements

* Add **resume text parsing (NLP)** to automatically extract candidate details
* Improve model by training on larger, real-world hiring datasets
* Integrate **confidence scoring & interpretability** (SHAP/LIME)
* Deploy on **Streamlit Cloud / Hugging Face Spaces / AWS**

---

## 👨‍💻 Author

Developed by **Lalit Mohan**.
Feel free to fork, contribute, or suggest improvements! 🚀

---
