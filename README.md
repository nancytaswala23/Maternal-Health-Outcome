# 🤱 Maternal Health Outcomes — Predictive Modeling Study

A predictive analytics application for adverse maternal outcome risk assessment, intervention effectiveness evaluation, and reproductive health equity analysis.

## 🚀 Live Demo

👉 [View on Streamlit Cloud](#) *(link after deployment)*

## 📊 Features

- **Outcomes Dashboard** — Adverse outcome rates by risk factor, delivery mode, gestational age, and intervention status
- **Risk Calculator** — Individual patient risk scoring using Gradient Boosting + Logistic Regression ensemble
- **Model Performance** — ROC curves, 5-fold cross-validation AUC, classification reports, feature importance
- **Health Equity Analysis** — Chi-square testing for racial disparities, t-test for intervention effectiveness, correlation matrix

## 🛠️ Tech Stack

| Tool | Use |
|------|-----|
| Python | Core language |
| Scikit-learn | Gradient Boosting + Logistic Regression models |
| SciPy | Chi-square, t-tests, statistical validation |
| Pandas / NumPy | Data manipulation |
| Matplotlib / Seaborn | Visualization |
| Streamlit | Web app framework |

## 📁 Project Structure

```
maternal-health-outcomes/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md
```

## ⚙️ Run Locally

```bash
git clone https://github.com/nancytaswala23/maternal-health-outcomes
cd maternal-health-outcomes
pip install -r requirements.txt
streamlit run app.py
```

## 📌 Key Findings

- **Hypertension and diabetes** are the strongest clinical risk factors for adverse outcomes
- **Enhanced prenatal care** reduces adverse outcome rates significantly (t-test p < 0.05)
- **Racial disparities** in adverse outcomes are statistically significant (chi-square p < 0.05)
- **Gradient Boosting** achieves ~0.83 ROC-AUC with 5-fold cross-validation

## 💡 Relevance

This project directly aligns with the MGB OB/GYN Department's mission to study pregnancy outcomes, evaluate effectiveness of medical interventions, and generate evidence to inform patients, providers, and policy makers.

## 👩‍💻 Author

Nancy Ketankumar Taswala — [linkedin.com/in/nancytaswala23](https://linkedin.com/in/nancytaswala23)
