# Contract Review and Risk Scoring with NLP
Break Through Tech AI Studio | Accenture1L | Fall 2026

An end-to-end Natural Language Processing (NLP) pipeline designed to identify key clauses in commercial contracts, assess potential legal risks, and generate contract-level risk classifications to support legal and procurement teams.
---

### 👥 **Team Members**

| Team Member | GitHub Handle | Contributions |
|---|---|---|
| Katie | @katieyounq | Data preprocessing, per-category evaluation, risk-scoring framework |
| Aarnav | @aarnavkhanna | Data preprocessing, model error analysis |
| Hadent | @hanhg | Exploratory data analysis, transformer development, pipeline integration |
| Vrinda | @vrinda-162 | Exploratory data analysis, transformer development, risk validation |
| Abdoul | @Abdoul-M-Diallo | Contract chunking, model evaluation, automated risk assessment |
| Aastha | @armirchandani | Contract chunking, error analysis |
| John | @johnlim6203 | Baseline modeling, transformer development, model evaluation |
| Kenneth | @KennethS777 | TF-IDF baseline, class imbalance mitigation, risk ranking validation |

**Challenge Advisor:** Adarsh Ravikumar — Accenture  
**AI Studio Coach:** Shweta Malabade — Break Through Tech

---

## 🎯 **Project Highlights**

- Processed 510 commercial contracts containing 41 expert-annotated clause categories from the Contract Understanding Atticus Dataset (CUAD).
- Generated 14,004 overlapping text chunks for multi-label clause classification.
- Developed a TF-IDF and logistic regression baseline achieving a validation micro-F1 score of 0.564.
- Implemented a BERT-based classifier with weighted binary cross-entropy loss to address class imbalance.
- Developed an explainable, four-signal risk-scoring framework with configurable weights, thresholds, and critical-risk overrides.
- Integrated clause detection and automated risk assessment into an end-to-end contract triage pipeline.
- Evaluated risk rankings against 25 independently rated contract excerpts provided by the challenge advisor.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

1. **Clone the repository**
   ```bash
   git clone https://github.com/Break-Through-Tech/Accenture-1L-contract-review-challenge.git
   cd Accenture-1L-contract-review-challenge
   ```
2. **Create an environment**
   ```bash
   # Create environment
   python -m venv .venv
   # Activation for  macOS/Linux
   source .venv/bin/activate
   # Activation for Windows PowerShell
   # .venv\Scripts\Activate.ps1
   ```
3. **Install Project Dependencies**
  ```bash
  pip install -r requirements.txt
  ```
4. **Explore Project**
   Review [Challenge-Project-Overview.md](./Challenge-Project-Overview.md)

---

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
* What would you do differently with more time/resources?
* What additional datasets or techniques would you explore?

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.

## Milestone 3 risk-scoring layer

See [setup, advisor rubric mapping, scoring and calibration commands](docs/milestone3_risk_scoring.md). The implementation is in `risk_scoring/`; initial configuration is provisional pending advisor ratings.
