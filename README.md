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

Developed in collaboration with Accenture through the Break Through Tech AI Studio program, this project explores how natural language processing can streamline commercial contract review.

Manually reviewing lengthy contracts can be time-consuming for legal and procurement teams. Our pipeline identifies relevant contractual clauses, evaluates potential risks, and generates explainable Low, Medium, or High risk classifications to help reviewers prioritize contracts.

The system is designed to support human decision-making rather than replace professional legal judgment.

---

## 📊 Data Exploration

The project utilizes CUAD v1, an expert-annotated dataset containing 510 commercial contracts, 41 clause categories, and 13,823 annotated answer spans.

### Dataset Distribution

| Split | Contracts | Text Chunks |
|---|---:|---:|
| Training | 326 | 9,592 |
| Validation | 82 | 1,921 |
| Testing | 102 | 2,491 |
| Total | 510 | 14,004 |

Preprocessing included text cleaning, category standardization, annotation mapping, and contract-level splitting to prevent data leakage.

Contracts were divided into 450-token chunks with a 50-token overlap to accommodate transformer input limitations.

Exploratory data analysis revealed significant class imbalance and variation in contract lengths, motivating the implementation of weighted classification techniques.

See [Dataset Documentation](data/README.md).

---

## 🧠 **Model Development**

### TF-IDF Baseline

A TF-IDF vectorizer combined with One-vs-Rest logistic regression established a baseline for multi-label clause classification. Balanced class weights were used to address underrepresented categories.

### BERT Transformer

The `bert-base-uncased` model was used to capture contextual relationships within contractual language.

Weighted binary cross-entropy loss and category-specific classification thresholds were incorporated to address class imbalance and improve clause detection.

### Risk-Scoring Framework

The pipeline evaluates four risk signals:

| Signal | Description |
|---|---|
| Missing Protections | Missing essential contractual protections |
| Financial Exposure | Uncapped liability or open-ended indemnification |
| One-Sided Rights | Unilateral termination provisions |
| Renewal and IP Clarity | Unfavorable renewal terms or ambiguous IP ownership |

These signals are combined into a weighted risk score ranging from 0 to 100.

| Risk Level | Score |
|---|---|
| Low | Below 25 |
| Medium | 25 to below 60 |
| High | 60–100 |

Critical-risk overrides and human-review recommendations are incorporated when necessary. The scoring configuration remains provisional.

See [Risk-Scoring Documentation](docs/milestone3_risk_scoring.md).

---

## 📈 **Results & Key Findings**

### TF-IDF Baseline Performance

| Metric | Result |
|---|---:|
| Micro Precision | 47.35% |
| Micro Recall | 69.68% |
| Micro-F1 | 56.38% |
| Macro-F1 | 45.82% |

The initial BERT experiment produced zero validation F1 at a fixed threshold of 0.5, motivating the implementation of weighted loss and category-specific thresholds. Final comparative performance requires further verification.

### Contract-Level Risk Assessment

| Classification | Contracts |
|---|---:|
| High | 52 |
| Medium | 12 |
| Low | 2 |
| Human Review Required | 36 |
| Total | 102 |

The integrated pipeline passed structural validation. However, these classifications have not been independently verified for overall legal risk accuracy.

### Risk Ranking Validation

Automated risk scores were compared against 25 independently rated contract excerpts from the challenge advisor.

| Metric | Result |
|---|---:|
| Evaluation Coverage | 76% |
| Spearman Correlation | 0.2648 |
| Risk Bucket Agreement | 47.37% |
| Threshold Sensitivity (55–65) | 0% prediction changes |

The results demonstrated weak positive alignment with advisor judgments and highlighted the need for further calibration. Agreement and correlation were calculated using the 19 resolved examples.

See [Risk Ranking Validation](docs/milestone3_task3_validation.md) for the complete methodology and findings.

---

## 🚀 **Next Steps**

- Calibrate risk-scoring weights and thresholds using additional advisor-labeled development examples.
- Improve classification performance for underrepresented clause categories.
- Compare weighted BERT performance against the TF-IDF baseline.
- Explore legal-domain transformer models such as Legal-BERT.
- Improve contextual risk assessment and evidence extraction.
- Continue to develop an interactive interface for contract review.

Current limitations include class imbalance, limited advisor-rated examples, provisional risk weights, and difficulty interpreting complex contractual language.

---

## 📝 **License**

The CUAD dataset is distributed under the [CC BY 4.0 License](https://creativecommons.org/licenses/by/4.0/).
---


## 🙏 **Acknowledgements** 

Special thanks to our Challenge Advisor, Adarsh Ravikumar, and AI Studio Coach, Ananya Devarakonda, for their guidance and support throughout the project.


