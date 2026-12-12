# Project Architecture

## End-to-End Machine Learning Workflow

```mermaid
flowchart TD

    A[Raw Customer Dataset] --> B[Data Understanding]

    B --> C[Data Cleaning]

    C --> D[Exploratory Data Analysis]

    D --> E[Feature Engineering]

    E --> F[Training and Test Split]

    F --> G[Baseline Classification]

    G --> H[Advanced Classification]

    H --> I[Hyperparameter Tuning]

    I --> J[Threshold Selection]

    J --> K[Independent Model Evaluation]

    K --> L[Saved Model Pipeline]

    L --> M[Streamlit Application]

    M --> N[Single Customer Prediction]

    M --> O[Batch Customer Prediction]

    N --> P[Customer Risk Assessment]

    O --> P

    P --> Q[Retention Recommendations]
```

## Deployment Architecture

```mermaid
flowchart TD

    A[Business User] --> B[Streamlit Interface]

    B --> C[Input Validation]

    C --> D[Saved Preprocessing Pipeline]

    D --> E[Final Classification Model]

    E --> F[Churn Probability]

    F --> G[Optimized Decision Threshold]

    F --> H[Risk Segmentation]

    G --> I[Classification Result]

    H --> J[Retention Recommendation]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Data Processing | Pandas and NumPy |
| Visualization | Matplotlib and Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Application | Streamlit |
| Version Control | Git and GitHub |
| Development | VS Code and Jupyter |
| Testing | unittest |

## Design Principles

- Modular source code
- Reusable prediction functions
- Frozen deployment pipeline
- Input validation
- Independent model evaluation
- Reproducible environment
- Automated testing