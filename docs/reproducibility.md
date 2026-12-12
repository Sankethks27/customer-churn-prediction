# Project Reproducibility

## Prerequisites

- Python version matching the training environment
- Git
- VS Code or another Python development environment

## Clone Repository

```bash
git clone https://github.com/Sankethks27/customer-churn-prediction.git

cd customer-churn-prediction
```

## Create Virtual Environment

```powershell
python -m venv .venv
```

## Activate Environment on Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

## Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## Verify Dependencies

```powershell
python -m pip check
```

## Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```

## Launch Application

```powershell
python -m streamlit run app.py
```

## Reproduce Model Training

Obtain the original dataset from its documented
source and place it in the required data directory.

Execute notebooks 01 through 08 in their
documented order using the original dependency
versions and random-state configuration.

Execute notebook 09 to regenerate deployment
validation artifacts.

Execute notebook 10 to perform the final audit.

## Important Considerations

- Use the original dataset version.
- Preserve training and testing boundaries.
- Do not optimize the model using test-set results.
- Preserve the documented random seeds.
- Use compatible dependency versions.
- Load only trusted serialized model artifacts.

## Deployment Reproducibility

The saved deployment pipeline can be used without
retraining the classification model.