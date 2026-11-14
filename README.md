# IBM HR Analytics Employee Attrition Dashboard

**INFO-6151 Data Visualization for ML · Fall 2026 · Group No: 5**

**Group members:** Krishna Bhatt, Gopikasri Baswarajula, and Diren Anoop Khatri

This project uses a fictional HR dataset to explore how employees are distributed across departments, estimate monthly income from job level and work experience, and compare attrition rates by job role and overtime status. The Streamlit dashboard brings the first three analyses together in one browser window.

## Project status

The data preparation notebook and Charts 1–3 are complete. The dashboard includes four interactive Plotly figures across three tabs because Chart 2 has separate views for prediction accuracy and the fitted income relationship. Charts 4–8 and their integration are outside the scope of this dashboard version.

## Dataset and preprocessing

The [IBM HR Analytics Employee Attrition & Performance dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) contains **1,470 employee records and 35 original columns**. The cleaned CSV contains **1,470 rows and 38 columns**.

| Step | What we did |
| --- | --- |
| Validate the raw data | Checked the shape, data types, missing values, and exact duplicate rows. Found zero missing values and zero exact duplicates. |
| Remove four columns | Dropped the constant fields `EmployeeCount`, `Over18`, and `StandardHours`, and the unique identifier `EmployeeNumber`. |
| Document ordinal codes | Added seven readable `_label` columns for education, environment satisfaction, job involvement, job satisfaction, performance rating, relationship satisfaction, and work–life balance. Kept the numeric scores for analysis. |
| Review income outliers | The overall IQR rule flagged 114 incomes above 16,581. All were at Job Levels 4 and 5, including all 69 Level 5 employees. Kept these records to preserve the income range across job levels. |
| Check attrition balance | The dataset has 237 employees who left (16.12%) and 1,233 who stayed (83.88%). Kept the original proportions for the descriptive charts. Class imbalance can be addressed at training time for the later attrition classifier. |

## Dashboard views

| View | Method and finding |
| --- | --- |
| **1 · Workforce by Department** | The pie chart uses employee counts. Research & Development has 961 employees (65.37%), Sales has 446 (30.34%), and Human Resources has 63 (4.29%). |
| **2A · Actual vs. Predicted Monthly Income** | The scatter plot compares actual and predicted incomes for 294 held-out employees. Points above the diagonal are overestimates, and points below it are underestimates. |
| **2B · Monthly Income by Experience and Job Level** | The scatter plot shows actual training incomes by working years and job level. Dashed lines show fitted income within each level’s observed experience range. The lines are parallel because the baseline model uses a common experience slope. |
| **3 · Attrition by Job Role and Overtime** | The grouped bar chart compares attrition rates within nine job roles. Each rate divides the number who left by the total employees in the same job role and overtime group. Hovering shows both counts. Attrition was higher in the overtime group in eight of the nine roles. Sales Representatives had the highest rate in both groups. |

### Monthly income model

Multiple linear regression was selected as an interpretable baseline using `JobLevel` and `TotalWorkingYears` to predict `MonthlyIncome`. The 80/20 split uses `random_state=42`, with 1,176 training employees and 294 test employees.

| Test metric | Result | Interpretation |
| --- | ---: | --- |
| MAE | 1,169.71 | Average absolute prediction error in monthly income units |
| MSE | 2,308,083.81 | Average squared prediction error |
| RMSE | 1,519.24 | Square root of MSE, expressed in monthly income units |
| R² | 0.8944 | The model explained about 89.44% of income variation in the test set |

The analysis is descriptive and predictive. The observed overtime differences show an association in this dataset.

## Project structure

```text
Data Visualization_Project/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│   └── processed/
│       └── hr_attrition_cleaned.csv
└── notebooks/
    ├── 01_data_validation_and_preprocessing.ipynb
    └── 02_charts_1_to_3.ipynb
```

## Run locally in VS Code

Open the project folder in VS Code. In a PowerShell terminal at the project root, create the virtual environment if needed and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dashboard uses pandas, Plotly, Streamlit, and scikit-learn. The notebooks also use `ipykernel`, `nbformat>=4.2.0` for inline Plotly display, and Matplotlib for the notebook version of Chart 2B. Include these packages in `requirements.txt` to reproduce both workflows.

1. Place the source CSV in `data/raw/`.
2. If the cleaned CSV is missing, open the preprocessing notebook, select the project's `.venv` kernel, and run all cells to produce `data/processed/hr_attrition_cleaned.csv`.
3. To reproduce the notebook figures and model results, run `02_charts_1_to_3.ipynb` using the same kernel.
4. Run the dashboard from the project root.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the Local URL printed in the terminal, usually [http://localhost:8501](http://localhost:8501). The dashboard reads the cleaned CSV and fits the income model when it runs.

## My contribution

I validated and prepared the employee dataset, documented the income outlier decision, built and evaluated the monthly income regression model, and developed the first three dashboard sections in Streamlit and Plotly for workforce distribution, income prediction, and attrition by job role and overtime.
