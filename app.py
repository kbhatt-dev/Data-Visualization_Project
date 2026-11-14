# Author: Krishna Bhatt | 1383840
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="HR Workforce Dashboard", layout="wide")

csv_path = Path(__file__).resolve().parent / "data" / "processed" / "hr_attrition_cleaned.csv"
if not csv_path.is_file():
    st.error(f"Place hr_attrition_cleaned.csv in data/processed. Expected path: {csv_path}")
    st.stop()

df = pd.read_csv(csv_path)

st.title("HR Workforce Dashboard")
st.caption("Group 5 · INFO-6151 Data Visualization for ML · Fall 2026")
st.caption("Group Members: Krishna Bhatt, Gopikasri Baswarajula, Diren Anoop Khatri")

employees, departments, attrition = st.columns(3)
employees.metric("Employees", f"{len(df):,}")
departments.metric("Departments", df["Department"].nunique())
attrition.metric("Overall attrition", f"{df['Attrition'].eq('Yes').mean():.1%}")

workforce_tab, income_tab, attrition_tab = st.tabs([
    "Workforce by Department", "Monthly Income Prediction", "Attrition by Job Role"
])

with workforce_tab:
    st.subheader("Workforce by Department")
    department_summary = (
        df["Department"].value_counts()
        .rename_axis("Department").reset_index(name="EmployeeCount")
    )
    pie = px.pie(department_summary, names="Department", values="EmployeeCount")
    pie.update_traces(
        textinfo="label+percent",
        pull=[0.1] + [0] * (len(department_summary) - 1),
        hovertemplate="%{label}<br>Employees: %{value:,}<br>Share: %{percent:.2%}<extra></extra>",
    )
    st.plotly_chart(pie, key="workforce_pie")
    st.caption("Research & Development accounts for 65.37% of the workforce (961 of 1,470 employees).")

with income_tab:
    st.subheader("Monthly Income Prediction")
    X = df[["JobLevel", "TotalWorkingYears"]]
    y = df["MonthlyIncome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    income_model = LinearRegression().fit(X_train, y_train)
    y_pred = income_model.predict(X_test)

    mae, rmse, r_squared = st.columns(3)
    mae.metric("Test MAE", f"{mean_absolute_error(y_test, y_pred):,.2f}")
    rmse.metric("Test RMSE", f"{mean_squared_error(y_test, y_pred) ** 0.5:,.2f}")
    r_squared.metric("Test R²", f"{r2_score(y_test, y_pred):.4f}")
    st.caption(f"Multiple linear regression evaluated on {len(y_test):,} test employees.")

    # Chart 2A uses only the held-out test employees.
    comparison = y_test.to_frame(name="ActualIncome").assign(PredictedIncome=y_pred)
    accuracy = px.scatter(
        comparison, x="ActualIncome", y="PredictedIncome",
        title="Actual vs. Predicted Monthly Income",
        labels={"ActualIncome": "Actual monthly income", "PredictedIncome": "Predicted monthly income"},
        opacity=0.65,
    )
    low, high = comparison.min().min(), comparison.max().max()
    padding = (high - low) * 0.05
    axis_range = [low - padding, high + padding]
    accuracy.add_scatter(
        x=axis_range, y=axis_range, mode="lines", name="Perfect prediction",
        line=dict(color="gray", dash="dash"), hoverinfo="skip",
    )
    accuracy.update_xaxes(range=axis_range, tickformat=",.0f")
    accuracy.update_yaxes(range=axis_range, tickformat=",.0f", scaleanchor="x", scaleratio=1)
    st.plotly_chart(accuracy, key="income_accuracy")
    st.caption("Dots show actual vs. predicted monthly income for the held-out test employees. The dashed line shows perfect prediction.")
    
    # Chart 2B shows the training observations and the fitted model.
    training_income = X_train.assign(MonthlyIncome=y_train)
    training_income["JobLevelLabel"] = "Level " + training_income["JobLevel"].astype(str)
    job_levels = sorted(training_income["JobLevel"].unique())
    level_names = [f"Level {level}" for level in job_levels]
    colors = dict(zip(level_names, px.colors.qualitative.Plotly))
    relationship = px.scatter(
        training_income, x="TotalWorkingYears", y="MonthlyIncome",
        color="JobLevelLabel", color_discrete_map=colors,
        category_orders={"JobLevelLabel": level_names},
        labels={
            "TotalWorkingYears": "Total working years",
            "MonthlyIncome": "Monthly income",
            "JobLevelLabel": "Job level",
        },
        title="Monthly Income by Experience and Job Level",
        opacity=0.45,
    )
    for level, group in training_income.groupby("JobLevel"):
        label = f"Level {level}"
        years = group["TotalWorkingYears"]
        line_inputs = pd.DataFrame({
            "JobLevel": [level, level],
            "TotalWorkingYears": [years.min(), years.max()],
        })
        relationship.add_scatter(
            x=line_inputs["TotalWorkingYears"],
            y=income_model.predict(line_inputs),
            mode="lines", name=f"{label} fitted line", legendgroup=label,
            line=dict(color=colors[label], width=3, dash="dash"),
            showlegend=False,
        )
    relationship.update_yaxes(tickformat=",.0f")
    st.plotly_chart(relationship, key="income_relationship")
    st.caption("Dots show actual training incomes. Dashed lines show fitted income at each job level.")

with attrition_tab:
    st.subheader("Attrition by Job Role and Overtime")
    chart_data = (
        df.assign(LeftCompany=df["Attrition"].eq("Yes"))
        .groupby(["JobRole", "OverTime"], as_index=False)
        .agg(
            TotalEmployees=("LeftCompany", "size"),
            EmployeesWhoLeft=("LeftCompany", "sum"),
        )
    )
    chart_data["AttritionRatePct"] = (
        100 * chart_data["EmployeesWhoLeft"] / chart_data["TotalEmployees"]
    )
    chart_data["OvertimeStatus"] = chart_data["OverTime"].map(
        {"No": "No overtime", "Yes": "Overtime"}
    )
    role_order = (
        chart_data.loc[chart_data["OverTime"].eq("Yes")]
        .sort_values("AttritionRatePct")["JobRole"].tolist()
    )
    attrition_chart = px.bar(
        chart_data, x="AttritionRatePct", y="JobRole", color="OvertimeStatus",
        orientation="h", barmode="group", height=600,
        labels={
            "AttritionRatePct": "Attrition rate (%)",
            "JobRole": "Job role",
            "OvertimeStatus": "Overtime status",
            "TotalEmployees": "Employees in group",
            "EmployeesWhoLeft": "Employees who left",
        },
        category_orders={
            "JobRole": role_order,
            "OvertimeStatus": ["No overtime", "Overtime"],
        },
        color_discrete_map={"No overtime": "#4C78A8", "Overtime": "#E07B39"},
        hover_data={
            "AttritionRatePct": ":.2f",
            "TotalEmployees": True,
            "EmployeesWhoLeft": True,
        },
    )
    attrition_chart.update_xaxes(ticksuffix="%", rangemode="tozero")
    st.plotly_chart(attrition_chart, key="role_attrition")
    st.caption("Attrition rates by job role and overtime status. Employees who work overtime have higher attrition rates across all job roles.")


# Dashboard footer
st.divider()
st.caption(
    "**Data source:** [IBM HR Analytics Employee Attrition & Performance]"
    "(https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)"
    f" · {len(df):,} fictional employee records"
    " | **Group No. 5** · INFO-6151 Data Visualization for ML · Fall 2026"
    " | **Group Members:** Krishna Bhatt, Gopikasri Baswarajula, Diren Anoop Khatri"
)
