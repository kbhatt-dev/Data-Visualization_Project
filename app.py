# Author: Krishna Bhatt | 1383840
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="HR Workforce Dashboard", layout="wide", initial_sidebar_state="expanded")

csv_path = Path(__file__).resolve().parent / "data" / "processed" / "hr_attrition_cleaned.csv"
if not csv_path.is_file():
    st.error(f"Place hr_attrition_cleaned.csv in data/processed. Expected path: {csv_path}")
    st.stop()

df = pd.read_csv(csv_path)

def render_workforce_by_department():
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

def render_monthly_income():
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

def render_attrition_by_overtime():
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

    # Chart 4: Attrition across Age and Experience

def render_attrition_by_age_and_tenure():
    st.header("Attrition by Age and Tenure")

    st.subheader("Attrition by Age Group")

    # Create age groups
    df["AgeBand"] = pd.cut(
        df["Age"],
        bins=[17, 25, 35, 45, 55, 65],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65"]
    )

    # Calculate attrition by age group
    age_summary = (
        df.groupby("AgeBand", observed=False)
        .agg(
            TotalEmployees=("Attrition", "count"),
            EmployeesLeft=("Attrition", lambda x: (x == "Yes").sum())
        )
        .reset_index()
    )

    # Calculate attrition rate
    age_summary["AttritionRate"] = (
        age_summary["EmployeesLeft"] /
        age_summary["TotalEmployees"] * 100
    )

    # Display the result
        # Create a line chart
    age_chart = px.line(
        age_summary,
        x="AgeBand",
        y="AttritionRate",
        markers=True,
        title="Attrition Rate by Age Group"
    )

    # Add labels to the chart
    age_chart.update_layout(
        xaxis_title="Age Group",
        yaxis_title="Attrition Rate (%)"
    )

    # Display the chart
    st.plotly_chart(age_chart, use_container_width=True)

        # Attrition by years at the company
    st.subheader("Attrition by Years at Company")

    # Count employees and employees who left
    years_summary = (
        df.groupby("YearsAtCompany")
        .agg(
            TotalEmployees=("Attrition", "count"),
            EmployeesLeft=("Attrition", lambda x: (x == "Yes").sum())
        )
        .reset_index()
    )

    # Calculate attrition rate
    years_summary["AttritionRate"] = (
        years_summary["EmployeesLeft"] /
        years_summary["TotalEmployees"] * 100
    )

    # Create the line chart
    years_chart = px.line(
        years_summary,
        x="YearsAtCompany",
        y="AttritionRate",
        markers=True,
        title="Attrition Rate by Years at Company"
    )

    # Add chart labels
    years_chart.update_layout(
        xaxis_title="Years at Company",
        yaxis_title="Attrition Rate (%)"
    )

    # Display the chart
    st.plotly_chart(years_chart, use_container_width=True)

    # Chart 5: Satisfaction scores by department

def render_satisfaction_by_department():

    st.subheader("Satisfaction Scores by Department")

    # Calculate average satisfaction scores
    satisfaction_summary = (
        df.groupby("Department")[
            [
                "EnvironmentSatisfaction",
                "JobSatisfaction",
                "RelationshipSatisfaction",
                "WorkLifeBalance"
            ]
        ]
        .mean()
        .reset_index()
    )

    # Display the results
        # Create a horizontal grouped bar chart
    satisfaction_chart = px.bar(
        satisfaction_summary,
        x=[
            "EnvironmentSatisfaction",
            "JobSatisfaction",
            "RelationshipSatisfaction",
            "WorkLifeBalance"
        ],
        y="Department",
        orientation="h",
        barmode="group",
        title="Average Satisfaction Scores by Department",
        labels={
            "value": "Average Satisfaction Score",
            "Department": "Department",
            "variable": "Satisfaction Type"
        }
    )

    satisfaction_chart.update_xaxes(
        range=[0, 4],
        dtick=1
    )

    # Display the chart
    st.plotly_chart(
        satisfaction_chart,
        use_container_width=True
    )

    # Chart 6: Employee Segmentation

def render_employee_segmentation():

    st.subheader("Employee Segmentation")

    # Select the employee details we need
    cluster_data = df[
        [
            "Age",
            "MonthlyIncome",
            "YearsAtCompany",
            "EnvironmentSatisfaction",
            "JobSatisfaction",
            "RelationshipSatisfaction",
            "WorkLifeBalance",
            "OverTime"
        ]
    ].copy()

    # Convert overtime into numbers
    cluster_data["OverTime"] = cluster_data["OverTime"].map({
        "Yes": 1,
        "No": 0
    })

    

    # Scale the data
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(cluster_data)

    
    # Create the K-Means model
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    # Train the model and assign clusters
    cluster_data["Cluster"] = kmeans.fit_predict(scaled_data)

    

    # Count employees in each cluster
    st.write("Number of employees in each cluster:")
    st.write(cluster_data["Cluster"].value_counts().sort_index())
        # Reduce the data to two dimensions
    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(scaled_data)

    # Create a table for the chart
    cluster_chart_data = pd.DataFrame({
        "PCA1": pca_data[:, 0],
        "PCA2": pca_data[:, 1],
        "Cluster": cluster_data["Cluster"].astype(str)
    })

    # Create the scatter plot
    cluster_chart = px.scatter(
        cluster_chart_data,
        x="PCA1",
        y="PCA2",
        color="Cluster",
        title="Employee Segmentation using K-Means",
        labels={
            "PCA1": "Principal Component 1",
            "PCA2": "Principal Component 2",
            "Cluster": "Employee Cluster"
        },
        color_discrete_sequence=["blue", "orange", "green"]
    )

    # Display the chart
    st.plotly_chart(
        cluster_chart,
        use_container_width=True
    )

# Chart 7: Attrition prediction — Diren Anoop Khatri
NUMERIC = ['MonthlyIncome', 'YearsAtCompany', 'DistanceFromHome', 'JobSatisfaction', 'WorkLifeBalance']
CATEGORIES = ['OverTime', 'JobRole', 'BusinessTravel']
NAMES = dict(zip(NUMERIC + CATEGORIES, ['Monthly income', 'Years at company', 'Distance from home',
             'Job satisfaction', 'Work-life balance', 'Overtime', 'Job role', 'Business travel']))
SEED = 42

NAVY, BLUE, CORAL, INK = '#173B63', '#426586', '#DA6A5B', '#132A42'
GRID = '#DEE7EE'


def layout(fig, title, height):
    fig.update_layout(template='plotly_white', title=dict(text=title, x=0.015),
                      font=dict(family='Arial, sans-serif', size=15, color=INK),
                      paper_bgcolor='white', plot_bgcolor='white', height=height,
                      margin=dict(l=35, r=45, b=48, t=65))
    fig.update_xaxes(automargin=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def calculate_attrition_predictions(data):
    inputs = data[NUMERIC + CATEGORIES]
    target = data['Attrition'].map({'Yes': 1, 'No': 0})
    x_train, x_test, y_train, y_test = train_test_split(inputs, target, test_size=0.2, random_state=SEED, stratify=target)

    prepare = ColumnTransformer([
        ('numbers', StandardScaler(), NUMERIC),
        ('categories', OneHotEncoder(handle_unknown='ignore'), CATEGORIES),
    ])
    model = Pipeline([('prepare', prepare),
                     ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=SEED))])

    model.fit(x_train, y_train)

    scores = model.predict_proba(x_test)[:, 1]
    predicted = (scores >= .50).astype(int)
    matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, scores)
    curve = pd.DataFrame({'False alarm rate': fpr, 'Leavers found': tpr})
    measures = {'Accuracy': accuracy_score(y_test, predicted),
                'Precision': precision_score(y_test, predicted, zero_division=0),
                'Recall': recall_score(y_test, predicted), 'F1': f1_score(y_test, predicted),
                'ROC AUC': roc_auc_score(y_test, scores), 'Always-stay accuracy': y_test.eq(0).mean()}

    # Shuffle each original test input ten times and measure the drop in AUC.
    change = permutation_importance(model, x_test, y_test, scoring='roc_auc', n_repeats=10, random_state=SEED)
    result = pd.DataFrame({'Input': [NAMES[name] for name in x_test.columns],
                           'AUC drop': change.importances_mean})
    ranking = result.sort_values('AUC drop', ascending=False, ignore_index=True)

    return matrix, curve, measures, ranking, len(x_train)


def render_attrition_prediction():
    st.subheader("Employee Attrition Prediction")
    st.caption('Diren Anoop Khatri · Group 5 · INFO-6151')
    matrix, curve, measures, ranking, training = calculate_attrition_predictions(df)
    tn, fp, fn, tp = matrix.ravel()
    st.write(f'I trained a class-weighted logistic regression on {training:,} employees and tested it on a separate group of {matrix.sum()}.')
    a, b, c = st.columns(3)
    a.metric('Actual leavers found', f'{tp} of {tp+fn}')
    b.metric('Flagged employees who left', f'{measures["Precision"]:.1%}')
    c.metric('ROC AUC', f'{measures["ROC AUC"]:.3f}')
    a, b = st.columns(2)
    with a:
        rows = ['Actually stayed', 'Actually left']
        cols = ['Predicted stayed', 'Predicted left']
        share = matrix / matrix.sum(axis=1, keepdims=True)
        confusion_figure = go.Figure(go.Heatmap(x=cols, y=rows, z=share.tolist(), customdata=matrix.tolist(),
            colorscale=[[0, '#F2F7FB'], [.60, '#96B0C5'], [.74, '#456583'], [1, NAVY]], zmin=0, zmax=1,
            showscale=False, xgap=5, ygap=5,
            hovertemplate='%{y} / %{x}<br>%{customdata} employees (%{z:.1%} of row)<extra></extra>'))
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                confusion_figure.add_annotation(x=col, y=row, showarrow=False, text=f'<b>{matrix[i,j]}</b><br>{share[i,j]:.1%} of row',
                                   font=dict(size=19, color='white' if share[i,j]>.70 else INK))
        layout(confusion_figure, 'Confusion matrix at a 0.50 cutoff', 360)
        confusion_figure.update_xaxes(side='top', showgrid=False)
        confusion_figure.update_yaxes(autorange='reversed', showgrid=False)
        st.plotly_chart(confusion_figure, width='stretch', theme=None)
        st.caption(f'Read across each row. The model missed {fn} leavers and flagged {fp} people who stayed.')
    with b:
        auc = measures['ROC AUC']
        roc_figure = go.Figure()
        roc_figure.add_scatter(x=[0,1], y=[0,1], name='Chance', mode='lines',
                        line=dict(color='#BA5146', dash='dash', width=2), hoverinfo='skip')
        roc_figure.add_scatter(x=curve['False alarm rate'].tolist(), y=curve['Leavers found'].tolist(),
                        name=f'Model (AUC {auc:.3f})', mode='lines', line=dict(color=NAVY, width=3),
                        hovertemplate='Stayers flagged: %{x:.1%}<br>Leavers found: %{y:.1%}<extra></extra>')
        tn, fp, fn, tp = matrix.ravel()
        roc_figure.add_scatter(x=[fp/(fp+tn)], y=[tp/(tp+fn)], name='0.50 cutoff', mode='markers',
                        marker=dict(color=CORAL, symbol='diamond', size=13, line=dict(width=1,color=INK)),
                        hovertemplate='0.50 cutoff<br>Stayers flagged: %{x:.1%}<br>Leavers found: %{y:.1%}<extra></extra>')
        layout(roc_figure, 'ROC curve on the test employees', 405)
        roc_figure.update_xaxes(title='Share of stayers flagged', range=[0,1], tickformat='.0%', dtick=.25)
        roc_figure.update_yaxes(title='Share of leavers found', range=[0,1.01], tickformat='.0%', dtick=.25)
        roc_figure.update_layout(legend=dict(orientation='h', y=-.24))
        st.plotly_chart(roc_figure, width='stretch', theme=None)
        st.caption('The coral diamond marks the 0.50 cutoff used in the matrix.')
    values = ranking['AUC drop'].tolist()
    importance_figure = go.Figure(go.Bar(x=values, y=ranking['Input'].tolist(), orientation='h',
        marker_color=[CORAL]+[BLUE]*(len(values)-1), text=[f'{v:.3f}' for v in values],
        textposition='outside', cliponaxis=False, hovertemplate='%{y}<br>Mean drop: %{x:.4f}<extra></extra>'))
    layout(importance_figure, 'Which inputs helped the model rank employees?', 420)
    importance_figure.update_xaxes(title='Mean drop in test ROC AUC after ten shuffles',
                     range=[min(0,min(values)*1.2), max(values)*1.22], tickformat='.2f')
    importance_figure.update_yaxes(autorange='reversed', showgrid=False)
    st.plotly_chart(importance_figure, width='stretch', theme=None)
    top = ranking.iloc[0]
    st.write(f'Shuffling {top["Input"].lower()} reduced test AUC by {top["AUC drop"]:.3f} on average. This result describes what helped the model rank employees. It cannot establish why a person left.')
    with st.expander('Training choices and other measures'):
        st.write('The eight inputs were monthly income, years at company, distance from home, job satisfaction, work-life balance, overtime, job role and business travel. Training used a stratified 80/20 split with seed 42. The training pipeline scaled numeric values and encoded categories. Balanced class weights gave leavers more influence during training.')
        st.write(f'Accuracy was {measures["Accuracy"]:.1%}, recall was {measures["Recall"]:.1%} and F1 was {measures["F1"]:.1%}. Predicting “stayed” every time gives {measures["Always-stay accuracy"]:.1%} accuracy and finds zero leavers.')

# Chart 8: Observed attrition 
def render_observed_attrition():
    st.subheader("Observed Attrition by Job Role")
    st.caption('Diren Anoop Khatri · Group 5 · INFO-6151')
    left = int(df.Attrition.eq('Yes').sum())
    overall = left / len(df)
    counts = df['Attrition'].eq('Yes').groupby(df['JobRole']).agg(['sum', 'size']).reset_index()
    counts = counts.rename(columns={'JobRole': 'Job role', 'sum': 'Left', 'size': 'Employees'})
    counts['Rate'] = counts['Left'] / counts['Employees']
    roles = counts.sort_values(['Rate', 'Job role'], ascending=[False, True], ignore_index=True)
    highest = roles.iloc[0]
    most = roles.loc[roles['Left'].idxmax()]
    a, b = st.columns(2)
    a.metric('Overall attrition', f'{overall:.2%}')
    a.caption(f'{left} of {len(df):,} employees left.')
    b.metric(f'Highest rate · {highest["Job role"]}', f'{highest["Rate"]:.2%}')
    b.caption(f'{highest["Left"]} of {highest["Employees"]} employees in this role left.')
    role_figure = go.Figure(go.Bar(x=roles['Rate'].tolist(), y=roles['Job role'].tolist(), orientation='h',
        customdata=roles[['Left','Employees']].values.tolist(), marker_color=[CORAL]+[BLUE]*(len(roles)-1),
        text=[f'{r:.2%}' for r in roles['Rate']], textposition='outside', cliponaxis=False,
        hovertemplate='%{y}<br>%{customdata[0]} of %{customdata[1]} employees left (%{x:.2%})<extra></extra>'))
    layout(role_figure, 'Observed attrition within each job role', 475)
    role_figure.add_vline(x=overall, line_width=2, line_dash='dash', line_color=INK)
    role_figure.update_xaxes(title='Share of employees in the role who left', tickformat='.0%', dtick=.1,
                     range=[0, roles['Rate'].max()*1.24])
    role_figure.update_yaxes(autorange='reversed', showgrid=False)
    st.plotly_chart(role_figure, width='stretch', theme=None)
    st.caption(f'The dashed line marks the overall rate of {overall:.2%}. Hover over a bar to see both counts.')
    st.write(f'{most["Job role"]} had the most departures, {most["Left"]} of {most["Employees"]}. Rates use the employees in each role as their denominator.')
    with st.expander('See the counts and rates for all nine roles'):
        table = roles.copy()
        table['Rate'] = table['Rate'].map(lambda value: f'{value:.2%}')
        st.dataframe(table, hide_index=True, width='stretch')
    st.caption('The supplied fictional dataset has no dates for measuring annual turnover.')

chart_sections = {
    "Workforce by Department": render_workforce_by_department,
    "Monthly Income Prediction": render_monthly_income,
    "Attrition by Job Role and Overtime": render_attrition_by_overtime,
    "Attrition by Age and Tenure": render_attrition_by_age_and_tenure,
    "Satisfaction by Department": render_satisfaction_by_department,
    "Employee Segmentation": render_employee_segmentation,
    "Employee Attrition Prediction": render_attrition_prediction,
    "Observed Attrition by Job Role": render_observed_attrition,
}


def select_chart(name):
    st.session_state.chart_tab = name


def render_dashboard():
    chart_names = list(chart_sections)
    active_chart = st.session_state.get("chart_tab", chart_names[0])
    with st.sidebar:
        st.markdown("**Charts**")
        for number, name in enumerate(chart_names, start=1):
            st.button(
                f"{number}. {name}",
                key=f"sidebar_chart_{number}",
                type="primary" if name == active_chart else "tertiary",
                width="stretch",
                on_click=select_chart,
                args=(name,),
            )

    st.title("HR Workforce Dashboard")
    st.caption("Group 5 · INFO-6151 Data Visualization for ML · Fall 2026")
    st.caption("Group Members: Krishna Bhatt, Gopikasri Baswarajula, Diren Anoop Khatri")

    employees, departments, attrition = st.columns(3)
    employees.metric("Employees", f"{len(df):,}")
    departments.metric("Departments", df["Department"].nunique())
    attrition.metric("Overall attrition", f"{df['Attrition'].eq('Yes').mean():.1%}")

    tabs = st.tabs(
        chart_names,
        key="chart_tab",
        on_change="rerun",
    )
    for tab, render_chart in zip(tabs, chart_sections.values(), strict=True):
        if tab.open:
            with tab:
                render_chart()

    # Dashboard footer
    st.divider()
    st.caption(
        "**Data source:** [IBM HR Analytics Employee Attrition & Performance]"
        "(https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)"
        f" · {len(df):,} fictional employee records"
        " | **Group No. 5** · INFO-6151 Data Visualization for ML · Fall 2026"
        " | **Group Members:** Krishna Bhatt, Gopikasri Baswarajula, Diren Anoop Khatri"
    )


st.navigation([st.Page(render_dashboard, title="Dashboard")], position="hidden").run()
