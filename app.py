from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Page config and title

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢",
                   layout="wide")

st.title("Titanic Survival App 🚢")
st.write("Explore the Titanic passenger data, then predict whether a "
         "passenger survived")
st.markdown("Data: *Titanic - Machine Learning from Disaster* (Kaggle)")

# Load the data and show a preview
HERE = Path(__file__).parent


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


df = load_data()
st.dataframe(df, hide_index=True, height=250)

# Page metrics: passengers, survival rate, missing values

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
col3.metric("Missing values", int(df.isna().sum().sum()))

tab_bar, tab_hist, tab_predict = st.tabs(
    ["Survival by sex", "Age distribution", "Predict survival"])

# Charts & explanations

def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


with tab_bar:
    rate = df.groupby("Sex")["Survived"].mean()
    st.plotly_chart(px.bar(rate.reset_index(), x="Sex", y="Survived",
                           color="Sex", text_auto=".0%",
                           labels={"Survived": "Survival rate"}))
    explain(why="A bar chart compares a rate between categories.",
            what=f"{rate['female']:.0%} of women survived, "
                 f"but only {rate['male']:.0%} of men.",
            so_what="Sex is a very useful feature for the model.")

with tab_hist:
    outcome = df["Survived"].map({0: "Did not survive", 1: "Survived"})
    st.plotly_chart(px.histogram(df.assign(Outcome=outcome), x="Age",
                                 color="Outcome", nbins=30,
                                 labels={"Age": "Age (years)"}))
    child = df.loc[df["Age"] < 10, "Survived"].mean()
    older = df.loc[df["Age"] >= 10, "Survived"].mean()
    explain(why="A histogram shows how ages are spread per outcome.",
            what=f"{child:.0%} of children under 10 survived, "
                 f"against {older:.0%} of everyone older.",
            so_what=f"Age is useful, so its {df['Age'].isna().sum()} missing "
                    "values are filled with the median, not dropped.")

# Load the model and prepare the input for prediction

MODEL_FILE = HERE / "models" / "titanic.joblib"
if not MODEL_FILE.exists():
    st.error("No model file in models/. Run scripts/train_model.py first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


model = load_model()

CLASSES = {1: "1st class", 2: "2nd class", 3: "3rd class"}
PORTS = {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}


def prepare(values, model):
    """Same steps as train_model.py: get_dummies, same columns."""
    X = pd.get_dummies(pd.DataFrame([values]), dtype=int)
    return X.reindex(columns=model.feature_names_in_, fill_value=0)


with tab_predict:
    with st.form("survival_form"):
        left, right = st.columns(2)
        pclass = left.selectbox("Ticket class", list(CLASSES), index=None,
                                format_func=CLASSES.get)
        sex = right.selectbox("Sex", ["female", "male"], index=None)
        age = left.number_input("Age (years)", min_value=0.0, value=None)
        fare = right.number_input("Ticket fare (£)", min_value=0.0,
                                  value=None)
        sibsp = left.number_input("Siblings / spouses aboard (people)",
                                  min_value=0, value=None)
        parch = right.number_input("Parents / children aboard (people)",
                                   min_value=0, value=None)
        embarked = left.selectbox("Port of embarkation", list(PORTS),
                                  index=None, format_func=PORTS.get)
        submitted = st.form_submit_button("Predict survival")

    values = {"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
              "Parch": parch, "Fare": fare, "Embarked": embarked}
    ready = submitted and None not in values.values()
    if submitted and not ready:
        st.error("Please fill in every field.")
    if ready:
        X_new = prepare(values, model)
        survived = model.predict(X_new)[0] == 1
        chance = model.predict_proba(X_new)[0, 1]  # column 1 = survived
        st.success("Survived" if survived else "Did not survive")
        st.write(f"Chance of survival: **{chance:.0%}** "
                 "(the model's estimate, not a certainty).")
