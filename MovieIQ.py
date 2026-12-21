
# ==================================================
# MOVIEIQ - PREDICTIVE ANALYTICS ON FILM SUCCESS
# STEP 9: STREAMLIT DASHBOARD
# ==================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import ast
import os

from scipy.stats import ttest_ind, chi2_contingency

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MovieIQ | Film Analytics",
    page_icon="🎬",
    layout="wide"
)

# ==================================================
# CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #10101C;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #191927;
}

h1, h2, h3 {
    color: #E6B8FF;
}

div[data-testid="stMetric"] {
    background-color: #202033;
    padding: 18px;
    border-radius: 12px;
}

.stButton>button {
    background-color: #A855F7;
    color: white;
    border-radius: 10px;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD DATA AND MODEL
# ==================================================

@st.cache_data
def load_data():

    data = pd.read_csv("movies_featured.csv")

    def parse_genres(value):

        if isinstance(value, list):
            return value

        if pd.isna(value):
            return []

        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []

    if "genres_list" not in data.columns:
        data["genres_list"] = data["genres"].apply(
            parse_genres
        )

    return data


@st.cache_resource
def load_model():

    return joblib.load("models/movie_model.pkl")


try:

    df = load_data()
    model = load_model()

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.info(
        "Check that movies_featured.csv and "
        "models/movie_model.pkl exist."
    )

    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("🎬 MovieIQ")

st.sidebar.markdown("### Movie Filters")

all_genres = sorted({
    genre
    for genres in df["genres_list"]
    for genre in genres
})

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    ["All Genres"] + all_genres
)

min_rating = st.sidebar.slider(
    "Minimum Vote Average",
    min_value=0.0,
    max_value=10.0,
    value=0.0,
    step=0.5
)

# Apply filters

filtered_df = df[
    df["vote_average"] >= min_rating
].copy()

if selected_genre != "All Genres":

    filtered_df = filtered_df[
        filtered_df["genres_list"].apply(
            lambda genres: selected_genre in genres
        )
    ]


# ==================================================
# MAIN DASHBOARD
# ==================================================

st.title("🎬 MovieIQ")

st.subheader(
    "Predictive Analytics on Film Success"
)

st.write(
    "Explore movie performance, discover trends "
    "and predict movie success using Machine Learning."
)

st.divider()


# ==================================================
# SECTION 1: OVERVIEW
# ==================================================

st.header("📊 Movie Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Movies",
    f"{len(filtered_df):,}"
)

col2.metric(
    "Successful Movies",
    f"{int((filtered_df['success'] == 1).sum()):,}"
)

col3.metric(
    "Unsuccessful Movies",
    f"{int((filtered_df['success'] == 0).sum()):,}"
)

success_rate = (
    filtered_df["success"].mean() * 100
    if len(filtered_df) > 0 else 0
)

col4.metric(
    "Success Rate",
    f"{success_rate:.1f}%"
)

st.divider()


# ==================================================
# SECTION 2: DATA VISUALIZATION
# ==================================================

st.header("📈 Exploratory Data Analysis")

if filtered_df.empty:

    st.warning("No movies match your selected filters.")

else:

    # Budget vs Revenue

    st.subheader("1. Budget vs Revenue")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=filtered_df,
        x="budget",
        y="revenue",
        hue="success",
        palette={0: "red", 1: "green"},
        ax=ax
    )

    ax.set_title("Budget vs Revenue")

    st.pyplot(fig)
    plt.close(fig)


    # Genre Distribution

    st.subheader("2. Genre Distribution")

    genre_data = filtered_df.explode("genres_list")

    genre_counts = genre_data[
        "genres_list"
    ].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        x=genre_counts.values,
        y=genre_counts.index,
        ax=ax
    )

    ax.set_title("Most Common Movie Genres")
    ax.set_xlabel("Number of Movies")

    st.pyplot(fig)
    plt.close(fig)


    # Genre Success

    st.subheader("3. Genre Success Rate")

    genre_success = (
        genre_data.groupby("genres_list")["success"].mean()
        * 100
    ).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        x=genre_success.values,
        y=genre_success.index,
        ax=ax
    )

    ax.set_title("Success Rate by Genre")
    ax.set_xlabel("Success Rate (%)")

    st.pyplot(fig)
    plt.close(fig)


    # Feature comparisons

    st.subheader("4. Movie Features vs Success")

    feature = st.selectbox(
        "Choose a feature",
        ["popularity", "runtime", "vote_average"]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=filtered_df,
        x="success",
        y=feature,
        hue="success",
        palette={0: "red", 1: "green"},
        ax=ax,
        legend=False
    )

    ax.set_title(f"{feature} vs Movie Success")
    ax.set_xlabel("Success (0 = No, 1 = Yes)")

    st.pyplot(fig)
    plt.close(fig)


    # Correlation Heatmap

    st.subheader("5. Correlation Heatmap")

    numeric_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average"
    ]

    correlation = filtered_df[
        numeric_columns
    ].corr()

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Movie Feature Correlation")

    st.pyplot(fig)
    plt.close(fig)


st.divider()


# ==================================================
# SECTION 3: STATISTICAL TESTING
# ==================================================

st.header("🧪 Statistical Analysis")

if len(filtered_df) > 0:

    successful = filtered_df[
        filtered_df["success"] == 1
    ]["popularity"]

    unsuccessful = filtered_df[
        filtered_df["success"] == 0
    ]["popularity"]

    if len(successful) > 1 and len(unsuccessful) > 1:

        t_stat, p_value = ttest_ind(
            successful,
            unsuccessful,
            equal_var=False
        )

        st.subheader("T-Test: Popularity vs Success")

        st.write(
            "H0: There is no significant difference "
            "in average popularity between the two groups."
        )

        st.write(f"T-Statistic: {t_stat:.4f}")
        st.write(f"P-Value: {p_value:.6f}")

        if p_value < 0.05:

            st.success(
                "Significant difference found. "
                "Reject the null hypothesis."
            )

        else:

            st.info(
                "No statistically significant difference "
                "found. Fail to reject the null hypothesis."
            )

    else:

        st.warning(
            "Not enough movies in both groups for the T-Test."
        )


    # Chi-Square Test

    st.subheader("Chi-Square: Genre vs Success")

    genre_data = filtered_df.explode("genres_list")

    table = pd.crosstab(
        genre_data["genres_list"],
        genre_data["success"]
    )

    if table.shape[0] >= 2 and table.shape[1] == 2:

        chi2, chi_p, dof, expected = chi2_contingency(
            table
        )

        st.write(
            "H0: Genre and movie success are independent."
        )

        st.write(f"Chi-Square Statistic: {chi2:.4f}")
        st.write(f"P-Value: {chi_p:.6f}")

        if chi_p < 0.05:

            st.success(
                "Statistically significant association found."
            )

        else:

            st.info(
                "No statistically significant association found."
            )

        st.caption(
            "Exploratory test: movies with multiple genres "
            "appear in multiple categories, so the independence "
            "assumption needs caution."
        )

    else:

        st.warning(
            "Not enough genre categories for the Chi-Square Test."
        )

st.divider()


# ==================================================
# SECTION 4: MOVIE SUCCESS PREDICTION
# ==================================================

st.header("🤖 Movie Success Prediction")

st.write(
    "Enter movie details below to predict its success "
    "using the trained Random Forest model."
)

with st.form("movie_prediction_form"):

    budget = st.number_input(
        "Movie Budget",
        min_value=0.0,
        value=10000000.0
    )

    popularity = st.number_input(
        "Movie Popularity",
        min_value=0.0,
        value=50.0
    )

    runtime = st.number_input(
        "Runtime (Minutes)",
        min_value=0.0,
        value=120.0
    )

    vote_average = st.number_input(
        "Average Vote",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

    predict_button = st.form_submit_button(
        "Predict Movie Success"
    )


if predict_button:

    input_data = pd.DataFrame(
        [[budget, popularity, runtime, vote_average]],
        columns=[
            "budget",
            "popularity",
            "runtime",
            "vote_average"
        ]
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    success_probability = probabilities[
        list(model.classes_).index(1)
    ] * 100

    if prediction == 1:

        st.success(
            "🎉 Movie predicted to be SUCCESSFUL!"
        )

    else:

        st.error(
            "Movie predicted to be UNSUCCESSFUL."
        )

    st.metric(
        "Model's estimated probability of success",
        f"{success_probability:.2f}%"
    )

    st.caption(
        "This is the model's estimated probability, "
        "not a guarantee of actual financial success."
    )


st.divider()


# ==================================================
# SECTION 5: MOVIE DATA TABLE
# ==================================================

st.header("🎞️ Movie Database")

display_columns = [
    "title",
    "budget",
    "revenue",
    "popularity",
    "runtime",
    "vote_average",
    "success"
]

st.dataframe(
    filtered_df[display_columns],
    use_container_width=True
)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#B8A7C9;">
        <h3>🎬 MovieIQ</h3>
        Predictive Analytics on Film Success<br>
        Built using Python, Machine Learning and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
