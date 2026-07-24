import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Course Recommendation System",
    page_icon="🎓",
    layout="wide"
)

courses = pd.read_csv("dataset/courses.csv")

if "Category" not in courses.columns:
    courses["Category"] = "General"

st.sidebar.title("🎓 AI Recommendation System")

st.sidebar.success("Content-Based Recommendation")

st.sidebar.markdown("### Technologies Used")
st.sidebar.write("✅ Python")
st.sidebar.write("✅ Pandas")
st.sidebar.write("✅ Scikit-learn")
st.sidebar.write("✅ Streamlit")
st.sidebar.write("✅ TF-IDF")
st.sidebar.write("✅ Cosine Similarity")

st.sidebar.markdown("---")

category = st.sidebar.selectbox(
    "📂 Select Category",
    ["All"] + sorted(courses["Category"].unique())
)

minimum_match = st.sidebar.slider(
    "🎯 Minimum Match (%)",
    0,
    100,
    10
)

st.sidebar.markdown("---")
st.sidebar.info("Developed by Gopi Chand")

st.title("🎓 AI Course Recommendation System")

st.caption(
    "Find personalized course recommendations using Artificial Intelligence."
)

st.markdown("---")

user_interest = st.text_input(
    "🔍 Enter your interests",
    placeholder="Example: Python, AI, Machine Learning"
)

if st.button("🚀 Recommend Courses"):

    if user_interest.strip() == "":
        st.warning("Please enter your interests.")
        st.stop()

    filtered_courses = courses.copy()

    if category != "All":
        filtered_courses = filtered_courses[
            filtered_courses["Category"] == category
        ]

    if len(filtered_courses) == 0:
        st.error("No courses available.")
        st.stop()

    vectorizer = TfidfVectorizer()

    skill_vectors = vectorizer.fit_transform(
        filtered_courses["Skills"]
    )

    user_vector = vectorizer.transform([user_interest])

    similarity = cosine_similarity(
        user_vector,
        skill_vectors
    )

    filtered_courses = filtered_courses.copy()

    filtered_courses["Score"] = similarity.flatten()

    filtered_courses = filtered_courses[
        filtered_courses["Score"] * 100 >= minimum_match
    ]

    filtered_courses = filtered_courses.sort_values(
        by="Score",
        ascending=False
    )

    st.success(
        f"Found {len(filtered_courses)} matching courses."
    )

    st.markdown("---")

    if len(filtered_courses) == 0:
        st.error("No matching courses found.")
    else:

        download = []

        for _, row in filtered_courses.head(5).iterrows():

            score = float(row["Score"])

            with st.container():

                st.subheader("📘 " + row["Course"])

                st.write("📂 Category:", row["Category"])

                st.write("🏷 Skills:")

                skills = row["Skills"].split()

                skill_text = ""

                for skill in skills:
                    skill_text += f"`{skill}` "

                st.write(skill_text)

                st.progress(score)

                st.write(
                    f"🎯 Match Percentage: {score*100:.1f}%"
                )

                st.markdown("---")

                download.append({
                    "Course": row["Course"],
                    "Category": row["Category"],
                    "Skills": row["Skills"],
                    "Match Percentage": round(score * 100, 1)
                })

        csv = pd.DataFrame(download).to_csv(index=False)

        st.download_button(
            label="⬇ Download Recommendations",
            data=csv,
            file_name="recommended_courses.csv",
            mime="text/csv"
        )

st.markdown("---")

st.caption("🚀 DecodeLabs Artificial Intelligence Project 3")

st.caption("Developed by Gopi Chand Vemula")