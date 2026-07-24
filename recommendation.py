import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

courses = pd.read_csv("dataset/courses.csv")

vectorizer = TfidfVectorizer()
skill_vectors = vectorizer.fit_transform(courses["Skills"])

user_interest = input("Enter your interests: ")

user_vector = vectorizer.transform([user_interest])

similarity = cosine_similarity(user_vector, skill_vectors)

courses["Score"] = similarity.flatten()

recommendations = courses.sort_values(by="Score", ascending=False)


print("\nTop 5 Recommended Courses:\n")

for index, row in recommendations.head(5).iterrows():
    print(f"{row['Course']}  -->  Score: {row['Score']:.2f}")