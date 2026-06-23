import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres into vectors
cv = CountVectorizer()
genre_matrix = cv.fit_transform(movies['genre'])

# Calculate similarity
similarity = cosine_similarity(genre_matrix)

# Recommendation Function
def recommend(movie_name):
    movie_name = movie_name.lower()

    try:
        index = movies[movies['title'].str.lower() == movie_name].index[0]
    except:
        print("Movie not found!")
        return

    distances = list(enumerate(similarity[index]))
    recommendations = sorted(
        distances,
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    print(f"\nRecommended Movies for '{movie_name.title()}':\n")

    for i in recommendations:
        print(movies.iloc[i[0]].title)

# User Input
movie = input("Enter Movie Name: ")
recommend(movie)