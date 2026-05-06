import pandas as pd
import numpy as np
import ast

# Step 1: Load datasets
movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

# Step 2: Merge datasets
movies = movies.merge(credits, on='title')

# Step 3: Select important columns
movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]

# Step 4: Drop missing values
movies.dropna(inplace=True)

# Step 5: Convert JSON to list
def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

# Step 6: Top 3 cast
def get_cast(text):
    L = []
    count = 0
    for i in ast.literal_eval(text):
        if count != 3:
            L.append(i['name'])
            count += 1
        else:
            break
    return L

movies['cast'] = movies['cast'].apply(get_cast)

# Step 7: Fetch director
def fetch_director(text):
    L = []
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            L.append(i['name'])
    return L

movies['crew'] = movies['crew'].apply(fetch_director)

# Step 8: Overview split
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# Step 9: Remove spaces
def clean(L):
    return [i.replace(" ", "") for i in L]

movies['genres'] = movies['genres'].apply(clean)
movies['keywords'] = movies['keywords'].apply(clean)
movies['cast'] = movies['cast'].apply(clean)
movies['crew'] = movies['crew'].apply(clean)

# Step 10: Create tags
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

# Step 11: New dataframe
new_df = movies[['movie_id','title','tags']].copy()

new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

# Step 12: Text vectorization
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

# Step 13: Cosine similarity
from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(vectors)

# Step 14: Recommendation function
def recommend(movie):
    index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[index]

    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x:x[1])[1:6]

    print(f"\nTop recommendations for {movie}:\n")
    for i in movie_list:
        print(new_df.iloc[i[0]].title)

# Step 15: Test
recommend("Avatar")