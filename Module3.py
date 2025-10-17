import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

funny = pd.read_csv('funny.csv')
memes = pd.read_csv('memes.csv')
wholesome = pd.read_csv('wholesomememes.csv')

funny['subreddit'] = 'funny'
memes['subreddit'] = 'memes'
wholesome['subreddit'] = 'wholesomememes'

all_posts = pd.concat([funny, memes, wholesome], ignore_index=True)

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(all_posts['title'].astype(str))

query_titles = [
    "Hilarious work-from-home moments",
    "Top meme of the week",
    "Wholesome acts that warmed the internet"
]

for query in query_titles:
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, tfidf_matrix)
    all_posts['similarity'] = similarity.flatten()
    top_similar = all_posts.sort_values(by='similarity', ascending=False).head(10)
    print(f"Top 10 most similar posts to query: '{query}'\n")
    print(top_similar[['subreddit','title','similarity']])
    print("\n")
