import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Step 3: Sentences
sentences = [
    "Sam eats pizza after football",
    "Pizza and burgers are delicious",
    "Devi plays football on Sunday",
    "Burgers and pizza after game",
    "She loves pizza and tennis"
]

# Step 4: Bag of Words Vectorization
bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(sentences)
bow_features = bow_vectorizer.get_feature_names_out()
bow_array = bow_matrix.toarray()

# Step 5: TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(sentences)
tfidf_features = tfidf_vectorizer.get_feature_names_out()
tfidf_array = tfidf_matrix.toarray()

# Step 6: Word Clouds for each sentence - BOW & TF-IDF
def plot_wordclouds(array, features, title_prefix):
    for i, row in enumerate(array):
        freq = {features[j]: row[j] for j in range(len(features)) if row[j] > 0}
        if freq:
            wordcloud = WordCloud(background_color='white').generate_from_frequencies(freq)
            plt.figure(figsize=(4, 4))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.title(f"{title_prefix} - Sentence {i+1}")
            plt.axis('off')
            plt.show()

# Individual Sentence Word Clouds - BoW
plot_wordclouds(bow_array, bow_features, "BoW")

# Individual Sentence Word Clouds - TF-IDF
plot_wordclouds(tfidf_array, tfidf_features, "TF-IDF")

# Step 7: Word Cloud for All Sentences Combined - BoW
combined_bow_freq = dict(zip(bow_features, bow_array.sum(axis=0)))
combined_wordcloud_bow = WordCloud(background_color='white').generate_from_frequencies(combined_bow_freq)

plt.figure(figsize=(6, 4))
plt.imshow(combined_wordcloud_bow, interpolation='bilinear')
plt.title("BoW - All Sentences Combined")
plt.axis('off')
plt.show()

# Step 8: Word Cloud for All Sentences Combined - TF-IDF
combined_tfidf_freq = dict(zip(tfidf_features, tfidf_array.sum(axis=0)))
combined_wordcloud_tfidf = WordCloud(background_color='white').generate_from_frequencies(combined_tfidf_freq)

plt.figure(figsize=(6, 4))
plt.imshow(combined_wordcloud_tfidf, interpolation='bilinear')
plt.title("TF-IDF - All Sentences Combined")
plt.axis('off')
plt.show()

# Step 9: Document Similarity Matrices
similarity_bow = cosine_similarity(bow_matrix)
similarity_tfidf = cosine_similarity(tfidf_matrix)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
sns.heatmap(similarity_bow, annot=True, cmap='Blues')
plt.title("BoW Similarity")

plt.subplot(1, 2, 2)
sns.heatmap(similarity_tfidf, annot=True, cmap='Oranges')
plt.title("TF-IDF Similarity")

plt.tight_layout()
plt.show()