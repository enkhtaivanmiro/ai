import re
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.collocations import BigramAssocMeasures, BigramCollocationFinder
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

nltk.download('punkt')
nltk.download('stopwords')

file_path = "lab2.txt"
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read().lower()

text = re.sub(r'[^a-z\s]', '', text)  
tokens = [w for w in word_tokenize(text) if w not in stopwords.words('english') and len(w) > 2]

print(f"✅ Loaded {len(tokens)} tokens.")

finder = BigramCollocationFinder.from_words(tokens)
finder.apply_freq_filter(3)
top_bigrams = finder.nbest(BigramAssocMeasures.pmi, 20)

print("\n🔸 Top 20 word combinations (by PMI):")
for b in top_bigrams:
    print("   ", b[0], "-", b[1])

model = Word2Vec([tokens], vector_size=100, window=5, min_count=2, sg=1, workers=4)
word_vectors = model.wv
X = word_vectors.vectors
words = word_vectors.index_to_key

print(f"\n✅ Trained Word2Vec on {len(words)} unique words.")

num_clusters = 5 
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

clusters = {}
for word, label in zip(words, labels):
    clusters.setdefault(label, []).append(word)

print("\n🔹 Word Clusters:")
for i, words_in_cluster in clusters.items():
    print(f"\nCluster {i+1}: {', '.join(words_in_cluster[:15])}")

pca = PCA(n_components=2)
reduced = pca.fit_transform(X)

plt.figure(figsize=(10, 7))
for i in range(num_clusters):
    points = reduced[labels == i]
    plt.scatter(points[:, 0], points[:, 1], label=f"Cluster {i+1}", alpha=0.6)
plt.legend()
plt.title("Word Clusters (PCA projection)")
plt.show()
