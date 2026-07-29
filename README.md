# article-clustering-by-topic

Clusters news articles by semantic similarity and supports ad-hoc semantic search over them, using Sentence Transformers embeddings.

## How it works

- Combines each article's class index, title, and description into a single text string.
- Encodes every article with the `sentence-transformers` model `all-MiniLM-L6-v2`.
- L2-normalizes the embeddings and computes a cosine similarity matrix between all articles.
- Groups the articles into 5 clusters with `KMeans`.
- Reduces the embeddings to 2D with PCA and plots the clusters for a quick visual check of topic distribution.
- Supports semantic search: encodes a free-text query, normalizes it, and ranks all articles by cosine similarity to return the top-K matches.

## Dataset

`test.csv` is the [AG News](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html) dataset (a public news classification dataset with class index, title, and description columns), used here purely as clustering/search input — no AG News class labels are used for training.

## Requirements

- Python 3.11+
- `pandas`, `numpy`, `torch`, `sentence-transformers`, `scikit-learn`, `matplotlib`, `seaborn`

```bash
pip install pandas numpy torch sentence-transformers scikit-learn matplotlib seaborn
```

## Usage

1. Keep `test.csv` in the same folder as the notebook.
2. Run `acbt.ipynb` top to bottom. It will:
   - generate embeddings for every article,
   - cluster them with KMeans (`num_clusters = 5` by default),
   - plot the clusters in 2D.
3. When prompted, type a free-text query (e.g. `"Apple launches new iPhone"`) to see the top-5 semantically closest articles with their similarity scores.
