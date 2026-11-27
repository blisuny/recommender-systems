# Movie Recommender System with Knowledge Graph

A Python prototype of a **user-based collaborative filtering** recommender, combined with a **knowledge graph** that links users, movies, genres and directors. Movie metadata (genre, director) comes from the TMDB 5000 dataset.

## Project Overview

The project predicts how much a user would like movies they have not rated yet, based on the ratings of similar users. It also visualises the relationships in the data as graphs, so the reasoning behind a recommendation can be inspected visually.

How it works:

1. **Data preparation** – TMDB movie and credits data are merged. The first genre and the director of each movie are parsed from the JSON fields.
2. **User–movie matrix** – A small rating dataset (5 users, 5 movies, 14 ratings) is converted into a user–movie matrix.
3. **User similarity** – Cosine similarity is computed between all users.
4. **Rating prediction** – For each movie a user has not rated, a score is predicted as the similarity-weighted average of other users' ratings. Movies are ranked by this score.
5. **Graph visualisation** – NetworkX is used to build and draw:
   - a user–movie rating graph,
   - a user similarity network,
   - a full knowledge graph (user → movie → genre / director, plus user ↔ user similarity).

`path.py` explores an alternative approach: ratings are **mean-centred per user** before computing cosine similarity, and the result is shown as a similarity network centred on a single user.

## Technologies

- Python
- pandas
- scikit-learn (cosine similarity)
- NetworkX
- Matplotlib
- Seaborn

## Project Files

| File | Description |
|------|-------------|
| `original.py` | Full pipeline: data preparation, user similarity, rating prediction, knowledge graph and visualisations |
| `path.py` | Alternative similarity approach with mean-centred ratings and a user-centred similarity network |
| `tmdb_5000_movies.csv` | TMDB 5000 movie metadata |

## Dataset

This project uses the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.

`tmdb_5000_credits.csv` is not included in the repository because it exceeds GitHub's web upload size limit. Download it from the Kaggle link above and place it in the project folder before running `original.py`.

## How to Run

```bash
git clone https://github.com/blisuny/recommender-systems.git
cd recommender-systems
pip install pandas scikit-learn networkx matplotlib seaborn
```

Run the full pipeline (requires `tmdb_5000_credits.csv`):

```bash
python original.py
```

Run the alternative similarity approach (no dataset needed):

```bash
python path.py
```

## Example Output

- Ratings table, user–movie matrix and user similarity matrix printed to the console
- Pairwise user similarity scores
- Top recommendations for a selected user (e.g. `U3`) with predicted ratings
- Graph windows: user–movie graph, user similarity network, full knowledge graph

## Limitations & Future Work

- The rating dataset is a small hand-made sample used to demonstrate the method; the next step is to use a real rating dataset (e.g. MovieLens).
- Add evaluation metrics such as RMSE / MAE and Precision@k.
- Combine collaborative filtering with content features (genre, director) into a hybrid recommender.
- Add a simple web interface (e.g. Streamlit).

## Academic Context

Developed as an academic project to explore recommender systems, similarity measures and graph-based data representation.

## Author

Buse Nur Eser – Computer Engineering Graduate
