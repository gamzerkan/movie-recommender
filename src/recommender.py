import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _parse_feature(x):
    try:
        return ast.literal_eval(x)
    except Exception:
        return []


def _get_names(list_of_dicts, top_n=None):
    names = []
    for d in list_of_dicts:
        if isinstance(d, dict) and "name" in d:
            names.append(d["name"].replace(" ", ""))
    return names[:top_n] if top_n else names


def _get_director(crew_list):
    for d in crew_list:
        if isinstance(d, dict) and d.get("job") == "Director":
            return d.get("name", "").replace(" ", "")
    return ""


def build_model(
    movies_csv_path: str,
    credits_csv_path: str,
    max_features: int = 30000,
    ngram_range=(1, 2),
):
    movies = pd.read_csv(movies_csv_path)
    credits = pd.read_csv(credits_csv_path)

    df = movies.merge(credits, on="title")
    df = df[["title", "overview", "genres", "keywords", "cast", "crew"]].copy()

    for col in ["genres", "keywords", "cast", "crew"]:
        df[col] = df[col].apply(_parse_feature)

    df["overview"] = df["overview"].fillna("")

    df["genres_txt"] = df["genres"].apply(lambda x: " ".join(_get_names(x)))
    df["keywords_txt"] = df["keywords"].apply(lambda x: " ".join(_get_names(x)))
    df["cast_txt"] = df["cast"].apply(lambda x: " ".join(_get_names(x, top_n=3)))
    df["director_txt"] = df["crew"].apply(_get_director)

    final_df2 = df[["title"]].copy()
    final_df2["overview"] = df["overview"].fillna("").str.lower()
    final_df2["genres_txt"] = df["genres_txt"].fillna("").str.lower()
    final_df2["keywords_txt"] = df["keywords_txt"].fillna("").str.lower()
    final_df2["cast_txt"] = df["cast_txt"].fillna("").str.lower()
    final_df2["director_txt"] = df["director_txt"].fillna("").str.lower()

    final_df2["tags"] = (
        final_df2["overview"] + " " +
        (final_df2["genres_txt"] + " ") * 2 +
        (final_df2["keywords_txt"] + " ") * 3 +
        (final_df2["cast_txt"] + " ") * 2 +
        (final_df2["director_txt"] + " ") * 4
    )

    final_df2 = final_df2[["title", "tags"]]

    tfidf2 = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        ngram_range=ngram_range,
    )
    X2 = tfidf2.fit_transform(final_df2["tags"])
    sim2 = cosine_similarity(X2, X2)

    title_to_idx2 = pd.Series(final_df2.index, index=final_df2["title"]).to_dict()
    return final_df2, sim2, title_to_idx2


def recommend(title: str, final_df2, sim2, title_to_idx2, top_n: int = 10):
    if title not in title_to_idx2:
        candidates = (
            final_df2[final_df2["title"].str.lower().str.contains(title.lower(), na=False)]["title"]
            .head(10)
            .tolist()
        )
        return {"error": f"Film bulunamadı: {title}", "candidates": candidates}

    idx = title_to_idx2[title]
    scores = list(enumerate(sim2[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]
    return [(final_df2.iloc[i]["title"], float(score)) for i, score in scores]

