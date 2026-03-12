import streamlit as st
from src.recommender import build_model, recommend

st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("Movie Recommendation System")
st.write("Sevdiğin filme göre benzer filmleri önerir (TF-IDF + Cosine Similarity).")

@st.cache_data(show_spinner=False)
def load_model():
    final_df2, sim2, title_to_idx2 = build_model(
        movies_csv_path="data/tmdb_5000_movies.csv",
        credits_csv_path="data/tmdb_5000_credits.csv",
    )
    return final_df2, sim2, title_to_idx2

with st.spinner("Model hazırlanıyor (ilk açılış 10-30 sn sürebilir)..."):
    final_df2, sim2, title_to_idx2 = load_model()

with st.form("recommend_form"):
    movie_title = st.text_input("Bir film adı yaz:", value="Interstellar")
    top_n = st.slider("Kaç öneri gösterilsin?", 3, 20, 10)
    submitted = st.form_submit_button("Öner")

if submitted:
    result = recommend(movie_title, final_df2, sim2, title_to_idx2, top_n=top_n)

    if isinstance(result, dict) and "error" in result:
        st.error(result["error"])
        if result.get("candidates"):
            st.info("Benzer eşleşmeler:")
            for c in result["candidates"]:
                st.write("-", c)
    else:
        st.subheader("Öneriler")
        for i, (title, score) in enumerate(result, 1):
            st.write(f"{i}. {title} (score={score:.3f})")