# Movie Recommendation System (Content-Based)

## Amaç
Kullanıcının sevdiği filme göre benzer filmleri önermek (content-based recommendation).

## Yöntem
- Özellik birleştirme: `overview + genres + keywords + cast + director`
- Metin vektörleştirme: **TF-IDF**
- Benzerlik metriği: **Cosine Similarity**
- Arayüz: **Streamlit**

## Veri Seti
TMDB 5000 Movies Dataset:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

## Kurulum
```bash
pip install -r requirements.txt
```

## Çalıştırma (Streamlit)
Proje klasöründe:
```bash
streamlit run app.py
```

## Proje Yapısı
- `app.py` : Streamlit arayüzü
- `src/recommender.py` : model oluşturma ve öneri fonksiyonu
- `data/` : dataset (repo’ya eklenmez / local)
- `notebooks/` : geliştirme notebook’ları (opsiyonel)