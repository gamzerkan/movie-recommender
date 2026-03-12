# Movie Recommendation System (Content-Based)

## Amaç
Kullanıcının sevdiği filme göre benzer filmleri önermek (content-based recommendation).

## Yöntem
- Film içerik özellikleri birleştirildi: `overview + genres + keywords + cast + director`
- Metin vektörleştirme: **TF-IDF**
- Benzerlik metriği: **Cosine Similarity**
- (Opsiyonel) Kullanıcı hatalı yazarsa film adını bulmak için **fuzzy matching** (RapidFuzz)

## Veri Seti
TMDB 5000 Movies Dataset:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

> Not: Dataset dosyalarını `data/` klasörüne koyun.

## Kurulum
```bash
pip install -r requirements.txt
```

## Çalıştırma (Jupyter)
1. `notebooks/movie_recommender.ipynb` dosyasını açın
2. Hücreleri sırasıyla çalıştırın
3. `recommend2("Interstellar")` gibi fonksiyonlarla öneri alın

## Örnek
Kullanıcı: Interstellar  
Öneriler: The Martian, Apollo 13, Gravity, Contact, Inception ... (benzerlik skoruna göre)

## Proje Yapısı
- `data/` : dataset
- `notebooks/` : geliştirme notebook’u
- `src/` : (opsiyonel) kodları modülleştirme alanı