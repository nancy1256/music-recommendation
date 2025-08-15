# Music Recommendation System

This project is a simple music recommendation system built using Python, the Spotify API (via Spotipy), and Streamlit.
It recommends songs based on their audio features and allows users to search for tracks interactively.

## Features

* Recommends similar songs using numeric audio features.
* Uses Spotify API to fetch song details and features.
* Visualizes data such as the number of songs per decade.
* Interactive web app built with Streamlit.

## Technologies Used

* Python
* Spotipy (Spotify API)
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* Streamlit

## How to Run

1. Clone this repository

```
git clone https://github.com/yourusername/music_recommendation.git
cd music_recommendation
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Create a `.env` file in the root folder with your Spotify API credentials:

```
SPOTIPY_CLIENT_ID=your_client_id
SPOTIPY_CLIENT_SECRET=your_client_secret
SPOTIPY_REDIRECT_URI=http://localhost:8888/callback
```

4. Run the Streamlit app

```
streamlit run app.py
```
