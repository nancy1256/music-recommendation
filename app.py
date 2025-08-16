import streamlit as st
import pandas as pd
import joblib
from spotify_api import create_spotify_client
import numpy as np

# Load pipeline and data
pipeline = joblib.load("song_cluster_pipeline.pkl")
data = pd.read_csv("clustered_songs.csv")

# Create Spotify client
sp = create_spotify_client()

# find_song
def find_song(song_name):
    row = data[data['name'].str.lower() == song_name.lower()]
    if not row.empty:
        return row.iloc[0].to_dict()
    return None

# get_song_data
def get_song_data(song_name):
    song = find_song(song_name)
    if song:
        return song
    # Fetch from Spotify
    results = sp.search(q=song_name, type="track", limit=1)
    if results['tracks']['items']:
        track = results['tracks']['items'][0]
        track_id = track.get('id')
        if not track_id or len(track_id) != 22:
            return None
        features_list = sp.audio_features(track_id)
        if not features_list or features_list[0] is None:
            return None
        features = features_list[0]
        return {
            "id": track_id,
            "name": track.get("name", ""),
            "artists": ", ".join([a["name"] for a in track.get("artists", [])]),
            "danceability": features.get("danceability", 0),
            "energy": features.get("energy", 0),
            "loudness": features.get("loudness", 0),
            "speechiness": features.get("speechiness", 0),
            "acousticness": features.get("acousticness", 0),
            "instrumentalness": features.get("instrumentalness", 0),
            "liveness": features.get("liveness", 0),
            "valence": features.get("valence", 0),
            "tempo": features.get("tempo", 0),
            "popularity": track.get("popularity", 0)
        }
    return None

# flatten_dict_list
def flatten_dict_list(dict_list):
    flat_dict = {}
    for d in dict_list:
        for key, val in d.items():
            flat_dict.setdefault(key, []).append(val)
    return flat_dict

# get_mean_vector
def get_mean_vector(songs, feature_cols=None):
    feature_cols = feature_cols or ['danceability', 'energy', 'loudness', 'speechiness',
                                    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
    vectors = []
    for song_name in songs:
        song = get_song_data(song_name)
        if song:
            vectors.append([song.get(f, 0) for f in feature_cols])
    if not vectors:
        return None
    return np.mean(vectors, axis=0)

# recommend_songs
def recommend_songs(song_list, num_recs=5, filters=None):
    filters = filters or {}
    mean_vector = get_mean_vector(song_list)
    if mean_vector is None:
        return pd.DataFrame()
    
    cluster_label = pipeline.predict(pd.DataFrame([mean_vector], columns=['danceability', 'energy', 'loudness',
                                                                         'speechiness', 'acousticness',
                                                                         'instrumentalness', 'liveness',
                                                                         'valence', 'tempo']))[0]
    recs = data[data['cluster_label'] == cluster_label].copy()
    
    for key, (low, high) in filters.items():
        if key in recs.columns:
            recs = recs[recs[key].between(low, high)]
    
    recs = recs.sample(n=min(num_recs, len(recs)), replace=False) if not recs.empty else recs
    return recs

# Streamlit UI
st.set_page_config(page_title="MyGroove Song Recommender", page_icon="🎵", layout="wide")
st.title("MyGroove Song Recommender")
st.write("Find songs that vibe like your favorites!")

# Mode selection
mode_choice = st.radio("Search mode:", ["By Song", "By Artist"], horizontal=True)
num_recs = st.slider("Number of recommendations:", 1, 20, 5)

# Advanced filters
with st.expander("More Options (Advanced Filters)"):
    energy_range = st.slider("Energy", 0.0, 1.0, (0.0, 1.0))
    popularity_range = st.slider("Popularity", 0, 100, (0, 100))
    dance_range = st.slider("Danceability", 0.0, 1.0, (0.0, 1.0))

filters = {
    "energy": energy_range,
    "danceability": dance_range,
    "popularity": popularity_range
}

# By Song Mode
if mode_choice == "By Song":
    selected_song_dropdown = st.selectbox("Pick from dataset:", sorted(data['name'].unique()))
    selected_song_input = st.text_input("Or type a new song:")
    selected_song = selected_song_input.strip() if selected_song_input else selected_song_dropdown

    if st.button("Recommend Similar Songs") and selected_song:
        recommendations = recommend_songs([selected_song], num_recs=num_recs, filters=filters)
        if not recommendations.empty:
            st.write(f"### Songs similar to *{selected_song}*:")
            for _, row in recommendations.iterrows():
                st.markdown(f"**{row['name']}** by *{row['artists']}*  \n"
                            f"Popularity: {row['popularity']} | "
                            f"Energy: {row['energy']:.2f} | "
                            f"Danceability: {row['danceability']:.2f}")
        else:
            st.warning("No recommendations found.")

# By Artist Mode
elif mode_choice == "By Artist":
    selected_artist_dropdown = st.selectbox("Pick from dataset:", sorted(data['artists'].unique()))
    selected_artist_input = st.text_input("Or type a new artist:")
    selected_artist = selected_artist_input.strip() if selected_artist_input else selected_artist_dropdown

    if st.button("Recommend Songs from Artist's Style") and selected_artist:
        # Get all songs by this artist in dataset
        artist_songs_in_data = data[data['artists'] == selected_artist]['name'].tolist()
        if not artist_songs_in_data:
            # Fetch from Spotify (top 5 tracks)
            results = sp.search(q=f"artist:{selected_artist}", type="track", limit=5)
            artist_songs_in_data = [track['name'] for track in results['tracks']['items']] if results['tracks']['items'] else []

        if artist_songs_in_data:
            recommendations = recommend_songs(artist_songs_in_data, num_recs=num_recs, filters=filters)
            if not recommendations.empty:
                st.write(f"### Songs with a vibe similar to *{selected_artist}*:")
                for _, row in recommendations.iterrows():
                    st.markdown(f"**{row['name']}** by *{row['artists']}*  \n"
                                f"Popularity: {row['popularity']} | "
                                f"Energy: {row['energy']:.2f} | "
                                f"Danceability: {row['danceability']:.2f}")
            else:
                st.warning("No recommendations found.")
        else:
            st.warning("No songs found for this artist.")
