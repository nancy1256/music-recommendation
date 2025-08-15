import streamlit as st
import pandas as pd
import joblib
from spotify_api import create_spotify_client  # Your Spotify client

# Load saved pipeline (Scaler + KMeans)
pipeline = joblib.load("song_cluster_pipeline.pkl")

# Load clustered dataset
data = pd.read_csv("clustered_songs.csv")

# Create Spotify client
sp = create_spotify_client()

# Safe helper function
def get_song_features(song_name):
    results = sp.search(q=song_name, type="track", limit=1)
    if results['tracks']['items']:
        track = results['tracks']['items'][0]
        track_id = track.get('id')

        if not track_id or len(track_id) != 22:
            return None

        try:
            features_list = sp.audio_features(track_id)
            if not features_list or features_list[0] is None:
                return None
            features = features_list[0]
        except Exception as e:
            st.warning(f"Spotify returned an error for this track: {e}")
            return None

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

#  Streamlit UI
st.set_page_config(page_title="MyGroove Song Recommender", page_icon="🎵", layout="wide")
st.title("MyGroove Song Recommender")
st.write("Find songs that vibe like your favorites!")

# Mode selection
mode_choice = st.radio("Search mode:", ["By Song", "By Artist"], horizontal=True)

# Slider for number of recommendations
num_recs = st.slider("Number of recommendations:", 1, 20, 5)

# More Options
with st.expander("More Options (Advanced Filters)"):
    st.caption("Tweak these settings if you want more precise recommendations. Otherwise, just leave them as they are!")
    energy_range = st.slider("Energy", 0.0, 1.0, (0.0, 1.0))
    popularity_range = st.slider("Popularity", 0, 100, (0, 100))
    dance_range = st.slider("Danceability", 0.0, 1.0, (0.0, 1.0))

#  Song Mode
if mode_choice == "By Song":
    st.write("### Select a song from dataset or type a new one")
    selected_song_dropdown = st.selectbox("Pick from dataset:", sorted(data['name'].unique()))
    selected_song_input = st.text_input("Or type a new song:")
    
    selected_song = selected_song_input.strip() if selected_song_input else selected_song_dropdown

    if st.button("Recommend Similar Songs") and selected_song:
        if selected_song in data['name'].values:
            # From dataset
            song_cluster = data.loc[data['name'] == selected_song, 'cluster_label'].iloc[0]
            recs = data[data['cluster_label'] == song_cluster].copy()
        else:
            # From Spotify
            st.info(f"'{selected_song}' not found in dataset. Searching Spotify...")
            features = get_song_features(selected_song)
            if features:
                features_df = pd.DataFrame([features]).drop(columns=["id","name","artists"])
                song_cluster = pipeline.predict(features_df)[0]
                recs = data[data['cluster_label'] == song_cluster].copy()
            else:
                st.error("Song not found on Spotify.")
                st.stop()

        # Apply filters
        recs = recs[
            recs['energy'].between(*energy_range) &
            recs['popularity'].between(*popularity_range) &
            recs['danceability'].between(*dance_range)
        ]
        recs = recs.sample(n=min(num_recs, len(recs)), replace=False)

        if not recs.empty:
            st.write(f"### Songs similar to *{selected_song}*:")
            for _, row in recs.iterrows():
                st.markdown(f"**{row['name']}** by *{row['artists']}*  \n"
                            f"Popularity: {row['popularity']} | "
                            f"Energy: {row['energy']:.2f} | "
                            f"Danceability: {row['danceability']:.2f}")
                if 'id' in row and pd.notnull(row['id']):
                    st.markdown(
                        f'<iframe src="https://open.spotify.com/embed/track/{row["id"]}" '
                        'width="300" height="80" frameborder="0" allowtransparency="true" '
                        'allow="encrypted-media"></iframe>',
                        unsafe_allow_html=True
                    )

            st.subheader("Recommendation Table")
            st.dataframe(recs[['name', 'artists', 'popularity', 'energy', 'danceability', 'tempo']])
        else:
            st.warning("No songs match your filters.")

# Artist Mode
elif mode_choice == "By Artist":
    st.write("### Select an artist from dataset or type a new one")
    selected_artist_dropdown = st.selectbox("Pick from dataset:", sorted(data['artists'].unique()))
    selected_artist_input = st.text_input("Or type a new artist:")
    
    selected_artist = selected_artist_input.strip() if selected_artist_input else selected_artist_dropdown

    if st.button("Recommend Songs from Artist's Style") and selected_artist:
        if selected_artist in data['artists'].values:
            artist_clusters = data.loc[data['artists'] == selected_artist, 'cluster_label'].unique()
            recs = data[data['cluster_label'].isin(artist_clusters) & (data['artists'] != selected_artist)].copy()
        else:
            st.info(f"'{selected_artist}' not found in dataset. Searching Spotify...")
            results = sp.search(q=f"artist:{selected_artist}", type="track", limit=5)
            if results['tracks']['items']:
                artist_songs = []
                for track in results['tracks']['items']:
                    track_id = track.get('id')
                    if not track_id or len(track_id) != 22:
                        continue
                    try:
                        features_list = sp.audio_features(track_id)
                        if not features_list or features_list[0] is None:
                            continue
                        features = features_list[0]
                        features_df = pd.DataFrame([{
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
                        }])
                        cluster = pipeline.predict(features_df)[0]
                        artist_songs.append(cluster)
                    except Exception:
                        continue
                if artist_songs:
                    recs = data[data['cluster_label'].isin(artist_songs)].copy()
                else:
                    st.error("No tracks found on Spotify for this artist.")
                    st.stop()
            else:
                st.error("Artist not found on Spotify.")
                st.stop()

        # Apply filters
        recs = recs[
            recs['energy'].between(*energy_range) &
            recs['popularity'].between(*popularity_range) &
            recs['danceability'].between(*dance_range)
        ]
        recs = recs.sample(n=min(num_recs, len(recs)), replace=False)

        if not recs.empty:
            st.write(f"### Songs with a vibe similar to *{selected_artist}*:")
            for _, row in recs.iterrows():
                st.markdown(f"**{row['name']}** by *{row['artists']}*  \n"
                            f"Popularity: {row['popularity']} | "
                            f"Energy: {row['energy']:.2f} | "
                            f"Danceability: {row['danceability']:.2f}")
                if 'id' in row and pd.notnull(row['id']):
                    st.markdown(
                        f'<iframe src="https://open.spotify.com/embed/track/{row["id"]}" '
                        'width="300" height="80" frameborder="0" allowtransparency="true" '
                        'allow="encrypted-media"></iframe>',
                        unsafe_allow_html=True
                    )

            st.subheader("Recommendation Table")
            st.dataframe(recs[['name', 'artists', 'popularity', 'energy', 'danceability', 'tempo']])
        else:
            st.warning("No songs match your filters.")
