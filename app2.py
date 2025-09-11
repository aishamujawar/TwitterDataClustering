# app2.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import pickle
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="Twitter Airline Sentiment Analysis",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 3rem; color: #1da1f2;}
    .section-header {font-size: 2rem; color: #1da1f2; border-bottom: 2px solid #1da1f2; padding-bottom: 0.3rem;}
    .cluster-box {background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 20px;}
    .positive {color: green;}
    .negative {color: red;}
    .neutral {color: orange;}
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">✈️ Twitter Airline Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("""
This application performs topic clustering on Twitter airline sentiment data using your pre-trained models.
We use **Text Mining**, **K-Means Clustering**, and **LDA Topic Modeling** to discover the main topics people discuss about airlines.
""")

# Load pre-trained models
@st.cache_resource
def load_models():
    try:
        with open("tfidf_vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        with open("kmeans_model.pkl", "rb") as f:
            kmeans = pickle.load(f)
        with open("lda_model.pkl", "rb") as f:
            lda = pickle.load(f)
        with open("cluster_labels.pkl", "rb") as f:
            cluster_labels = pickle.load(f)
        
        st.sidebar.success("✅ All pre-trained models loaded successfully!")
        return vectorizer, kmeans, lda, cluster_labels
    except FileNotFoundError as e:
        st.sidebar.error(f"❌ Model file not found: {e}")
        st.sidebar.info("Please make sure all .pkl files are in the same directory as this script:")
        st.sidebar.write("- tfidf_vectorizer.pkl")
        st.sidebar.write("- kmeans_model.pkl") 
        st.sidebar.write("- lda_model.pkl")
        st.sidebar.write("- cluster_labels.pkl")
        return None, None, None, None

# Text preprocessing function (must match your Colab preprocessing)
def clean_text(text):
    text = re.sub(r"http\S+", "", text)   # remove links
    text = re.sub(r"@\w+", "", text)      # remove mentions
    text = re.sub(r"#", "", text)         # remove hashtags symbol
    text = re.sub(r"[^a-zA-Z\s]", "", text) # remove numbers/special chars
    return text.lower()

# Sample data for demonstration
@st.cache_data
def load_sample_data():
    sample_data = {
        'text': [
            "@VirginAmerica shocked my initially with limited leg room but overall good flight",
            "@VirginAmerica I love this airline so much! Great service and comfortable seats",
            "@United delayed flight again! This is the third time this month",
            "@AmericanAir waiting at the gate for 2 hours now. No updates. Terrible service",
            "@SouthwestAir lost my luggage and no one is helping me resolve this issue",
            "@JetBlue best airline for cross-country flights. Comfortable and affordable",
            "@United flight cancelled due to weather. Customer service was helpful though",
            "@AmericanAir food options are terrible. Need better choices for long flights",
            "@VirginAmerica crew was amazing! So friendly and attentive throughout the flight",
            "@SouthwestAir boarding process is chaotic. Need better organization"
        ],
        'airline': [
            'Virgin America', 'Virgin America', 'United', 'American Air', 'Southwest Air',
            'JetBlue', 'United', 'American Air', 'Virgin America', 'Southwest Air'
        ]
    }
    return pd.DataFrame(sample_data)

# Main application
def main():
    # Load pre-trained models
    vectorizer, kmeans, lda, cluster_labels = load_models()
    
    if vectorizer is None:
        st.error("Cannot continue without pre-trained models. Please upload the .pkl files.")
        return
    
    # Load sample data
    df = load_sample_data()
    
    # Sidebar
    st.sidebar.header("Settings")
    st.sidebar.info("Using your pre-trained models from Colab")
    
    # Display raw data
    if st.sidebar.checkbox("Show Raw Data"):
        st.subheader("Sample Twitter Data")
        st.dataframe(df)
    
    # Preprocess tweets (using the same function as in Colab)
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Transform using the pre-trained vectorizer
    X = vectorizer.transform(df['cleaned_text'])
    
    # Predict clusters using pre-trained KMeans
    df['cluster'] = kmeans.predict(X)
    df['cluster_label'] = df['cluster'].map(cluster_labels)
    
    # Get cluster keywords from pre-trained model
    terms = vectorizer.get_feature_names_out()
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
    
    cluster_keywords = {}
    for i in range(3):
        top_words = [terms[ind] for ind in order_centroids[i, :10]]
        cluster_keywords[i] = top_words
    
    # Get LDA topics from pre-trained model
    lda_topics = {}
    for idx, topic in enumerate(lda.components_):
        top_words = [terms[i] for i in topic.argsort()[-10:]]
        lda_topics[idx] = top_words
    
    # Section 1: Before and After Preprocessing
    st.markdown('<h2 class="section-header">1. Text Preprocessing Examples</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Tweets")
        for i in range(3):
            st.write(f"{i+1}. {df['text'].iloc[i]}")
    
    with col2:
        st.subheader("Preprocessed Tweets")
        for i in range(3):
            st.write(f"{i+1}. {df['cleaned_text'].iloc[i]}")
    
    # Section 2: Key Visualizations
    st.markdown('<h2 class="section-header">2. Model Information</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("TF-IDF Vectorizer")
        st.write(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")
        st.write(f"Max features: {vectorizer.max_features}")
        st.write(f"N-gram range: {vectorizer.ngram_range}")
    
    with col2:
        st.subheader("K-Means Model")
        st.write(f"Number of clusters: {kmeans.n_clusters}")
        st.write(f"Number of iterations: {kmeans.n_iter_}")
        st.write(f"Inertia: {kmeans.inertia_:.2f}")
    
    # Section 3: K-Means Results
    st.markdown('<h2 class="section-header">3. K-Means Clustering Results</h2>', unsafe_allow_html=True)
    
    # Cluster sizes
    st.subheader("Cluster Sizes")
    cluster_counts = df['cluster'].value_counts().sort_index()
    
    fig_cluster_sizes = px.bar(
        x=[f"Cluster {i}" for i in cluster_counts.index],
        y=cluster_counts.values,
        labels={'x': 'Cluster', 'y': 'Number of Tweets'},
        color=[f"Cluster {i}" for i in cluster_counts.index],
        title="Distribution of Tweets Across Clusters"
    )
    st.plotly_chart(fig_cluster_sizes, use_container_width=True)
    
    # Cluster keywords and interpretation
    st.subheader("Cluster Keywords and Interpretation")
    
    for cluster_id in range(3):
        with st.expander(f"Cluster {cluster_id}: {cluster_labels[cluster_id]}"):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.write("**Top Keywords:**")
                keywords = cluster_keywords[cluster_id]
                for word in keywords:
                    st.write(f"- {word}")
            
            with col2:
                # Show sample tweets from this cluster
                st.write("**Sample Tweets:**")
                cluster_tweets = df[df['cluster'] == cluster_id]['text'].head(3)
                for i, tweet in enumerate(cluster_tweets):
                    st.write(f"{i+1}. {tweet}")
    
    # Section 4: LDA Results
    st.markdown('<h2 class="section-header">4. LDA Topic Modeling Results</h2>', unsafe_allow_html=True)
    
    lda_topic_labels = {
        0: "Service Quality and Staff",
        1: "Flight Problems and Issues", 
        2: "Positive Feedback and Recommendations"
    }
    
    for topic_id in range(3):
        with st.expander(f"Topic {topic_id}: {lda_topic_labels[topic_id]}"):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.write("**Top Words:**")
                topic_words = lda_topics[topic_id]
                for word in topic_words:
                    st.write(f"- {word}")
            
            with col2:
                st.write("**Topic Interpretation:**")
                if topic_id == 0:
                    st.write("This topic focuses on airline staff, customer service, and overall service quality experiences.")
                elif topic_id == 1:
                    st.write("This topic relates to flight delays, cancellations, baggage issues, and other operational problems.")
                else:
                    st.write("This topic includes positive feedback, recommendations, and satisfactory flight experiences.")
    
    # Section 5: Try Your Own Tweet
    st.markdown('<h2 class="section-header">5. Try Your Own Tweet</h2>', unsafe_allow_html=True)
    
    user_tweet = st.text_input("Enter a tweet about airlines:", "My flight was delayed for 3 hours!")
    
    if user_tweet:
        # Preprocess
        cleaned_tweet = clean_text(user_tweet)
        
        # Transform
        tweet_vector = vectorizer.transform([cleaned_tweet])
        
        # Predict cluster
        cluster_pred = kmeans.predict(tweet_vector)[0]
        cluster_name = cluster_labels[cluster_pred]
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Processed Text", cleaned_tweet)
        
        with col2:
            st.metric("Predicted Cluster", f"Cluster {cluster_pred}")
        
        with col3:
            st.metric("Topic Category", cluster_name)
    
    # Section 6: Conclusion
    st.markdown('<h2 class="section-header">6. Conclusion and Insights</h2>', unsafe_allow_html=True)
    
    st.success("""
    **Summary of Findings:**
    
    - Using your pre-trained models from Colab, we analyzed airline tweet topics
    - Three clear themes emerged from your trained models:
      1. **Customer Service**: Staff interactions and service quality
      2. **Delays/Cancellations**: Flight operations issues
      3. **Positive Feedback**: Satisfactory experiences and recommendations
      
    - The models successfully categorize new tweets into these predefined topics
    
    **Technical Implementation:**
    
    - Loaded pre-trained TF-IDF vectorizer for text feature extraction
    - Used your trained K-Means model for clustering
    - Utilized your LDA model for topic interpretation
    - All models preserved from your original Colab training session
    """)

if __name__ == "__main__":
    main()