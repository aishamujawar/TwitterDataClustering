# app_combined.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import pickle
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download required NLTK data
try:
    nltk.download('vader_lexicon')
except:
    st.warning("NLTK vader_lexicon download failed. Using simplified sentiment analysis.")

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
    .main-header {
        font-size: 3.5rem;
        color: #1DA1F2;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #14171A;
        border-bottom: 2px solid #1DA1F2;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
    .section-header {
        font-size: 2rem; 
        color: #1da1f2; 
        border-bottom: 2px solid #1da1f2; 
        padding-bottom: 0.3rem;
        margin-top: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: bold;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1DA1F2;
        color: white;
    }
    .card {
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        background-color: white;
        margin-bottom: 20px;
    }
    .result-box {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        font-weight: bold;
    }
    .positive {
        background-color: #E1F5FE;
        color: #0277BD;
        border-left: 5px solid #0277BD;
    }
    .negative {
        background-color: #FFEBEE;
        color: #C62828;
        border-left: 5px solid #C62828;
    }
    .neutral {
        background-color: #F5F5F5;
        color: #424242;
        border-left: 5px solid #424242;
    }
    .cluster {
        background-color: #E8F5E9;
        color: #2E7D32;
        border-left: 5px solid #2E7D32;
    }
    .cluster-box {
        background-color: #f0f2f6; 
        padding: 20px; 
        border-radius: 10px; 
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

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
        
        return vectorizer, kmeans, lda, cluster_labels
    except FileNotFoundError as e:
        st.error(f"❌ Model file not found: {e}")
        st.info("Please make sure all .pkl files are in the same directory as this script:")
        st.write("- tfidf_vectorizer.pkl")
        st.write("- kmeans_model.pkl") 
        st.write("- lda_model.pkl")
        st.write("- cluster_labels.pkl")
        return None, None, None, None

# Text preprocessing function (same as training)
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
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
            "@SouthwestAir boarding process is chaotic. Need better organization",
            "@JetBlue extra legroom is worth every penny. Much more comfortable flight",
            "@United seats are too small. Very uncomfortable for a 5-hour flight",
            "@AmericanAir entertainment system didn't work for the entire flight. Very disappointing",
            "@VirginAmerica on-time departure and arrival. Perfect flight experience",
            "@SouthwestAir free baggage policy is the best in the industry. Saves me so much money"
        ],
        'airline': [
            'Virgin America', 'Virgin America', 'United', 'American Air', 'Southwest Air',
            'JetBlue', 'United', 'American Air', 'Virgin America', 'Southwest Air',
            'JetBlue', 'United', 'American Air', 'Virgin America', 'Southwest Air'
        ]
    }
    return pd.DataFrame(sample_data)

# Load actual dataset
@st.cache_data
def load_actual_data():
    try:
        df = pd.read_csv("Tweets.csv")
        return df
    except:
        st.warning("Could not load Tweets.csv. Using sample data for demonstration.")
        return load_sample_data()

# Page 1: Topic Clustering (from app2.py)
def show_topic_clustering():
    st.markdown('<h1 class="main-header"> Twitter Airline Topic Clustering</h1>', unsafe_allow_html=True)
    st.markdown("""
    This page demonstrates topic clustering on Twitter airline sentiment data using unsupervised learning techniques.
    We used **Text Mining**, **K-Means Clustering**, and **LDA Topic Modeling** to discover the main topics people discuss about airlines.
    """)
    
    # Load pre-trained models
    vectorizer, kmeans, lda, cluster_labels = load_models()
    
    if vectorizer is None:
        st.error("Cannot continue without pre-trained models. Please upload the .pkl files.")
        return
    
    # Load sample data
    df = load_sample_data()
    
    # Display raw data
    if st.sidebar.checkbox("Show Raw Data", key="clustering_raw_data"):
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

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("K-Means Model")
        st.write(f"Number of clusters: {kmeans.n_clusters}")
        st.write(f"Number of iterations: {kmeans.n_iter_}")
        st.write(f"Inertia: {kmeans.inertia_:.2f}")
        st.write(f"Random state: {kmeans.random_state}")

    with col2:
        st.subheader("LDA Model")
        st.write(f"Number of topics: {lda.n_components}")
        st.write(f"Number of iterations: {lda.max_iter}")
        st.write(f"Learning method: {lda.learning_method}")
        st.write(f"Random state: {lda.random_state}")

    with col3:
        st.subheader("TF-IDF Vectorizer")
        st.write(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")
        st.write(f"Max features: {vectorizer.max_features}")
        st.write(f"N-gram range: {vectorizer.ngram_range}")
        st.write(f"Stop words: {'English' if vectorizer.stop_words == 'english' else 'Custom'}")
    
    # Section 3: K-Means Results
    st.markdown('<h2 class="section-header">3. K-Means Clustering Results</h2>', unsafe_allow_html=True)

    # Create meaningful cluster names based on your Colab results
    cluster_names = {
        0: "Customer Service",
        1: "Flight Delays & Cancellations", 
        2: "Positive Experiences"
    }

    # Cluster sizes
    st.subheader("Cluster Distribution")
    cluster_counts = df['cluster'].value_counts().sort_index()
    cluster_percentages = (cluster_counts / len(df) * 100).round(1)

    fig = px.bar(
        x=[cluster_names[i] for i in cluster_counts.index],
        y=cluster_counts.values,
        labels={'x': 'Topic Cluster', 'y': 'Number of Tweets'},
        title="Distribution of Tweets Across Topic Clusters",
        color=[cluster_names[i] for i in cluster_counts.index],
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Display cluster statistics
    # cols = st.columns(3)
    # for i, count in enumerate(cluster_counts):
    #    with cols[i]:
    #        st.metric(
    #            label=cluster_names[i],
    #            value=f"{count} tweets",
    #            delta=f"{cluster_percentages[i]}% of total"
    #        )

    # Cluster keywords and interpretation
    st.subheader("Cluster Analysis")
    st.write("Each cluster represents a distinct topic pattern identified from the tweets:")

    for cluster_id in range(3):
        with st.expander(f"{cluster_names[cluster_id]}", expanded=True if cluster_id == 0 else False):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.write("**Top Keywords:**")
                keywords = cluster_keywords[cluster_id]
                for word in keywords:
                    st.write(f"• {word}")
            
            with col2:
                st.write("**Topic Description:**")
                if cluster_id == 0:
                    st.write("This cluster focuses on customer service interactions, staff behavior, and service quality experiences with airline personnel.")
                elif cluster_id == 1:
                    st.write("This cluster contains discussions about flight delays, cancellations, scheduling issues, and operational problems.")
                else:
                    st.write("This cluster includes positive feedback, satisfactory experiences, and recommendations about airline services.")

    # Section 4: LDA Results
    st.markdown('<h2 class="section-header">4. LDA Topic Modeling Results</h2>', unsafe_allow_html=True)

    # Create meaningful topic names for LDA
    lda_topic_names = {
        0: "Flight Operations & Scheduling",
        1: "Customer Service Quality", 
        2: "Positive Feedback & Satisfaction"
    }

    st.subheader("Topic Word Distributions")
    st.write("LDA identifies latent topics by analyzing word co-occurrence patterns:")

    # Create a clean visualization of LDA topics
    topic_data = []
    for topic_id in range(3):
        topic_words = lda_topics[topic_id]
        weights = lda.components_[topic_id][-10:][::-1]
        for word, weight in zip(topic_words, weights):
            topic_data.append({
                'Topic': lda_topic_names[topic_id],
                'Word': word,
                'Weight': weight
            })

    topic_df = pd.DataFrame(topic_data)

    fig = px.bar(
        topic_df,
        x='Weight',
        y='Word',
        facet_row='Topic',
        title='Top Words by Topic (LDA)',
        labels={'Weight': 'Topic Weight', 'Word': ''},
        height=600
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Topic interpretations
    st.subheader("Topic Interpretations")

    lda_topic_descriptions = {
        0: "Focuses on flight timing, delays, cancellations, boarding processes, and scheduling issues",
        1: "Centers around customer service experiences, staff interactions, help requests, and service quality", 
        2: "Contains positive feedback, recommendations, satisfactory experiences, and service compliments"
    }

    for topic_id in range(3):
        with st.expander(f"{lda_topic_names[topic_id]}", expanded=True if topic_id == 0 else False):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.write("**Top Words:**")
                topic_words = lda_topics[topic_id]
                for word in topic_words:
                    st.write(f"• {word}")
            
            with col2:
                st.write("**Interpretation:**")
                st.write(lda_topic_descriptions[topic_id])

    # Section 5: Method Comparison
    st.markdown('<h2 class="section-header">5. Method Comparison</h2>', unsafe_allow_html=True)

    st.write("""
    **K-Means Clustering:**
    - Hard clustering: Each tweet assigned to exactly one cluster
    - Based on Euclidean distance in vector space
    - Results in distinct, non-overlapping groups

    **LDA Topic Modeling:**
    - Soft clustering: Each tweet can belong to multiple topics
    - Based on probabilistic word distributions
    - Captures thematic overlaps and mixed topics
    """)

    # Simple comparison table with cluster/topic names
    comparison_data = []
    for i in range(3):
        comparison_data.append({
            'Method': 'K-Means',
            'Cluster/Topic': cluster_names[i],
            'Description': 'Hard clustering based on distance'
        })
    for i in range(3):
        comparison_data.append({
            'Method': 'LDA',
            'Cluster/Topic': lda_topic_names[i],
            'Description': 'Probabilistic topic modeling'
        })

    st.table(pd.DataFrame(comparison_data))

    # Section 5: Cluster Evaluation Metrics (for KMeans only)
    st.markdown('<h2 class="section-header">6. Cluster Evaluation Metrics</h2>', unsafe_allow_html=True)

    # Display metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Silhouette Score", "0.006")
    with col2:
        st.metric("Davies-Bouldin Index", "11.153")
    with col3:
        st.metric("Calinski-Harabasz Index", "51.402")

    # Detailed explanation
    st.write("""
    To objectively assess the quality of clusters formed by *K-Means, we used three well-known **cluster validation metrics*.  
    These do *not apply to LDA, because LDA is a probabilistic (soft) clustering model, while these metrics assume **hard partitioning* of data.

    ---

    ### 🔹 1. Silhouette Score (0.006)
    - *What it measures:*  
      How well each data point fits into its assigned cluster compared to other clusters.  
      - Ranges from *-1 to +1*.  
      - +1 → points are very well matched to their cluster and far from others.  
      - 0 → overlapping clusters.  
      - -1 → points may be misclassified.

    - *Our score (0.006):*  
      Almost zero → indicates *significant overlap between clusters*.  
      This is expected because tweets are short, noisy, and often contain mixed themes.

    ---

    ### 🔹 2. Davies–Bouldin Index (11.153)
    - *What it measures:*  
      Ratio of *intra-cluster similarity* (compactness) to *inter-cluster difference* (separation).  
      - Lower is better.  
      - 0 → perfect clustering.  
      - Higher values → clusters are not well separated.

    - *Our score (11.153):*  
      A *high value* → shows that the clusters are *not compact and overlap strongly*.  
      In text data, this usually happens when topics share common vocabulary.

    ---

    ### 🔹 3. Calinski–Harabasz Index (51.402)
    - *What it measures:*  
      Ratio of *between-cluster dispersion* to *within-cluster dispersion*.  
      - Higher values → better defined and more separated clusters.

    - *Our score (51.402):*  
      Relatively *low* for a dataset of this size → indicates *weak separation* between clusters.  
      Still, it suggests that there is some structure, but not very strong.

    ---

    ### 🔹 Why this matters
    - These scores provide *objective evidence* about how meaningful our clusters are.  
    - They highlight the *challenge of clustering tweets*: short, ambiguous texts rarely form neat, separable groups.  
    - Even with low scores, clustering is still *useful when combined with keywords and sentiment analysis* — helping us identify general themes and emotions in the data.
    """)
    
    # Section 6: Conclusion
    st.markdown('<h2 class="section-header">6. Conclusion and Insights</h2>', unsafe_allow_html=True)
    
    st.success("""
    **Summary of Findings:**
    
    - Using pre-trained models from Colab, we analyzed airline tweet topics
    - Three clear themes emerged from our trained models:
      1. **Customer Service**: Staff interactions and service quality
      2. **Delays/Cancellations**: Flight operations issues
      3. **Positive Feedback**: Satisfactory experiences and recommendations
      
    - The models successfully categorized tweets into these predefined topics
    
    **Technical Implementation:**
    
    - Loaded pre-trained TF-IDF vectorizer for text feature extraction
    - Used our trained K-Means model for clustering
    - Utilized our LDA model for topic interpretation
    - All models preserved from our original Colab training session
    """)

# Page 2: Dataset Explorer (from app.py)
def show_dataset_explorer():
    st.markdown('<h1 class="main-header"> Twitter Airline Dataset </h1>', unsafe_allow_html=True)
    st.markdown("Explore the Twitter Airline Sentiment dataset with filtering and visualization options.")
    
    # Load dataset
    df = load_actual_data()
    
    # Show dataset metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Tweets", len(df))
        
    with col2:
        if 'airline' in df.columns:
            st.metric("Airlines", df['airline'].nunique())
        else:
            st.metric("Airlines", "N/A")
            
    with col3:
        if 'airline_sentiment' in df.columns:
            positive_tweets = len(df[df['airline_sentiment'] == 'positive'])
            st.metric("Positive Tweets", positive_tweets)
        else:
            st.metric("Positive Tweets", "N/A")
            
    with col4:
        if 'airline_sentiment' in df.columns:
            negative_tweets = len(df[df['airline_sentiment'] == 'negative'])
            st.metric("Negative Tweets", negative_tweets)
        else:
            st.metric("Negative Tweets", "N/A")
    
    # Display column information
    with st.expander("Dataset Information"):
        st.write(f"**Columns:** {list(df.columns)}")
        st.write(f"**Shape:** {df.shape}")
        if 'airline' in df.columns:
            st.write(f"**Airlines:** {', '.join(df['airline'].unique())}")
    
    # Filters
    st.markdown("### Filter Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'airline' in df.columns:
            airlines = st.multiselect(
                "Filter by Airline:",
                options=df['airline'].unique(),
                default=df['airline'].unique()[:3] if len(df['airline'].unique()) > 3 else df['airline'].unique(),
                key="airline_filter"
            )
        else:
            st.info("Airline column not available")
    
    with col2:
        if 'airline_sentiment' in df.columns:
            sentiments = st.multiselect(
                "Filter by Sentiment:",
                options=df['airline_sentiment'].unique(),
                default=df['airline_sentiment'].unique(),
                key="sentiment_filter"
            )
        else:
            st.info("Sentiment column not available")
    
    # Apply filters
    filtered_df = df.copy()
    if 'airline' in df.columns and 'airline' in locals() and airlines:
        filtered_df = filtered_df[filtered_df['airline'].isin(airlines)]
    if 'airline_sentiment' in df.columns and 'sentiments' in locals() and sentiments:
        filtered_df = filtered_df[filtered_df['airline_sentiment'].isin(sentiments)]
    
    # Display the data with "Show More" functionality
    st.markdown(f"**Displaying {len(filtered_df)} tweets**")
    
    # Initialize session state for row display
    if 'rows_to_show' not in st.session_state:
        st.session_state.rows_to_show = 20
    
    # Display the data
    st.dataframe(
        filtered_df.head(st.session_state.rows_to_show),
        use_container_width=True,
        hide_index=True
    )
    
    # Show more rows button
    if st.session_state.rows_to_show < len(filtered_df):
        if st.button("Show More Rows", use_container_width=True, key="show_more"):
            st.session_state.rows_to_show += 100
            st.rerun()
    else:
        st.success("All rows are displayed.")
    
    # Reset view button
    if st.session_state.rows_to_show > 20:
        if st.button("Reset View", use_container_width=True, key="reset_view"):
            st.session_state.rows_to_show = 20
            st.rerun()
    
    # Download option
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_tweets.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_csv"
    )
    
    # Visualizations
    st.markdown("### Data Visualizations")
    
    # Sample charts based on the dataset
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Sentiment Distribution")
        if 'airline_sentiment' in df.columns:
            sentiment_counts = df['airline_sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['sentiment', 'count']
            
            fig = px.pie(
                sentiment_counts, 
                values='count', 
                names='sentiment',
                color='sentiment',
                color_discrete_map={'positive':'#0277BD', 'neutral':'#424242', 'negative':'#C62828'}
            )
            fig.update_layout(showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sentiment data not available in this dataset")
    
    with col2:
        st.markdown("#### Tweets by Airline")
        if 'airline' in df.columns:
            airline_counts = df['airline'].value_counts().reset_index()
            airline_counts.columns = ['airline', 'count']
            
            fig = px.bar(
                airline_counts, 
                x='airline', 
                y='count',
                color='airline'
            )
            fig.update_layout(
                xaxis_title="Airline",
                yaxis_title="Number of Tweets"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Airline data not available in this dataset")
    
    # Second row of charts
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### Sentiment by Airline")
        if 'airline' in df.columns and 'airline_sentiment' in df.columns:
            sentiment_airline = pd.crosstab(df['airline'], df['airline_sentiment']).reset_index()
            sentiment_airline_melted = sentiment_airline.melt(id_vars='airline', 
                                                              var_name='sentiment', 
                                                              value_name='count')
            
            fig = px.bar(
                sentiment_airline_melted, 
                x='airline', 
                y='count',
                color='sentiment',
                color_discrete_map={'positive':'#0277BD', 'neutral':'#424242', 'negative':'#C62828'}
            )
            fig.update_layout(
                xaxis_title="Airline",
                yaxis_title="Number of Tweets"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Required data not available for this visualization")
    
    with col4:
        st.markdown("#### Topic Clusters")
        # Load cluster labels if available
        vectorizer, kmeans, lda, cluster_labels = load_models()
        if cluster_labels is not None:
            # Sample data - in a real scenario, you would use actual cluster distribution
            cluster_data = pd.DataFrame({
                'cluster': list(cluster_labels.values()),
                'size': [35, 25, 20]  # Example sizes
            })
            
            fig = px.bar(
                cluster_data, 
                x='size', 
                y='cluster',
                orientation='h',
                color='cluster'
            )
            fig.update_layout(
                xaxis_title="Percentage of Tweets",
                yaxis_title="Topic Cluster"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Cluster data not available")

# Page 3: Sentiment Analysis (from app.py)
def show_sentiment_analysis():
    st.markdown('<h1 class="main-header"> Twitter Airline Sentiment Analysis</h1>', unsafe_allow_html=True)
    st.markdown("Analyze tweet sentiment and discover topic clusters in airline-related tweets.")
    
    # Load pre-trained models
    vectorizer, kmeans, lda, cluster_labels = load_models()
    
    if vectorizer is None:
        st.error("Cannot continue without pre-trained models. Please upload the .pkl files.")
        return
    
    # Initialize sentiment analyzer
    try:
        sia = SentimentIntensityAnalyzer()
    except:
        # Fallback if VADER is not available
        class SimpleSentimentAnalyzer:
            def polarity_scores(self, text):
                # Simple rule-based sentiment as fallback
                positive_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best', 'awesome', 'fantastic']
                negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 'horrible', 'disappointing', 'frustrating']
                
                text_lower = text.lower()
                pos_count = sum(1 for word in positive_words if word in text_lower)
                neg_count = sum(1 for word in negative_words if word in text_lower)
                
                if pos_count > neg_count:
                    return {'compound': 0.5}
                elif neg_count > pos_count:
                    return {'compound': -0.5}
                else:
                    return {'compound': 0}
        
        sia = SimpleSentimentAnalyzer()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area(
            "Write your airline-related tweet here:",
            height=150,
            placeholder="e.g., 'Just had an amazing flight with @Delta! Great service and on-time departure.'",
            key="sentiment_input"
        )
        
        if st.button("✈️ Analyze Tweet", type="primary", use_container_width=True, key="analyze_btn"):
            if user_input.strip() == "":
                st.warning("Please enter a tweet.")
            else:
                # Clean + vectorize
                cleaned = clean_text(user_input)
                vectorized = vectorizer.transform([cleaned])
                
                # Predict cluster
                cluster_num = kmeans.predict(vectorized)[0]
                cluster_name = cluster_labels[cluster_num]
                
                # Predict sentiment
                sentiment_score = sia.polarity_scores(user_input)['compound']
                if sentiment_score > 0.05:
                    sentiment_label = "Positive"
                    sentiment_emoji = "😊"
                elif sentiment_score < -0.05:
                    sentiment_label = "Negative"
                    sentiment_emoji = "😞"
                else:
                    sentiment_label = "Neutral"
                    sentiment_emoji = "😐"
                
                # Display results in a nice layout
                st.markdown("### Analysis Results")
                
                result_col1, result_col2 = st.columns(2)
                
                with result_col1:
                    st.markdown(f'<div class="result-box {sentiment_label.lower()}">{sentiment_emoji} Sentiment: {sentiment_label}</div>', unsafe_allow_html=True)
                    
                with result_col2:
                    st.markdown(f'<div class="result-box cluster">📊 Cluster: {cluster_name}</div>', unsafe_allow_html=True)
                
                # Show detailed scores
                with st.expander("View Detailed Scores"):
                    sentiment_scores = sia.polarity_scores(user_input)
                    st.write(f"Compound Score: {sentiment_scores['compound']:.3f}")
                    if hasattr(sentiment_scores, 'pos'):
                        st.write(f"Positive Score: {sentiment_scores['pos']:.3f}")
                        st.write(f"Negative Score: {sentiment_scores['neg']:.3f}")
                        st.write(f"Neutral Score: {sentiment_scores['neu']:.3f}")
    
    with col2:
        st.markdown("### Example Tweets")
        st.info('"Loving the new in-flight entertainment system on @AmericanAir! ✈️ #travel"')
        st.info('"My flight with @United was delayed by 3 hours. So frustrating! 😠"')
        st.info('"The service on @JetBlue is always reliable. No complaints here."')

# Main app
def main():
    # Sidebar navigation
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/733/733579.png", width=100)
        st.title("Navigation")
        st.markdown("---")
        
        page = st.radio(
            "Go to:",
            ["Topic Clustering", "Dataset Explorer", "Sentiment Analysis"],
            index=0
        )
        
        st.markdown("---")
        st.info("✈️ Use this app to analyze airline tweet sentiments and discover topic clusters.")
        
        # Add some information about the app
        st.markdown("### About")
        st.markdown("This application uses machine learning to classify tweets about airlines into topic clusters and sentiment categories.")
        
        # Add a link to the dataset
        st.markdown("### Dataset")
        st.markdown("The dataset contains tweets about major US airlines from February 2015.")
    
    # Show the selected page
    if page == "Topic Clustering":
        show_topic_clustering()
    elif page == "Dataset Explorer":
        show_dataset_explorer()
    elif page == "Sentiment Analysis":
        show_sentiment_analysis()

if __name__ == "__main__":
    main()