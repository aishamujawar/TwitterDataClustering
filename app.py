# ===============================================
# Streamlit App for Tweet Classification
# ===============================================
import streamlit as st
import pickle
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon')

# Load saved models
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
kmeans = pickle.load(open("kmeans_model.pkl", "rb"))
cluster_labels = pickle.load(open("cluster_labels.pkl", "rb"))

# Sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Text cleaning function (same as training)
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.lower()

# ===============================================
# Page Configuration
# ===============================================
st.set_page_config(
    page_title="Twitter Airline Sentiment Analysis",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================================
# Custom CSS for styling
# ===============================================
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
    </style>
""", unsafe_allow_html=True)

# ===============================================
# Sidebar
# ===============================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/733/733579.png", width=100)
    st.title("Navigation")
    st.markdown("---")
    st.info("✈️ Use this app to analyze airline tweet sentiments and discover topic clusters.")
    
    # Add some information about the app
    st.markdown("### About")
    st.markdown("This application uses machine learning to classify tweets about airlines into topic clusters and sentiment categories.")
    
    # Add a link to the dataset
    st.markdown("### Dataset")
    st.markdown("The dataset contains tweets about major US airlines from February 2015.")

# ===============================================
# Main Content
# ===============================================
st.markdown('<h1 class="main-header">✈️ Twitter Airline Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("Analyze tweet sentiment and discover topic clusters in airline-related tweets.")

# Create tabs
tab1, tab2, tab3 = st.tabs(["🔍 Tweet Analysis", "📊 Dataset Explorer", "📈 Visualizations"])

# ===============================================
# Tab 1: Tweet Analysis
# ===============================================
with tab1:
    st.markdown('<h2 class="sub-header">Analyze Your Tweet</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area(
            "Write your airline-related tweet here:",
            height=150,
            placeholder="e.g., 'Just had an amazing flight with @Delta! Great service and on-time departure.'"
        )
        
        if st.button("✈️ Analyze Tweet", type="primary", use_container_width=True):
            if user_input.strip() == "":
                st.warning("Please enter a tweet.")
            else:
                # Clean + vectorize
                cleaned = clean_text(user_input)
                vectorized = tfidf.transform([cleaned])
                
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
                    st.write(f"Positive Score: {sentiment_scores['pos']:.3f}")
                    st.write(f"Negative Score: {sentiment_scores['neg']:.3f}")
                    st.write(f"Neutral Score: {sentiment_scores['neu']:.3f}")
    
    with col2:
        st.markdown("### Example Tweets")
        st.info('"Loving the new in-flight entertainment system on @AmericanAir! ✈️ #travel"')
        st.info('"My flight with @United was delayed by 3 hours. So frustrating! 😠"')
        st.info('"The service on @JetBlue is always reliable. No complaints here."')

# ===============================================
# Tab 2: Dataset Explorer
# ===============================================
with tab2:
    st.markdown('<h2 class="sub-header">Explore the Tweet Dataset</h2>', unsafe_allow_html=True)
    
    try:
        # Load dataset
        df = pd.read_csv("Tweets.csv")
        
        # Show dataset metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Tweets", len(df))
            
        with col2:
            st.metric("Airlines", df['airline'].nunique())
            
        with col3:
            positive_tweets = len(df[df['airline_sentiment'] == 'positive'])
            st.metric("Positive Tweets", positive_tweets)
            
        with col4:
            negative_tweets = len(df[df['airline_sentiment'] == 'negative'])
            st.metric("Negative Tweets", negative_tweets)
        
        # Display column information
        with st.expander("Dataset Information"):
            st.write(f"**Columns:** {list(df.columns)}")
            st.write(f"**Shape:** {df.shape}")
            st.write(f"**Airlines:** {', '.join(df['airline'].unique())}")
        
        # Filters
        st.markdown("### Filter Dataset")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'airline' in df.columns:
                airlines = st.multiselect(
                    "Filter by Airline:",
                    options=df['airline'].unique(),
                    default=df['airline'].unique()[:3] if len(df['airline'].unique()) > 3 else df['airline'].unique()
                )
        
        with col2:
            if 'airline_sentiment' in df.columns:
                sentiments = st.multiselect(
                    "Filter by Sentiment:",
                    options=df['airline_sentiment'].unique(),
                    default=df['airline_sentiment'].unique()
                )
        
        # Apply filters
        filtered_df = df.copy()
        if 'airline' in df.columns and airlines:
            filtered_df = filtered_df[filtered_df['airline'].isin(airlines)]
        if 'airline_sentiment' in df.columns and sentiments:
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
            if st.button("Show More Rows", use_container_width=True):
                st.session_state.rows_to_show += 100
                st.rerun()
        else:
            st.success("All rows are displayed.")
        
        # Reset view button
        if st.session_state.rows_to_show > 20:
            if st.button("Reset View", use_container_width=True):
                st.session_state.rows_to_show = 20
                st.rerun()
        
        # Download option
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Filtered Data as CSV",
            data=csv,
            file_name="filtered_tweets.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        st.info("Please make sure the dataset file 'Tweets.csv' is in the correct directory.")

# ===============================================
# Tab 3: Visualizations
# ===============================================
with tab3:
    st.markdown('<h2 class="sub-header">Data Visualizations</h2>', unsafe_allow_html=True)
    
    try:
        df = pd.read_csv("Tweets.csv")
        
        # Sample charts based on the dataset
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Sentiment Distribution")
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
            st.markdown("### Tweets by Airline")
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
            st.markdown("### Sentiment by Airline")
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
            st.markdown("### Topic Clusters")
            # Sample data - replace with your actual cluster data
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
            
    except Exception as e:
        st.error(f"Error processing dataset: {str(e)}")

# ===============================================
# Footer
# ===============================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #657786;'>"
    "Twitter Airline Sentiment Analysis Dashboard | Created with Streamlit</div>",
    unsafe_allow_html=True
)