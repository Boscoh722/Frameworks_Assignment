import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import nltk
from nltk.corpus import stopwords

# Download NLTK stopwords once
try:
    nltk.download('stopwords', quiet=True)
except Exception as e:
    st.error(f"Failed to download NLTK stopwords: {str(e)}")
stop_words = set(stopwords.words('english'))

# Set page configuration
st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")

# Title and description
st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

# Load data with error handling
try:
    df = pd.read_csv('cleaned_metadata.csv', nrows=10000)  # Limit rows for performance
    st.success("Data loaded successfully")
except FileNotFoundError:
    st.error("Error: 'cleaned_metadata.csv' not found in the current directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading data: {str(e)}")
    st.stop()

# Check if DataFrame is empty
if df.empty:
    st.error("Error: Loaded DataFrame is empty.")
    st.stop()

# Interactive widgets
st.sidebar.header("Filter Options")
year_range = st.sidebar.slider(
    "Select Publication Year Range",
    int(df['year'].min()),
    int(df['year'].max()),
    (2019, 2023)
)
journal_options = ['All'] + df['journal'].dropna().unique().tolist()
selected_journal = st.sidebar.selectbox("Select Journal", journal_options)

# Filter data
filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
if selected_journal != 'All':
    filtered_df = filtered_df[filtered_df['journal'] == selected_journal]

# Display sample data
st.subheader("Sample Data")
if not filtered_df.empty:
    st.dataframe(filtered_df[['title', 'journal', 'year', 'abstract']].head(10))
else:
    st.warning("No data available for the selected filters.")

# Visualizations
# 1. Publications by Year
st.subheader("Publications by Year")
year_counts = filtered_df['year'].value_counts().sort_index()
if not year_counts.empty:
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar(year_counts.index, year_counts.values, color='#1f77b4')
    ax1.set_title('Number of Publications per Year')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Count')
    plt.tight_layout()
    st.pyplot(fig1)
else:
    st.warning("No publication data available for the selected years.")

# 2. Top Journals
st.subheader("Top Journals")
top_journals = filtered_df['journal'].value_counts().head(10)
if not top_journals.empty:
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    top_journals.plot(kind='bar', ax=ax2, color='#ff7f0e')
    ax2.set_title('Top 10 Journals by Number of Publications')
    ax2.set_xlabel('Journal')
    ax2.set_ylabel('Count')
    ax2.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    st.pyplot(fig2)
else:
    st.warning("No journal data available for the selected filters.")

# 3. Word Cloud of Titles
st.subheader("Word Cloud of Titles")
if not filtered_df['title'].dropna().empty:
    all_titles = ' '.join(filtered_df['title'].dropna().astype(str).str.lower())
    words = [word for word in all_titles.split() if word not in stop_words and len(word) > 3]
    if words:
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(' '.join(words))
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        ax3.imshow(wordcloud, interpolation='bilinear')
        ax3.axis('off')
        st.pyplot(fig3)
    else:
        st.warning("No words available for word cloud after filtering.")
else:
    st.warning("No title data available for the selected filters.")