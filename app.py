import pandas as pd

# Load the CSV file into a DataFrame
df = pd.read_csv('metadata.csv')  
print(df.head()) 
print(df.columns)

print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(df.dtypes)
print(df.isnull().sum())
print(df.describe(include='all'))

missing_percent= df.isnull().mean() * 100
print(missing_percent[missing_percent > 0])
essential_columns = ['title', 'publish_time']
df_cleaned = df.dropna(subset=essential_columns)
df_cleaned['abstract'] = df_cleaned['journal'].fillna('Unknown')
df_cleaned['journal'] = df_cleaned['journal'].fillna('Unknown')
cols_to_drop = ['microsoft_id']
df_cleaned = df_cleaned.drop(columns=cols_to_drop, errors='ignore')

df_cleaned['publish_time'] = pd.to_datetime(df_cleaned['publish_time'], errors='coerce')
df_cleaned = df_cleaned.dropna(subset=['publish_time'])
df_cleaned['year']=df_cleaned['publish_time'].dt.year
df_cleaned ['abstract_word'] = df_cleaned['abstract'].apply(lambda x: len(str(x).split())if pd.notnull(x) else 0)
df_cleaned.to_csv("cleaned_metadata.csv", index=False)



from collections import Counter
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
year_counts = df_cleaned['year'].value_counts().sort_index()
print(year_counts)

top_journals = df_cleaned['journal'].value_counts().head(10)
print(top_journals)

all_titles = ' '.join(df_cleaned['title'].dropna().astype(str).str.lower())
words = [word for word in all_titles.split() if word not in stop_words and len(word) > 3]
word_freq = Counter(words).most_common(20)
print(word_freq)


import matplotlib.pyplot as plt
from wordcloud import WordCloud


# Publications over time
plt.figure(figsize=(10,6))
plt.bar(year_counts.index, year_counts.values)
plt.title('Number of Publications per Year')
plt.xlabel('Year')
plt.ylabel('Count')
plt.show()

# Top journals bar chart

plt.figure(figsize=(12,8))
top_journals.plot(kind='bar')
plt.title('Top 10 Journals by Number of Publications')
plt.xlabel('Journal')
plt.ylabel('Number of Papers')
plt.xticks(rotation=45, ha='right')
plt.show()

# Word Cloud of Titles
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(' '.join(words))
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of Paper Titles')
plt.show()

# Distribution by source
if 'source_x' in df_cleaned.columns:
    source_counts = df_cleaned['source_x'].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    source_counts.plot(kind='pie', autopct='%1.1f%%')
    plt.title('Distribution of Papers by Source')
    plt.show()

