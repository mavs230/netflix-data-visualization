import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- Global Constants (from previous question) ---
FILE_PATH = "C:\\Users\\mavs2\\Downloads\\python\\netflix_titles.csv"
ALLOWED_COUNTRIES = [
    "United States", "United Kingdom", "South Korea",
    "Japan", "China", "Other"
]
TARGET_GENRES = [
    "Drama", "Comedy", "Horror", "Action & Adventure",
    "Thriller", "Sci-Fi & Fantasy", "Children & Family"
]

# --- Helper Functions (from previous question) ---

def clean_country_column(country_series):
    """
    Cleans the 'Country' column based on specified rules.
    If an entry contains multiple countries, it checks for allowed countries.
    If no allowed country is found or it's not a single allowed country, it defaults to 'Other'.
    """
    cleaned_countries = []
    for entry in country_series:
        if pd.isna(entry):
            cleaned_countries.append(np.nan)
            continue

        countries_in_entry = [c.strip() for c in str(entry).split(',')]
        found_allowed = False
        final_country = ""

        for allowed in ALLOWED_COUNTRIES[:-1]:
            if allowed in countries_in_entry:
                final_country = allowed
                found_allowed = True
                break
            if any(allowed in c for c in countries_in_entry):
                final_country = allowed
                found_allowed = True
                break

        if found_allowed:
            cleaned_countries.append(final_country)
        else:
            cleaned_countries.append("Other")
    return pd.Series(cleaned_countries, index=country_series.index)

# --- Main Data Wrangling (re-run to get the cleaned DataFrame) ---
def get_cleaned_dataframe():
    """
    Loads and cleans the Netflix dataset as per Question 2's requirements.
    Returns the cleaned DataFrame.
    """
    try:
        df = pd.read_csv(FILE_PATH, sep=';', quotechar='"', on_bad_lines='skip')
    except FileNotFoundError:
        print(f"❌ Error: The file '{FILE_PATH}' was not found. Please ensure the path is correct and the file exists.")
        return None
    except Exception as e:
        print(f"❌ An unexpected error occurred while loading the dataset: {e}")
        return None

    # Rename columns
    original_columns = df.columns.tolist()
    new_columns = []
    for col in original_columns:
        new_col = ' '.join([word.capitalize() for word in col.split('_')])
        new_columns.append(new_col)
    df.columns = new_columns

    # Set 'Show Id' as index
    if 'Show Id' in df.columns:
        df.set_index('Show Id', inplace=True)

    # Remove rows with empty values
    df.dropna(inplace=True)

    # Clean 'Country' column
    if 'Country' in df.columns:
        df['Country'] = clean_country_column(df['Country'])

    # Convert 'Date Added' and 'Release Year'
    if 'Date Added' in df.columns:
        df['Date Added'] = df['Date Added'].str.strip()
        df['Date Added'] = pd.to_datetime(df['Date Added'], format="%B %d, %Y", errors='coerce')
        df.dropna(subset=['Date Added'], inplace=True) # Drop rows where Date Added could not be parsed

    if 'Release Year' in df.columns:
        df['Release Year'] = pd.to_numeric(df['Release Year'], errors='coerce').astype(int)
        df.dropna(subset=['Release Year'], inplace=True) # Drop rows where Release Year could not be parsed


    # --- Additional processing for Q3 needs, extracting duration as integer ---
    # Create movies_df and tv_shows_df for specific duration parsing
    movies_df_q3 = df[df['Type'] == 'Movie'].copy()
    tv_shows_df_q3 = df[df['Type'] == 'TV Show'].copy()

    if 'Duration' in movies_df_q3.columns:
        movies_df_q3['Duration (minutes)'] = movies_df_q3['Duration'].str.extract('(\d+)').astype(int)
    else:
        movies_df_q3['Duration (minutes)'] = np.nan # In case 'Duration' is missing

    if 'Duration' in tv_shows_df_q3.columns:
        tv_shows_df_q3['Duration (seasons)'] = tv_shows_df_q3['Duration'].str.extract('(\d+)').astype(int)
    else:
        tv_shows_df_q3['Duration (seasons)'] = np.nan # In case 'Duration' is missing

    # Drop original 'Duration' column to avoid confusion and drop NaNs introduced by duration parsing
    movies_df_q3.dropna(subset=['Duration (minutes)'], inplace=True)
    tv_shows_df_q3.dropna(subset=['Duration (seasons)'], inplace=True)

    # For Q3.3, we need the main df to have these parsed durations, or work with the split dfs
    # It's cleaner to work with the split DFs here to keep the duration types separate
    return df, movies_df_q3, tv_shows_df_q3

# --- Data Visualization for Question 3 ---
if __name__ == "__main__":
    print("🚀 Starting Netflix Data Visualization Project! 📊\n")

    # Get the cleaned DataFrames
    main_df, movies_df, tv_shows_df = get_cleaned_dataframe()

    if main_df is None:
        print("Data loading and cleaning failed. Cannot proceed with visualization.")
        exit()

    # Set style for plots
    sns.set_style("whitegrid")
    plt.style.use('seaborn-v0_8-darkgrid') # Modern seaborn style

    # Ensure consistent figure size for better readability
    plt.rcParams['figure.figsize'] = (12, 7)
    plt.rcParams['figure.dpi'] = 100 # Higher DPI for better quality images

    # --- 3.1 List the 10 longest-running TV shows. ---
    print("\n## 3.1 Top 10 Longest-Running TV Shows ##")
    if 'Duration (seasons)' in tv_shows_df.columns and not tv_shows_df.empty:
        longest_tv_shows = tv_shows_df.sort_values(by='Duration (seasons)', ascending=False).head(10)

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Duration (seasons)', y='Title', data=longest_tv_shows, palette='viridis')
        plt.title('Top 10 Longest-Running TV Shows by Seasons', fontsize=16)
        plt.xlabel('Number of Seasons', fontsize=12)
        plt.ylabel('TV Show Title', fontsize=12)
        plt.tight_layout()
        plt.show()

        print("\nFindings: This bar chart clearly highlights the TV shows with the most seasons, "
              "making it easy to identify the longest-running series on the platform. "
              "It visually represents the scale of commitment for viewers.")
    else:
        print(" 'Duration (seasons)' column not found or TV shows DataFrame is empty. Skipping this visualization.")
    print("\n" + "="*80 + "\n")

    # --- 3.2 List the 10 longest-running movies. ---
    print("\n## 3.2 Top 10 Longest-Running Movies ##")
    if 'Duration (minutes)' in movies_df.columns and not movies_df.empty:
        longest_movies = movies_df.sort_values(by='Duration (minutes)', ascending=False).head(10)

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Duration (minutes)', y='Title', data=longest_movies, palette='magma')
        plt.title('Top 10 Longest-Running Movies by Minutes', fontsize=16)
        plt.xlabel('Duration (minutes)', fontsize=12)
        plt.ylabel('Movie Title', fontsize=12)
        plt.tight_layout()
        plt.show()

        print("\nFindings: Similar to TV shows, this bar chart quickly identifies movies with the longest runtimes. "
              "It's useful for understanding the distribution of movie lengths and pinpointing cinematic epics.")
    else:
        print(" 'Duration (minutes)' column not found or movies DataFrame is empty. Skipping this visualization.")
    print("\n" + "="*80 + "\n")

    # --- 3.3 How are total movie durations and TV show seasons distributed by region?
    # What does this suggest about regional preferences for movies vs. TV shows? ---
    print("\n## 3.3 Total Movie Durations and TV Show Seasons by Region ##")
    if 'Country' in main_df.columns and 'Duration (minutes)' in movies_df.columns and 'Duration (seasons)' in tv_shows_df.columns:
        # Aggregate total movie duration by country
        country_movie_duration = movies_df.groupby('Country')['Duration (minutes)'].sum().reset_index()
        country_movie_duration.rename(columns={'Duration (minutes)': 'Total Duration (minutes)'}, inplace=True)

        # Aggregate total TV show seasons by country
        country_tv_seasons = tv_shows_df.groupby('Country')['Duration (seasons)'].sum().reset_index()
        country_tv_seasons.rename(columns={'Duration (seasons)': 'Total Seasons'}, inplace=True)

        # Merge for combined plot (optional, or plot separately as below)

        # Plot 1: Total Movie Duration by Country (using a bar chart)
        plt.figure(figsize=(12, 7))
        sns.barplot(x='Country', y='Total Duration (minutes)', data=country_movie_duration.sort_values(by='Total Duration (minutes)', ascending=False), palette='rocket')
        plt.title('Total Movie Duration by Country', fontsize=16)
        plt.xlabel('Country', fontsize=12)
        plt.ylabel('Total Duration (minutes)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

        # Plot 2: Total TV Show Seasons by Country (using a bar chart)
        plt.figure(figsize=(12, 7))
        sns.barplot(x='Country', y='Total Seasons', data=country_tv_seasons.sort_values(by='Total Seasons', ascending=False), palette='crest')
        plt.title('Total TV Show Seasons by Country', fontsize=16)
        plt.xlabel('Country', fontsize=12)
        plt.ylabel('Total Seasons', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

        print("\nFindings: These two bar charts show the aggregated watch time (minutes for movies, seasons for TV shows) "
              "originating from different countries. By comparing them, we can infer regional preferences. "
              "For example, if 'United States' has a much higher 'Total Duration (minutes)' but a relatively lower 'Total Seasons' "
              "compared to 'South Korea', it might suggest a preference for movies in the US and TV shows in South Korea (hypothetical example). "
              "The choice of **Bar Charts** here is excellent for comparing categorical data (countries) against a quantitative value (total duration/seasons).")
    else:
        print(" Required columns ('Country', 'Duration (minutes)', 'Duration (seasons)') not found. Skipping this visualization.")
    print("\n" + "="*80 + "\n")


    # --- 3.4 Show the distribution of movies and TV shows among directors. ---
    print("\n## 3.4 Distribution of Movies and TV Shows Among Directors ##")
    if 'Director' in main_df.columns:
        # Get top N directors for better visualization
        top_directors = main_df['Director'].value_counts().head(10).index.tolist()
        df_top_directors = main_df[main_df['Director'].isin(top_directors)].copy()

        # Count movies and TV shows per top director
        director_content_counts = df_top_directors.groupby(['Director', 'Type']).size().unstack(fill_value=0)

        plt.figure(figsize=(12, 8))
        director_content_counts.plot(kind='bar', stacked=True, colormap='Accent', ax=plt.gca()) # Plot on current axes
        plt.title('Distribution of Content (Movies vs. TV Shows) for Top Directors', fontsize=16)
        plt.xlabel('Director', fontsize=12)
        plt.ylabel('Number of Titles', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Content Type')
        plt.tight_layout()
        plt.show()

        print("\nFindings: This **Stacked Bar Chart** is ideal for visualizing the contribution of individual directors "
              "across different content types (movies and TV shows). It allows us to see not only who the most prolific directors are, "
              "but also their specialty – do they primarily direct movies, TV shows, or a balanced mix?")
    else:
        print(" 'Director' column not found. Skipping this visualization.")
    print("\n" + "="*80 + "\n")

    # --- 3.5 How are movies and TV shows distributed by region? What conclusions can you draw? ---
    print("\n## 3.5 Distribution of Movies and TV Shows by Region ##")
    if 'Country' in main_df.columns and 'Type' in main_df.columns:
        # Count content types per country
        country_type_counts = main_df.groupby(['Country', 'Type']).size().unstack(fill_value=0)

        # Select top N countries for better readability in the plot
        # Sum both movie and TV show counts to get overall top countries
        top_countries = country_type_counts.sum(axis=1).sort_values(ascending=False).head(10).index.tolist()
        country_type_counts_top = country_type_counts.loc[top_countries]

        plt.figure(figsize=(14, 8))
        # Use a stacked bar chart here to show the breakdown within each country
        country_type_counts_top.plot(kind='bar', stacked=True, colormap='Paired', ax=plt.gca()) # Plot on current axes
        plt.title('Distribution of Movies and TV Shows by Top 10 Countries', fontsize=16)
        plt.xlabel('Country', fontsize=12)
        plt.ylabel('Number of Titles', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Content Type')
        plt.tight_layout()
        plt.show()

        print("\nFindings: This **Stacked Bar Chart** illustrates which countries are producing the most content, "
              "and what kind of content they are focusing on (movies vs. TV shows). "
              "It helps identify regional hubs for different types of productions. For instance, "
              "one country might produce significantly more movies, while another might specialize in TV shows. "
              "This can reveal cultural preferences or industry strengths in different regions.")
    else:
        print(" 'Country' or 'Type' columns not found. Skipping this visualization.")
    print("\n🎉 Netflix Data Visualization Project Completed! Hope you enjoyed the visual insights! �")