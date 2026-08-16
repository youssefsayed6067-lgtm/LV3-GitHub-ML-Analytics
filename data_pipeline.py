"""
GitHub Machine Learning Repositories Analytics Pipeline
Data Science Level 3 - Project 2
"""

import requests
import json
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# Task 1: Build Data Collection Pipeline
# ==========================================

def collect_github_data(url: str) -> pd.DataFrame:
    """
    Step 1 & 2: Fetch repository data from GitHub Search API
    and convert the JSON response into a Pandas DataFrame.
    """
    print("Fetching data from GitHub API...")
    headers = {"User-Agent": "DataScience-Project-Client/1.0"}
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        raise Exception(f"Failed to fetch data: HTTP {response.status_code} - {response.text}")
    
    data = response.json()
    items = data.get("items", [])
    df = pd.DataFrame(items)
    print(f"Successfully retrieved {len(df)} repositories.")
    return df


def clean_and_prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Steps 3 to 7: Select columns, extract nested values,
    handle missing/duplicate data, convert datetimes, and rename columns.
    """
    # Step 3: Select required columns
    required_columns = [
        "name", "owner", "language", "stargazers_count",
        "forks_count", "watchers_count", "open_issues_count",
        "created_at", "updated_at", "license"
    ]
    df_selected = df[required_columns].copy()
    
    # Step 4: Extract required nested values
    df_selected["owner"] = df_selected["owner"].apply(
        lambda x: x.get("login") if isinstance(x, dict) else (x if pd.notna(x) else "Unknown")
    )
    df_selected["license"] = df_selected["license"].apply(
        lambda x: x.get("name") if isinstance(x, dict) else ("No License" if pd.isna(x) else str(x))
    )
    
    # Step 5: Handle missing values
    df_selected["language"] = df_selected["language"].fillna("Unknown")
    df_selected["license"] = df_selected["license"].fillna("No License")
    
    # Step 6: Handle duplicate records
    initial_count = len(df_selected)
    df_cleaned = df_selected.drop_duplicates(subset=["name", "owner"]).copy()
    dropped_count = initial_count - len(df_cleaned)
    if dropped_count > 0:
        print(f"Removed {dropped_count} duplicate records.")
    else:
        print("No duplicate records found.")
    
    # Step 7: Date conversion and column renaming
    df_cleaned["created_at"] = pd.to_datetime(df_cleaned["created_at"])
    df_cleaned["updated_at"] = pd.to_datetime(df_cleaned["updated_at"])
    
    rename_mapping = {
        "stargazers_count": "stars",
        "forks_count": "forks",
        "watchers_count": "watchers",
        "open_issues_count": "open_issues",
        "created_at": "created_date",
        "updated_at": "updated_date"
    }
    df_prepared = df_cleaned.rename(columns=rename_mapping)
    
    return df_prepared


def save_and_verify_csv(df: pd.DataFrame, filename: str = "github_projects.csv") -> pd.DataFrame:
    """
    Step 8: Save DataFrame to CSV and verify by reloading.
    """
    df.to_csv(filename, index=False)
    print(f"Cleaned dataset saved to '{filename}'.")
    
    # Verification
    df_reloaded = pd.read_csv(filename)
    print(f"Verification successful: Loaded {len(df_reloaded)} rows and {len(df_reloaded.columns)} columns.")
    return df_reloaded


# ==========================================
# Task 2: Store and Analyze the Data
# ==========================================

def store_in_sqlite(df: pd.DataFrame, db_name: str = "github_projects.db") -> sqlite3.Connection:
    """
    Step 1: Store prepared dataset in SQLite database table 'Repositories'.
    """
    conn = sqlite3.connect(db_name)
    # Convert dates to string format for standard SQLite storage
    df_to_save = df.copy()
    df_to_save["created_date"] = df_to_save["created_date"].astype(str)
    df_to_save["updated_date"] = df_to_save["updated_date"].astype(str)
    
    df_to_save.to_sql("Repositories", conn, if_exists="replace", index=False)
    print(f"Database '{db_name}' initialized and table 'Repositories' created successfully.")
    return conn


def run_sql_queries(conn: sqlite3.Connection):
    """
    Steps 2 to 6: Run required SQL queries.
    """
    print("\n" + "="*50)
    print("SQL ANALYSIS RESULTS")
    print("="*50)
    
    # Step 2: Filtering & Searching
    print("\n--- Step 2.1: Repositories with more than 10,000 stars ---")
    query_stars = """
    SELECT name, owner, language, stars, forks
    FROM Repositories
    WHERE stars > 10000
    ORDER BY stars DESC;
    """
    res_stars = pd.read_sql_query(query_stars, conn)
    print(f"Found {len(res_stars)} repositories with > 10,000 stars. Top 5:")
    print(res_stars.head(5).to_string(index=False))
    
    print("\n--- Step 2.2: Repositories containing the word 'Machine' in name ---")
    query_machine = """
    SELECT name, owner, language, stars
    FROM Repositories
    WHERE name LIKE '%Machine%'
    ORDER BY stars DESC;
    """
    res_machine = pd.read_sql_query(query_machine, conn)
    print(f"Found {len(res_machine)} repositories matching 'Machine':")
    print(res_machine.to_string(index=False))
    
    # Step 3: Logical Operators (AND, OR, NOT)
    print("\n--- Step 3.1: Logical AND (Python repositories with stars > 20000) ---")
    query_and = """
    SELECT name, owner, language, stars, open_issues
    FROM Repositories
    WHERE language = 'Python' AND stars > 20000
    ORDER BY stars DESC;
    """
    res_and = pd.read_sql_query(query_and, conn)
    print(f"Found {len(res_and)} repositories:")
    print(res_and.head(5).to_string(index=False))
    
    print("\n--- Step 3.2: Logical OR & NOT ((C++ or Python) AND NOT stars < 15000) ---")
    query_or_not = """
    SELECT name, owner, language, stars, license
    FROM Repositories
    WHERE (language = 'C++' OR language = 'Python')
      AND NOT stars < 15000
    ORDER BY stars DESC;
    """
    res_or_not = pd.read_sql_query(query_or_not, conn)
    print(f"Found {len(res_or_not)} repositories:")
    print(res_or_not.head(5).to_string(index=False))
    
    # Step 4: Sorting & Limiting (Top 10)
    print("\n--- Step 4: Top 10 Most Starred Repositories ---")
    query_top10 = """
    SELECT name, owner, language, stars, forks
    FROM Repositories
    ORDER BY stars DESC
    LIMIT 10;
    """
    res_top10 = pd.read_sql_query(query_top10, conn)
    print(res_top10.to_string(index=False))
    
    # Step 5: Aggregate Functions (COUNT & AVG)
    print("\n--- Step 5: Summary Statistics (Aggregate Functions) ---")
    query_agg = """
    SELECT 
        COUNT(*) AS total_repositories,
        ROUND(AVG(stars), 2) AS average_stars,
        MAX(stars) AS max_stars,
        MIN(stars) AS min_stars,
        ROUND(AVG(forks), 2) AS average_forks
    FROM Repositories;
    """
    res_agg = pd.read_sql_query(query_agg, conn)
    print(res_agg.to_string(index=False))
    
    # Step 6: Grouping Analysis (GROUP BY language, HAVING COUNT(*) > 5)
    print("\n--- Step 6: Repositories Grouped by Language (Count > 5) ---")
    query_group = """
    SELECT 
        language,
        COUNT(*) AS repository_count,
        ROUND(AVG(stars), 2) AS average_stars,
        SUM(stars) AS total_stars
    FROM Repositories
    GROUP BY language
    HAVING COUNT(*) > 5
    ORDER BY repository_count DESC;
    """
    res_group = pd.read_sql_query(query_group, conn)
    print(res_group.to_string(index=False))
    
    return res_top10, res_group


def create_visualizations(conn: sqlite3.Connection):
    """
    Step 7: Create visualizations using Matplotlib.
    - Chart 1: Top 10 Most Starred Repositories (Horizontal Bar Chart)
    - Chart 2: Repository Creation Trends Over Time (Yearly Trend Line Chart)
    - Chart 3: Programming Language Distribution (Bar Chart)
    """
    print("\nGenerating visualizations with Matplotlib...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # Chart 1: Top 10 Repositories
    top10_df = pd.read_sql_query("""
        SELECT name, stars 
        FROM Repositories 
        ORDER BY stars DESC 
        LIMIT 10;
    """, conn)
    
    top10_df = top10_df.iloc[::-1]
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(top10_df["name"], top10_df["stars"], color="#2b5c8f", edgecolor="#1a365d")
    plt.title("Top 10 Most Starred Machine Learning Repositories on GitHub", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Number of Stars", fontsize=12, labelpad=10)
    plt.ylabel("Repository Name", fontsize=12)
    plt.xlim(0, top10_df["stars"].max() * 1.15)
    
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 2000, bar.get_y() + bar.get_height() / 2, f"{int(width):,}", 
                 va="center", ha="left", fontsize=10, color="#1e293b", fontweight="medium")
    
    plt.tight_layout()
    plt.savefig("top_10_repositories.png", dpi=300)
    plt.close()
    print("Saved: top_10_repositories.png")
    
    # Chart 2: Repository Creation Trends Over Time
    trend_df = pd.read_sql_query("""
        SELECT strftime('%Y', created_date) AS creation_year, COUNT(*) AS repo_count
        FROM Repositories
        GROUP BY creation_year
        ORDER BY creation_year ASC;
    """, conn)
    
    plt.figure(figsize=(10, 5))
    plt.plot(trend_df["creation_year"], trend_df["repo_count"], marker="o", color="#059669", 
             linewidth=2.5, markersize=8, markerfacecolor="#10b981", markeredgecolor="#047857")
    plt.title("Machine Learning Repository Creation Trends Over Time", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Year of Creation", fontsize=12, labelpad=10)
    plt.ylabel("Number of Repositories Created", fontsize=12, labelpad=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    
    for i, row in trend_df.iterrows():
        plt.text(row["creation_year"], row["repo_count"] + 0.5, str(row["repo_count"]),
                 ha="center", va="bottom", fontsize=10, fontweight="bold", color="#065f46")
                 
    plt.ylim(0, trend_df["repo_count"].max() + 3)
    plt.tight_layout()
    plt.savefig("repository_creation_trend.png", dpi=300)
    plt.close()
    print("Saved: repository_creation_trend.png")
    
    # Chart 3 (Bonus): Programming Language Distribution
    lang_df = pd.read_sql_query("""
        SELECT language, COUNT(*) AS count
        FROM Repositories
        GROUP BY language
        ORDER BY count DESC;
    """, conn)
    
    plt.figure(figsize=(10, 5))
    bars = plt.bar(lang_df["language"], lang_df["count"], color="#d97706", edgecolor="#b45309")
    plt.title("Distribution of Programming Languages in Top ML Repositories", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Programming Language", fontsize=12, labelpad=10)
    plt.ylabel("Number of Repositories", fontsize=12, labelpad=10)
    plt.xticks(rotation=35, ha="right")
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.8, str(int(height)),
                 ha="center", va="bottom", fontsize=10, fontweight="bold", color="#78350f")
                 
    plt.ylim(0, lang_df["count"].max() + 8)
    plt.tight_layout()
    plt.savefig("language_distribution.png", dpi=300)
    plt.close()
    print("Saved: language_distribution.png")


def main():
    api_url = "https://api.github.com/search/repositories?q=machine+learning&sort=stars&order=desc&per_page=100"
    
    # Task 1: Data Collection & Preparation
    raw_df = collect_github_data(api_url)
    prepared_df = clean_and_prepare_dataset(raw_df)
    saved_df = save_and_verify_csv(prepared_df, "github_projects.csv")
    
    # Task 2: SQLite Storage & SQL Analysis
    conn = store_in_sqlite(saved_df, "github_projects.db")
    run_sql_queries(conn)
    create_visualizations(conn)
    conn.close()
    print("\nAll pipeline tasks executed successfully!")


if __name__ == "__main__":
    main()
