import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def generate_visualizations(merged_metrics, merged_all):
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.scatterplot(
        data=merged_metrics,
        x="college_ppg",
        y="points_per_game",
        hue="position",
        palette="Set2",
        alpha=0.8,
        ax=axes[0]
    )
    axes[0].set_title("Points Per Game: College vs. NBA")
    axes[0].set_xlabel("College PPG")
    axes[0].set_ylabel("NBA PPG")

    sns.scatterplot(
        data=merged_metrics,
        x="college_rpg",
        y="average_total_rebounds",
        hue="position",
        palette="Set2",
        alpha=0.8,
        ax=axes[1]
    )
    axes[1].set_title("Rebounds Per Game: College vs. NBA")
    axes[1].set_xlabel("College RPG")
    axes[1].set_ylabel("NBA RPG")

    sns.scatterplot(
        data=merged_metrics,
        x="college_apg",
        y="average_assists",
        hue="position",
        palette="Set2",
        alpha=0.8,
        ax=axes[2]
    )
    axes[2].set_title("Assists Per Game: College vs. NBA")
    axes[2].set_xlabel("College APG")
    axes[2].set_ylabel("NBA APG")
    plt.tight_layout()
    plt.show()

    conf_counts = merged_all["college_conference"].value_counts().reset_index()
    conf_counts.columns = ["Conference", "Player Count"]
    top_10_conferences = conf_counts.head(10)["Conference"].tolist()

    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=conf_counts.head(10),
        x="Player Count",
        y="Conference",
        palette="viridis",
        hue="Conference",
        legend=False
    )
    plt.title("Top 10 College Conferences by Drafted Player (2013-2017)")
    plt.xlabel("Number of Players")
    plt.ylabel("Conference")
    plt.tight_layout()
    plt.show()
