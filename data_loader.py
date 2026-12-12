import re
import pandas as pd
import pandas_gbq

def load_and_clean_draft_data():
    uncleaned_draft_data = pd.read_csv("/content/nbaplayersdraft.csv")
    years_played_mask = uncleaned_draft_data["years_active"] >= 1
    average_minutes_mask = uncleaned_draft_data["average_minutes_played"] >= 5
    draft_year_top_mask = uncleaned_draft_data["year"] <= 2017
    draft_year_bottom_mask = uncleaned_draft_data["year"] >= 2013

    cleaned_draft_data = uncleaned_draft_data[
        years_played_mask &
        average_minutes_mask &
        draft_year_top_mask &
        draft_year_bottom_mask
    ].copy()
    cleaned_draft_data["college"] = cleaned_draft_data["college"].fillna("None")

    def normalize_name(name):
        if not isinstance(name, str):
            return ""
        name = name.lower()
        name = name.replace("*", "")
        name = re.sub(r"(?<=[a-z])\.", "", name)
        name = re.sub(r"\s+(jr\.?|sr\.?|iii|ii|iv)$", "", name)
        name = " ".join(name.split())
        return name

    cleaned_draft_data["player_clean"] = (
        cleaned_draft_data["player"].apply(normalize_name)
    )

    players_df = pd.read_csv("/content/Players.csv")
    players_df["player"] = (
        players_df["firstName"].fillna("") + " " +
        players_df["lastName"].fillna("")
    ).str.strip()
    players_df["player_clean"] = players_df["player"].apply(normalize_name)

    def determine_position(row):
        positions = []
        if row["guard"] == 1:
            positions.append("Guard")
        if row["forward"] == 1:
            positions.append("Forward")
        if row["center"] == 1:
            positions.append("Center")
        if len(positions) == 0:
            return "Unknown"
        elif len(positions) == 1:
            return positions[0]
        else:
            return "-".join(positions)

    players_df["position"] = players_df.apply(determine_position, axis=1)
    players_pos_df = players_df[["player_clean", "position"]].copy()
    players_pos_df["is_unknown"] = players_pos_df["position"] == "Unknown"
    players_pos_df = players_pos_df.sort_values("is_unknown")
    players_pos_df = (
        players_pos_df.drop_duplicates(subset=["player_clean"], keep="first")
    )
    players_pos_df = players_pos_df.drop(columns=["is_unknown"])

    cleaned_draft_data = pd.merge(
        cleaned_draft_data, players_pos_df, on="player_clean", how="left"
    )
    cleaned_draft_data["position"] = (
        cleaned_draft_data["position"].fillna("Unknown")
    )
    cleaned_draft_data = cleaned_draft_data.drop(columns=["player_clean"])
    return cleaned_draft_data

def fetch_college_statistics(player_names, project_id):
    query_advanced = f"""
    SELECT
      full_name AS player,
      COUNT(DISTINCT game_id) AS games_played,
      SUM(points) AS pts,
      SUM(rebounds) AS reb,
      SUM(assists) AS ast,
      SUM(steals) AS stl,
      SUM(blocks) AS blk,
      SUM(turnovers) AS tov,
      SUM(field_goals_att) AS fga,
      SUM(field_goals_made) AS fgm,
      SUM(free_throws_att) AS fta,
      SUM(free_throws_made) AS ftm,
      SUM(personal_fouls) AS pf
    FROM `bigquery-public-data.ncaa_basketball.mbb_players_games_sr`
    WHERE full_name IN UNNEST({player_names})
    GROUP BY player
    """
    return pandas_gbq.read_gbq(
        query_advanced, project_id=project_id, location="US"
    )

def fetch_conference_data(player_names, project_id):
    query_conference = f"""
    SELECT
      full_name AS player,
      conf_name AS college_conference
    FROM `bigquery-public-data.ncaa_basketball.mbb_players_games_sr`
    WHERE full_name IN UNNEST({player_names})
    GROUP BY player, college_conference
    """
    return pandas_gbq.read_gbq(
        query_conference, project_id=project_id, location="US"
    )
