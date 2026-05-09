# 4. Sports Betting Odds Model

### Features

* Poisson football model
* Predicts match probabilities
* Computes fair odds


import numpy as np
from scipy.stats import poisson
import pandas as pd

# ----------------------------
# TEAM STRENGTHS
# ----------------------------

home_attack = 1.8
home_defense = 1.0

away_attack = 1.2
away_defense = 1.4

league_avg_goals = 1.5

# ----------------------------
# EXPECTED GOALS
# ----------------------------

home_xg = (
    home_attack
    * away_defense
    * league_avg_goals
)

away_xg = (
    away_attack
    * home_defense
    * league_avg_goals
)

print(f"Home Expected Goals: {home_xg:.2f}")
print(f"Away Expected Goals: {away_xg:.2f}")

# ----------------------------
# SCORE PROBABILITIES
# ----------------------------

max_goals = 6

matrix = np.zeros((max_goals, max_goals))

for home_goals in range(max_goals):
    for away_goals in range(max_goals):

        p_home = poisson.pmf(home_goals, home_xg)
        p_away = poisson.pmf(away_goals, away_xg)

        matrix[home_goals, away_goals] = p_home * p_away

# ----------------------------
# MATCH OUTCOME PROBABILITIES
# ----------------------------

home_win = np.sum(np.tril(matrix, -1))
draw = np.sum(np.diag(matrix))
away_win = np.sum(np.triu(matrix, 1))

print("\nProbabilities")
print(f"Home Win: {home_win:.3f}")
print(f"Draw: {draw:.3f}")
print(f"Away Win: {away_win:.3f}")

# ----------------------------
# FAIR ODDS
# ----------------------------

print("\nFair Odds")
print(f"Home: {1/home_win:.2f}")
print(f"Draw: {1/draw:.2f}")
print(f"Away: {1/away_win:.2f}")

# ----------------------------
# SCORE MATRIX
# ----------------------------

score_df = pd.DataFrame(matrix)
print("\nScore Probability Matrix")
print(score_df)

