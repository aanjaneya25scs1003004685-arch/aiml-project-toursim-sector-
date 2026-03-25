# Hybrid recommender: Content (TF-IDF) + Collaborative (SVD) + LinUCB (online) + MMR diversity
# Run in Google Colab / Jupyter

import numpy as np
import pandas as pd
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from numpy.linalg import inv
import math

# ---------- 1) Sample dataset (you can replace these lists with your CSV load) ----------
places = [
    "Taj Mahal", "Goa Beach", "Jaipur Fort", "Manali Hills",
    "Golden Temple", "Ladakh", "Ooty Lake", "Munnar",
    "Darjeeling", "Kashmir Valley", "Rishikesh River Rafting",
    "Agra Fort", "Hampi Temples", "Kerala Backwaters",
    "Andaman Islands", "Rajasthan Desert Safari",
    "Shimla", "Varanasi Ghats", "Amritsar Market",
    "Delhi Red Fort"
]

categories = [
    "history architecture culture",
    "beach water sports party",
    "history culture fort architecture",
    "mountains snow adventure",
    "religion culture temple peace",
    "mountains biking adventure snow",
    "lake nature greenery relax",
    "tea gardens nature relax hills",
    "hills tea nature trekking",
    "mountains snow lakes nature",
    "adventure water river sports",
    "history fort architecture",
    "history temples architecture ancient",
    "backwaters nature relax houseboat",
    "beach islands water sports",
    "desert adventure safari",
    "hills snow relax nature",
    "religion culture ghats temple",
    "market shopping street food",
    "history fort architecture"
]

cities = [
    "Agra", "Goa", "Jaipur", "Manali", "Amritsar", "Leh",
    "Ooty", "Munnar", "Darjeeling", "Kashmir", "Rishikesh",
    "Agra", "Hampi", "Kerala", "Port Blair", "Jaisalmer",
    "Shimla", "Varanasi", "Amritsar", "Delhi"
]

# random costs & ratings so code is self-contained
rng = np.random.RandomState(42)
costs = rng.randint(1500, 8000, size=len(places))
ratings = np.round(rng.uniform(3.0, 5.0, size=len(places)), 1)

df = pd.DataFrame({
    "place": places,
    "category": categories,
    "city": cities,
    "cost": costs,
    "rating": ratings
})

# ---------- 2) Content encoder (TF-IDF) ----------
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(df["category"])           # item-feature matrix (sparse)
item_features = X_tfidf.toarray()                      # (n_items, n_features)

# ---------- 3) Collaborative component (SVD on simulated user ratings) ----------
# simulate a small user-item rating matrix (10 users)
num_users = 12
num_items = len(df)
rng = np.random.RandomState(1)
sim_ratings = rng.randint(1, 6, size=(num_users, num_items)).astype(float)

# Optionally hide some entries to emulate sparse data (not required here)
# Compute mean-centred matrix, apply TruncatedSVD
user_means = np.nanmean(sim_ratings, axis=1, keepdims=True)
R_centered = sim_ratings - user_means
svd = TruncatedSVD(n_components=6, random_state=0)
user_latent = svd.fit_transform(R_centered)   # (num_users, k)
item_latent = svd.components_.T               # (num_items, k)

# function: collaborative score for a (user_id, item)
def collaborative_score(user_id, item_idx):
    # user vector: use latent (if user_id < num_users), else average user
    if user_id < user_latent.shape[0]:
        u = user_latent[user_id]
    else:
        u = user_latent.mean(axis=0)
    v = item_latent[item_idx]
    score = np.dot(u, v)
    return score

# ---------- 4) LinUCB contextual bandit for personalization ----------
# We will use item_features as context vectors (d dimension)
d = item_features.shape[1]    # TF-IDF dim
alpha = 1.0                   # exploration parameter

# One LinUCB model per user: store A (dxd) and b (dx1)
class LinUCBUserModel:
    def __init__(self, d, alpha=1.0):
        self.alpha = alpha
        self.A = np.eye(d)
        self.b = np.zeros((d, 1))
    def predict_ucb(self, x):  # x shape (d,1)
        A_inv = inv(self.A)
        theta = A_inv.dot(self.b)            # d x 1
        p = (theta.T.dot(x))[0,0] + self.alpha * math.sqrt((x.T.dot(A_inv).dot(x))[0,0])
        return p
    def update(self, x, reward):
        # reward is scalar (e.g., 1 if user clicked/liked else 0)
        self.A += x.dot(x.T)
        self.b += reward * x

# create a dictionary of user models, keyed by user_id (we will simulate a single new user later)
user_models = {}

# helper to get or create model
def get_user_model(user_id):
    if user_id not in user_models:
        user_models[user_id] = LinUCBUserModel(d=d, alpha=alpha)
    return user_models[user_id]

# ---------- 5) Hybrid scoring function ----------
scaler = MinMaxScaler()
df["rating_norm"] = scaler.fit_transform(df[["rating"]])
df["cost_norm"] = 1 - scaler.fit_transform(df[["cost"]])  # lower cost better

def hybrid_scores_for_user(user_id, user_interest_text=None):
    # content score: cosine between user interest vector (if provided) else zeros
    if user_interest_text:
        u_vec = tfidf.transform([user_interest_text]).toarray()[0]
        content_sim = cosine_similarity([u_vec], item_features).flatten()
    else:
        # If no interest, content score uses item's rating normalized
        content_sim = df["rating_norm"].values
    
    coll_scores = np.array([collaborative_score(user_id, i) for i in range(len(df))])
    # scale collaborative scores into [0,1]
    if coll_scores.max() != coll_scores.min():
        coll_scores = (coll_scores - coll_scores.min()) / (coll_scores.max() - coll_scores.min())
    else:
        coll_scores = np.zeros_like(coll_scores)
    
    hybrid = 0.45 * content_sim + 0.35 * coll_scores + 0.20 * df["cost_norm"].values
    return hybrid

# ---------- 6) MMR re-ranker for diversity ----------
def mmr_rerank(candidate_indices, scores, lambda_param=0.6, topk=5):
    # candidate_indices: list of indices (ints)
    # scores: array aligned with candidate_indices (higher better)
    selected = []
    candidate_set = set(candidate_indices)
    # precompute item-feature vectors for candidate set
    F = item_features[candidate_indices]
    sim_matrix = cosine_similarity(F, F)
    # convert scores to dict by index
    score_dict = {idx: scores[i] for i, idx in enumerate(candidate_indices)}
    while len(selected) < topk and candidate_set:
        if not selected:
            # pick highest score
            pick = max(candidate_set, key=lambda x: score_dict[x])
            selected.append(pick)
            candidate_set.remove(pick)
            continue
        # for each candidate compute mmr_score
        best_item, best_val = None, -1e9
        for idx in list(candidate_set):
            idx_pos = candidate_indices.index(idx)
            rel = score_dict[idx]
            # compute max similarity with already selected
            sel_positions = [candidate_indices.index(s) for s in selected]
            if sel_positions:
                max_sim = max(sim_matrix[idx_pos, sp] for sp in sel_positions)
            else:
                max_sim = 0
            mmr_score = lambda_param * rel - (1 - lambda_param) * max_sim
            if mmr_score > best_val:
                best_val = mmr_score
                best_item = idx
        if best_item is None:
            break
        selected.append(best_item)
        candidate_set.remove(best_item)
    return selected

# ---------- 7) Recommendation API ----------
def recommend(user_id, topk=5, budget=None, interest_text=None, diversify=True):
    hybrid = hybrid_scores_for_user(user_id, interest_text)
    # filter by budget
    candidates = list(range(len(df)))
    if budget is not None:
        candidates = [i for i in candidates if df.loc[i,"cost"] <= budget]
    # order by hybrid score
    cand_scores = np.array([hybrid[i] for i in candidates])
    ranked = [candidates[i] for i in np.argsort(-cand_scores)]
    if diversify:
        # apply MMR on top 20 candidates to pick topk diverse ones
        top_candidates = ranked[:20]
        top_scores = np.array([hybrid[i] for i in top_candidates])
        selected = mmr_rerank(top_candidates, top_scores, lambda_param=0.7, topk=topk)
        final = selected
    else:
        final = ranked[:topk]
    # Now apply LinUCB personalization to re-score final candidates
    lm = get_user_model(user_id)
    final_scored = []
    for idx in final:
        x = item_features[idx].reshape(-1,1)
        ucb = lm.predict_ucb(x)
        # combine: final score = hybrid + small weight * ucb
        final_scored.append((idx, hybrid[idx] + 0.05 * ucb))
    final_sorted = [i for i, _ in sorted(final_scored, key=lambda x: -x[1])]
    return final_sorted

# ---------- 8) Simulate interaction (LinUCB updates) ----------
def simulate_user_session(user_id, interest_text, budget, steps=5):
    print(f"\nSimulating session for user {user_id} interest='{interest_text}' budget={budget}")
    for t in range(steps):
        recs = recommend(user_id, topk=5, budget=budget, interest_text=interest_text, diversify=True)
        print(f"\nStep {t+1} recommendations:")
        for idx in recs:
            print(f" - {df.loc[idx,'place']} | city={df.loc[idx,'city']} | cost={df.loc[idx,'cost']} | rating={df.loc[idx,'rating']}")
        # simulate user click: assume user clicks top item with prob proportional to content similarity
        top_idx = recs[0]
        # reward simulation: if content similarity > 0.2 give 1 else 0 (toy)
        uvec = tfidf.transform([interest_text]).toarray()[0]
        cont_sim = cosine_similarity([uvec], [item_features[top_idx]]).flatten()[0]
        reward = 1 if cont_sim > 0.15 else 0
        # update LinUCB model for user
        lm = get_user_model(user_id)
        x = item_features[top_idx].reshape(-1,1)
        lm.update(x, reward)
        print(f"Simulated reward for top item '{df.loc[top_idx,'place']}': {reward} (content_sim={cont_sim:.3f})")

# ---------- 9) Demo usage ----------
if __name__ == "__main__":
    # show dataframe head
    print("Dataset preview:")
    print(df.head())

    # single recommendation example for a new anonymous user (user_id = 999)
    rec_for_new = recommend(user_id=999, topk=5, budget=6000, interest_text="mountains adventure snow", diversify=True)
    print("\nRecommendations for new user (interest='mountains adventure snow'):")
    for idx in rec_for_new:
        print(f" * {df.loc[idx,'place']} ({df.loc[idx,'city']}) - cost {df.loc[idx,'cost']} rating {df.loc[idx,'rating']}")

    # simulate an interactive session for user 0
    simulate_user_session(user_id=0, interest_text="history architecture culture", budget=7000, steps=4)
