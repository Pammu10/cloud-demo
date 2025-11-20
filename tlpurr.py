# tlpurr.py — TLPURR: time-location preference user-rated recommendation (Algorithm 3)
# Implements Algorithm 3 from paper: joint scoring of content attributes and user-content similarity
import numpy as np

def cosine_sim(a, b):
    """Compute cosine similarity between two vectors (used for user-content matching, eq 56)"""
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    return float(np.dot(a, b) / (na * nb))

class TLPURR:
    def __init__(self, contents_features, wt=0.2, wl=0.2, wty=0.2, wto=0.2, wi=0.2):
        """
        Initialize TLPURR recommender with content catalog.
        
        Args:
            contents_features: list of dicts with keys:
                - st: time similarity score [0,1]
                - sl: location similarity score [0,1]
                - sty: style/type score [0,1]
                - sto: topic score [0,1]
                - si: base quality/rating score [0,1]
            wt, wl, wty, wto, wi: weights for each attribute (must sum to ~1.0)
        """
        self.contents = contents_features
        # Normalize weights to sum to 1.0 for valid probability distribution
        weights_sum = wt + wl + wty + wto + wi
        self.weights = {
            'wt': wt / weights_sum,
            'wl': wl / weights_sum,
            'wty': wty / weights_sum,
            'wto': wto / weights_sum,
            'wi': wi / weights_sum
        }

    def score_for_user(self, user_profile, content):
        """
        Compute recommendation score per eq (56): ComScore = user-content similarity blend.
        
        Incorporates:
        1. User-content attribute alignment (time, loc, style, topic) via similarity
        2. Content quality weighting
        
        eq (56): ComScore_jc = Σ[user-content_match_dimension * weight] + quality*wi
                 where similarity = 1 - |user_attr - content_attr| (proximity in [0,1])
        
        Args:
            user_profile: dict with keys ['time', 'loc', 'style', 'topic'] (user preferences [0,1])
            content: dict with keys ['st', 'sl', 'sty', 'sto', 'si'] (content attributes [0,1])
        
        Returns:
            float: combined personalized score [0, 1]
        """
        # Extract user preferences (with safe defaults)
        user_time = float(user_profile.get('time', 0.5))
        user_loc = float(user_profile.get('loc', 0.5))
        user_style = float(user_profile.get('style', 0.5))
        user_topic = float(user_profile.get('topic', 0.5))
        
        # Extract content attributes (normalized to [0,1], with defaults)
        c_time = float(np.clip(content.get('st', 0.5), 0.0, 1.0))
        c_loc = float(np.clip(content.get('sl', 0.5), 0.0, 1.0))
        c_style = float(np.clip(content.get('sty', 0.5), 0.0, 1.0))
        c_topic = float(np.clip(content.get('sto', 0.5), 0.0, 1.0))
        c_quality = float(np.clip(content.get('si', 0.5), 0.0, 1.0))
        
        # Compute user-content similarity for each dimension using proximity model
        # similarity = 1 - |user_pref - content_attr| → [0,1] where 1=perfect match
        time_sim = 1.0 - np.abs(user_time - c_time)
        loc_sim = 1.0 - np.abs(user_loc - c_loc)
        style_sim = 1.0 - np.abs(user_style - c_style)
        topic_sim = 1.0 - np.abs(user_topic - c_topic)
        
        # eq (56) implementation: weighted sum of user-content similarities + content quality
        # This personalizes the recommendation based on BOTH user preferences AND content attributes
        score = (
            time_sim * self.weights['wt'] +      # time preference alignment
            loc_sim * self.weights['wl'] +        # location preference alignment
            style_sim * self.weights['wty'] +     # style preference alignment
            topic_sim * self.weights['wto'] +     # topic preference alignment
            c_quality * self.weights['wi']        # content intrinsic quality
        )
        
        return float(np.clip(score, 0.0, 1.0))

    def recommend(self, user_profile, topk=5):
        """
        Recommend top-k contents for a user based on score_for_user().
        
        Args:
            user_profile: dict with user preferences ['time', 'loc', 'style', 'topic']
            topk: number of recommendations to return
        
        Returns:
            list of content dicts sorted by recommendation score (highest first)
        """
        scores = []
        for c in self.contents:
            sc = self.score_for_user(user_profile, c)
            scores.append((sc, c))
        # Sort by score descending (highest recommendation first)
        scores.sort(reverse=True, key=lambda x: x[0])
        return [c for _, c in scores[:topk]]
