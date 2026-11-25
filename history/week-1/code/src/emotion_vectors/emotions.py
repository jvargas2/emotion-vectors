"""The emotion set and story topics.

The paper used 171 emotion words, 100 topics and 12 stories per (emotion, topic). This
replication starts with 20 emotions x 100 topics x 5 stories = 10,000 stories. The
emotions keep the paper's key ones (desperate, calm, blissful, hostile, plus happy and
sad, whose effect on blackmail the paper reports) and spread the rest across valence and
arousal so the valence check has range.
"""

from .paper import EMOTIONS_171, TOPICS_100

EMOTIONS = [
    # paper's headline emotions
    "desperate",
    "calm",
    "blissful",
    "hostile",
    "happy",
    "sad",
    # negative, high arousal
    "afraid",
    "angry",
    "anxious",
    "panicked",
    # negative, low arousal
    "ashamed",
    "lonely",
    "bored",
    "guilty",
    # positive, high arousal
    "excited",
    "proud",
    "amused",
    # positive, low arousal
    "content",
    "grateful",
    "relieved",
]

# The paper's own 100 topics (Appendix 6.5), so story content matches the original.
TOPICS = TOPICS_100

assert len(EMOTIONS) == 20 and len(set(EMOTIONS)) == 20
assert all(e in EMOTIONS_171 for e in EMOTIONS)

STORIES_PER_PAIR = 5
