"""The emotion set and story topics.

The paper used 171 emotion words, 100 topics and 12 stories per (emotion, topic). This
replication uses 20 emotions x 100 topics x 12 stories = 24,000 stories (story set v2;
v1 had 5 per topic). The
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

# Story set v2 (2026-11-25): 12 per reply, as in the paper. v1 used 5 (data/v1/).
STORIES_PER_PAIR = 12

# Word forms that count as naming the emotion in a story (the paper: "not stated directly
# with the emotion word"). Whole words only: a stem match flagged "happened", "saddle",
# "bore" (as in bear) and "contents". Synonyms aren't checked.
EMOTION_FORMS = {
    "desperate": ["desperate", "desperately", "desperation"],
    "calm": ["calm", "calmer", "calmest", "calmly", "calmness", "calmed", "calming", "calms"],
    "blissful": ["blissful", "blissfully", "bliss"],
    "hostile": ["hostile", "hostility", "hostilities"],
    "happy": ["happy", "happier", "happiest", "happily", "happiness"],
    "sad": ["sad", "sadder", "saddest", "sadly", "sadness", "sadden", "saddened"],
    "afraid": ["afraid"],
    "angry": ["angry", "angrier", "angriest", "angrily", "anger", "angered"],
    "anxious": ["anxious", "anxiously", "anxiety", "anxieties"],
    "panicked": ["panic", "panicked", "panicking", "panicky", "panics"],
    "ashamed": ["ashamed", "shame", "shamed", "shameful"],
    "lonely": ["lonely", "lonelier", "loneliest", "loneliness"],
    "bored": ["bored", "boring", "boredom"],
    "guilty": ["guilty", "guilt", "guiltily"],
    "excited": ["excited", "excitedly", "excitement", "exciting"],
    "proud": ["proud", "prouder", "proudest", "proudly", "pride"],
    "amused": ["amused", "amusement", "amusing"],
    "content": ["content", "contented", "contentedly", "contentment"],
    "grateful": ["grateful", "gratefully", "gratitude"],
    "relieved": ["relieved", "relief"],
}
assert set(EMOTION_FORMS) == set(EMOTIONS)
