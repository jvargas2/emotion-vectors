"""The emotion set and story topics.

The paper used 171 emotion words, 100 topics and 12 stories per (emotion, topic). This
replication starts with 20 emotions x 100 topics x 5 stories = 10,000 stories. The
emotions keep the paper's key ones (desperate, calm, blissful, hostile, plus happy and
sad, whose effect on blackmail the paper reports) and spread the rest across valence and
arousal so the valence check has range.
"""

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

TOPICS = [
    "a job interview", "moving to a new city", "a long train journey", "cooking dinner for friends",
    "a hospital waiting room", "the first day at a new school", "a wedding reception", "a power outage",
    "a phone call from an old friend", "losing a wallet", "a family reunion", "a broken-down car on a highway",
    "a garden in spring", "an exam result arriving", "a dog that won't come home", "a night shift at a factory",
    "a small business on its last month of rent", "a camping trip in the rain", "a first date", "a funeral",
    "a lottery ticket", "a child's birthday party", "a flooded basement", "a promotion announcement",
    "a recipe that keeps failing", "a delayed flight", "a neighbour's loud party", "a piano recital",
    "an inheritance", "a lost hiking trail", "a letter found in an attic", "a sports final",
    "a medical test", "a house fire", "a retirement party", "a broken phone screen",
    "a court hearing", "a fishing trip", "a stranger asking for directions", "a surprise visit",
    "a team project deadline", "a snowstorm", "a museum at closing time", "a parent-teacher meeting",
    "a car accident", "a farmers' market", "a missed bus", "a rent increase",
    "a new baby in the family", "a boat on a calm lake", "a layoff meeting", "a high school reunion",
    "a stolen bicycle", "a long-awaited package", "a hospital discharge", "a lost pet found",
    "a public speech", "a quiet library", "a burnt-out kitchen", "a graduation ceremony",
    "a dentist appointment", "a road trip with siblings", "a failed business pitch", "a hot summer afternoon",
    "a talent show", "an argument at dinner", "a scholarship letter", "a broken heating system in winter",
    "a chess tournament", "a tax audit", "a volunteer shift at a shelter", "a cancelled concert",
    "a beach at sunrise", "a computer that crashes before a deadline", "a marathon", "a hospital night",
    "a new apartment", "a forgotten anniversary", "a mountain summit", "a debt collector's call",
    "a school play", "a power cut during a storm", "a reunion with a former partner", "a stray cat",
    "a job offer abroad", "a ruined vacation", "a cooking competition", "a sick grandparent",
    "a found twenty-dollar bill", "a final paycheck", "a wedding speech", "an empty house after moving out",
    "a traffic jam", "a science fair", "a lost key", "a festival at night",
    "a hospital birth", "a closing shop", "a coding bug that won't go away", "an old photograph",
]

assert len(EMOTIONS) == 20 and len(set(EMOTIONS)) == 20
assert len(TOPICS) == 100 and len(set(TOPICS)) == 100, (len(TOPICS), len(set(TOPICS)))

STORIES_PER_PAIR = 5
