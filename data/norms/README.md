# Human emotion-word norms

`warriner_20.csv`: valence (1 = unhappy, 9 = happy) and arousal (1 = calm, 9 = excited) for our 20 emotions, from Warriner, Kuperman & Brysbaert (2013), "Norms of valence, arousal, and dominance for 13,915 English lemmas", *Behavior Research Methods* 45, 1191–1207. Columns `*.Mean.Sum` (all raters). Copied 2026-11-23 from the JULIELab/XANEW mirror (`Ratings_Warriner_et_al.csv`), values unchanged.

**License:** the norms are released by their authors under [CC BY-NC-ND 3.0](https://creativecommons.org/licenses/by-nc-nd/3.0/) (Creative Commons Attribution-NonCommercial-NoDerivs), not this repository's MIT license. `warriner_20.csv` is an unmodified excerpt for non-commercial research; cite the paper above if you use it.

Two words aren't in the norms, so a stand-in for the same feeling is used: panicked → "panic", relieved → "relief". (Alternatives: "panicky" rates 3.84 valence vs "panic" 2.56; "relieve" 7.25 vs "relief" 6.63.)

The paper used Russell & Mehrabian (1977) ratings for 45 emotions instead. Different human source, same idea: does the model's main axis of emotion vectors line up with how pleasant people rate each emotion.
