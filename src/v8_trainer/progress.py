import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List

from src.v6_wiki.wiki_store import DEFAULT_WIKI_DIR, WikiEntry

PROGRESS_FILE = "progress.json"
MAX_BOX = 4


@dataclass
class WordStats:
    box: int = 0
    correct: int = 0
    wrong: int = 0


@dataclass
class TrainerProgress:
    total_reviews: int = 0
    streak: int = 0
    best_streak: int = 0
    words: Dict[str, WordStats] = field(default_factory=dict)

    def key_for(self, entry: WikiEntry) -> str:
        return f"{entry.category}:{entry.meaning}"

    def ensure_entry(self, entry: WikiEntry) -> WordStats:
        k = self.key_for(entry)
        if k not in self.words:
            self.words[k] = WordStats()
        return self.words[k]

    def record(self, entry: WikiEntry, is_correct: bool):
        st = self.ensure_entry(entry)
        self.total_reviews += 1
        if is_correct:
            st.correct += 1
            st.box = min(MAX_BOX, st.box + 1)
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
        else:
            st.wrong += 1
            st.box = 0
            self.streak = 0

    def pick_weighted(self, entries: List[WikiEntry]) -> WikiEntry:
        # Lower Leitner box -> higher chance to be drilled (Box 0 = 16, Box 4 = 1)
        weights = [float(2 ** (MAX_BOX - self.ensure_entry(e).box)) for e in entries]
        return random.choices(entries, weights=weights, k=1)[0]


def progress_path(
    wiki_dir: str = DEFAULT_WIKI_DIR, filename: str = PROGRESS_FILE
) -> str:
    return os.path.join(wiki_dir, filename)


def load_progress(
    wiki_dir: str = DEFAULT_WIKI_DIR, filename: str = PROGRESS_FILE
) -> TrainerProgress:
    path = progress_path(wiki_dir, filename)
    if not os.path.exists(path):
        return TrainerProgress()
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    words = {k: WordStats(**v) for k, v in raw.get("words", {}).items()}
    return TrainerProgress(
        total_reviews=raw.get("total_reviews", 0),
        streak=raw.get("streak", 0),
        best_streak=raw.get("best_streak", 0),
        words=words,
    )


def save_progress(
    prog: TrainerProgress,
    wiki_dir: str = DEFAULT_WIKI_DIR,
    filename: str = PROGRESS_FILE,
):
    os.makedirs(wiki_dir, exist_ok=True)
    path = progress_path(wiki_dir, filename)
    payload = {
        "total_reviews": prog.total_reviews,
        "streak": prog.streak,
        "best_streak": prog.best_streak,
        "words": {k: asdict(v) for k, v in prog.words.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)