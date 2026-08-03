import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm

from data import raw_utils as rtu


class BaseReader(ABC):
    """Split a raw corpus into sentences and write them to jsonl (one line = one sentence).

    Does:
        - collapse whitespace.
        - split into sentences.
    Does NOT:
        - normalize casing/apostrophes/punctuation. (each tokenizer applies its own rules)
        - shuffle and sample. (done at load time over the full jsonl)

    Output: jsonl, one record per line (at least {"text": <sentence>}).
    """

    def __init__(self, save_dir: str = "data/jsonl"):
        self.save_dir = Path(save_dir)

    # implement this as a generator (yield), not a list return
    # lazy iteration is intentional for memory: stream_and_save() streams each sentence straight to disk
    # so we never hold the whole corpus in RAM (avoids OOM on large sources like OpenSubtitles)
    @abstractmethod
    def read_raw(self) -> Iterator[str]: ...

    # per-sentence cleaning (may be overridden to strip source-specific noise)
    def clean_sentence(self, sentence: str) -> str:
        return rtu.clean_text(sentence)

    # split one raw text (possibly multi-sentence) into sentences
    def to_sentences(self, raw: str) -> list[str]:
        sentences = []
        for segment in rtu.segment(raw):
            sentence = self.clean_sentence(segment)
            if rtu.has_real_word(sentence):
                sentences.append(sentence)
        return sentences

    # read each raw text via read_raw(), then split it into sentences
    def record(self) -> Iterator[dict]:
        for raw in self.read_raw():
            for sentence in self.to_sentences(raw):
                yield {"text": sentence}

    # stream every record straight to jsonl (one line = one record), no in-memory accumulation
    def stream_and_save(self):
        self.save_dir.mkdir(parents=True, exist_ok=True)
        path = self.save_dir / f"{self.name}.jsonl"

        stream = self.record()  # lazy generator, not a materialized list (streamed straight to disk)
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for rec in tqdm(stream, desc=f"[{self.name.upper()}]", unit=" lines"):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1

        print(f"[{self.name.upper()}] Saved {n:,} records -> {path}")
