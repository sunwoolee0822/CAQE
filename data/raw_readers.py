import gzip
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from datasets import DatasetDict, load_dataset

from data import raw_utils as rtu
from data.raw_base import BaseReader

_RAW = Path(__file__).parents[1] / "data" / "raw"


class Gutenberg(BaseReader):
    """Gutenberg dialogue corpus, where the source has spaced punctuation.

    No custom cleaning: pysbd split, then the real-word filter drops the abbreviation shards that the spacing produces.
    e.g., "james mortimer m . r . c . s ." -> ["james mortimer m ."]
    """

    name = "gutenberg"
    hf_id = "willwade/Gutenberg-dialog-en"
    cache_dir = _RAW / "gutenberg"  # HF downloads here (one folder per source under data/raw)

    # iterate rows lazily
    def read_raw(self):
        ds: DatasetDict = load_dataset(self.hf_id, cache_dir=self.cache_dir)  # type: ignore
        for split in ds:
            for row in ds[split]:
                if isinstance(row["text"], str):
                    yield row["text"]


class OpenSubtitles(BaseReader):
    """OpenSubtitles (en), where rows are multi-sentence and noisy.

    Strip stage directions and speaker labels, then the real-word filter drops leftover punctuation-only fragments.
    e.g., "Vincent: [ British accent ] MARTIN!" -> ["MARTIN!"]
    """

    name = "opensubtitles"
    hf_id = "Helsinki-NLP/open_subtitles"
    cache_dir = _RAW / "opensubtitles"  # HF downloads here (one folder per source under data/raw)

    # iterate rows lazily
    def read_raw(self):
        ds: DatasetDict = load_dataset(
            self.hf_id,
            lang1="en",
            lang2="fi",
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )  # type: ignore
        for split in ds:
            for row in ds[split]:
                yield row["translation"]["en"]

    STAGE = re.compile(r"\[[^\]]*\]")  # stage directions
    SPEAKER = re.compile(r"^\s*[A-Z][A-Za-z .'-]{0,20}:\s*")  # leading speaker label

    # strip stage directions and a leading speaker label (e.g., "Vincent: [ British accent ] MARTIN!" -> "MARTIN!")
    def clean_sentence(self, sentence: str) -> str:
        sentence = self.STAGE.sub(" ", sentence)
        sentence = self.SPEAKER.sub("", sentence)
        return rtu.clean_text(sentence)


class CoinCo(BaseReader):
    """CoinCo lexical substitution, for the delta-P eval.

    Read straight from coinco.xml: each <sent> holds a <targetsentence> and <tokens>.
    Each content <token> (lemma + posMASC) that has <substitutions> becomes one record with all of its
    substitutes, most frequent first.
        - lemma: base form of the target word, may differ from the surface word (e.g., "merge" vs "merged")
        - pos: posMASC, a Penn Treebank tag (e.g., JJ-adjective, NN-noun, VB-verb)
    Drop a token whose lemma is multiword, and drop any substitute that is multiword: delta-P masks one
    position, so both must be a single word. A token is dropped entirely if no substitute survives that filter.
    e.g., token lemma="merge" posMASC="VBN" in "the firms were merged" with <subst lemma="combine" freq="3"/>
        -> {"text": "the firms were merged", "lemma": "merge", "pos": "VBN", "substitute": ["combine"]}
    """

    name = "coinco"
    url = "https://www.ims.uni-stuttgart.de/documents/ressourcen/korpora/coinco/coinco.xml.gz"
    path = _RAW / "coinco.xml"

    # fetch coinco.xml.gz and gunzip to self.path (download + unpack only, content untouched)
    def _download(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(gzip.decompress(rtu.fetch(self.url)))

    # yields <sent> elements, not str: record() is overridden so the base str contract does not apply
    def read_raw(self):  # type: ignore
        yield from ET.parse(self.path).getroot().iter("sent")

    # substitute lemmas from a <substitutions> element, most frequent first
    @staticmethod
    def _rank(subs_el) -> list[str]:
        counted = [
            (s.get("lemma"), int(s.get("freq", "0")))
            for s in subs_el.iter("subst")
            if s.get("lemma") and s.get("freq", "0") != "0"
        ]
        counted.sort(key=lambda wc: wc[1], reverse=True)
        return [w for w, _ in counted]

    def record(self):
        if not self.path.exists():
            self._download()

        for sent in self.read_raw():
            target = sent.find("targetsentence")
            tokens = sent.find("tokens")
            if target is None or not target.text or tokens is None:
                continue
            sentence = rtu.clean_text(target.text)
            for token in tokens.iter("token"):
                lemma = token.get("lemma")
                pos = token.get("posMASC")
                wordform = token.get("wordform")
                subs_el = token.find("substitutions")
                if not lemma or not pos or subs_el is None:
                    continue
                subs = self._rank(subs_el)
                if " " in lemma:  # single-word only: delta-P masks one position
                    continue

                ################################################################################################
                substitutes = [s for s in subs if " " not in s]  # drop multiword substitutes, keep the rest
                if not substitutes:
                    continue

                # wordform: the inflected surface form as it appears in the sentence (lemma "merge" -> wordform
                # "merged"); find_word_pos() matches lemma first, falling back to wordform when that fails
                # e.g., -> {"text": "the firms were merged", "lemma": "merge", "wordform": "merged", "pos": "VBN", "substitute": ["combine"]}
                yield {
                    "text": sentence,
                    "lemma": lemma,
                    "wordform": wordform,
                    "pos": pos,
                    "substitute": substitutes,
                }
                ################################################################################################

class NaturalStories(BaseReader):
    """Natural Stories corpus, for the reading-time eval.

    Read from the Penn Treebank parse: one "(ROOT ...)" tree is one sentence (not pysbd),
    and the text is rebuilt from the .tok surfaces (zone units) with each zone tagged from the parse.
        - item: story id
        - words: per word, its zone, POS, and whether it carries punctuation (an RT covariate)
    e.g., zone 10 "England," (parse: NNP + trailing comma) -> word {"zone": 10, "pos": "NNP", "punct": True}
    """

    name = "naturalstories"
    url = "https://github.com/languageMIT/naturalstories/archive/refs/heads/master.zip"
    _dir = _RAW / "natural_stories"
    penn_path = _dir / "parses" / "penn" / "all-parses-aligned.txt.penn"
    tok_path = _dir / "naturalstories_RTS" / "all_stories.tok"

    # fetch master.zip and extract into data/raw/natural_stories, dropping the top-level "naturalstories-master/" wrapper
    def _download(self):
        self._dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(rtu.fetch(self.url))) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                _, _, rel = member.filename.partition("/")  # strip "naturalstories-master/"
                if rel:
                    dest = self._dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))

    # (POS surface/item.zone[.sub]) -> (pos, item, zone, sub), e.g., "(NN sea/2.14.1)" -> ("NN", "2", "14", "1")
    # sub is usually a digit, but hyphenated words carry the literal "word" (e.g., "(JJ long-bearded/1.55.word)"),
    # so accept any non-delimiter run -- a \d+ sub silently dropped all 34 such zones
    _LEAF = re.compile(r"\(([^\s()]+)\s+[^\s/()]+/(\d+)\.(\d+)(?:\.([^\s/()]+))?\)")
    _PUNCT_POS = frozenset({",", ".", ":", "``", "''", "-LRB-", "-RRB-", "#", "$"})

    # one penn block per sentence tree (surfaces come from the .tok lookup, loaded separately)
    def read_raw(self):
        yield from re.split(r"(?=\(ROOT)", self.penn_path.read_text(encoding="utf-8"))

    # load the (item, zone) -> surface form lookup from all_stories.tok (e.g., (1, 10) -> "England,")
    def _load_surfaces(self) -> dict[tuple[int, int], str]:
        surfaces = {}
        with open(self.tok_path, encoding="utf-8") as f:
            next(f)  # header: word\tzone\titem
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 3:
                    word, zone, item = parts
                    surfaces[(int(item), int(zone))] = word
        return surfaces

    def record(self):
        if not self.penn_path.exists():  # fetch before _load_surfaces reads the .tok file
            self._download()

        surfaces = self._load_surfaces()
        for block in self.read_raw():
            leaves = self._LEAF.findall(block)  # [(pos, item, zone, sub), ...]
            if not leaves:  # empty split head, or any block with no word leaves
                continue
            item = int(leaves[0][1])  # item = field [1] of the leaf tuple above, same for every leaf in the block

            # collapse each zone's leaves into a main POS + punct flag
            # e.g., for "England,": zone 10 leaves [England/.1 (NNP), ,/.2 (,)] -> zone_pos[10]="NNP", zone_punct[10]=True
            # main POS = the content (non-punct) leaf, wherever it sits
            # A sub-based rule breaks for "'What" (quote is .1, What is .2),
            # so pick by POS: content leaf wins, punct is only a fallback for all-punct zones
            zone_pos: dict[int, str] = {}
            zone_punct: dict[int, bool] = {}
            for pos, _, zone_str, _ in leaves:
                zone = int(zone_str)
                if pos in self._PUNCT_POS:
                    zone_punct[zone] = True
                    zone_pos.setdefault(zone, pos)  # fallback for a zone with no content leaf
                elif zone not in zone_pos or zone_pos[zone] in self._PUNCT_POS:
                    zone_pos[zone] = pos  # content leaf is the zone's representative POS
            words = [
                {
                    "zone": zone,
                    "pos": zone_pos[zone],
                    "punct": zone_punct.get(zone, False),
                }
                for zone in sorted(zone_pos)  # reading order (zone ascending)
                if surfaces.get((item, zone))  # keep only zones present in .tok, so the join below can't KeyError
            ]
            if not words:
                continue

            sentence = " ".join(surfaces[(item, w["zone"])] for w in words)
            yield {
                "text": rtu.clean_text(sentence),
                "item": item,
                "words": words,
            }
