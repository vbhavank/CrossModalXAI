"""
Phrase Extraction Module
========================
Extracts semantically meaningful phrases from VLM responses.
Each phrase is classified as entity (noun), action (verb), or attribute (modifier).
"""

import re
from dataclasses import dataclass
from typing import List, Tuple
from enum import Enum


class PhraseType(Enum):
    ENTITY = "entity"       # noun phrases: objects, persons, places
    ACTION = "action"       # verb phrases: activities, motions
    ATTRIBUTE = "attribute" # modifiers: adjectives, adverbs, prepositions


@dataclass
class Phrase:
    text: str
    phrase_type: PhraseType
    char_start: int         # character offset in the original response
    char_end: int
    token_ids: List[int] = None  # populated after tokenizer alignment


class SpaCyPhraseExtractor:
    """Extract phrases using spaCy NLP pipeline."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        import spacy
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Downloading spaCy model '{model_name}'...")
            from spacy.cli import download
            download(model_name)
            self.nlp = spacy.load(model_name)

    def extract(self, text: str) -> List[Phrase]:
        """Extract entity, action, and attribute phrases from text."""
        doc = self.nlp(text)
        phrases = []
        used_spans = set()

        # ── Extract noun chunks (entities) ──
        for chunk in doc.noun_chunks:
            span_key = (chunk.start, chunk.end)
            if span_key not in used_spans:
                phrases.append(Phrase(
                    text=chunk.text,
                    phrase_type=PhraseType.ENTITY,
                    char_start=chunk.start_char,
                    char_end=chunk.end_char,
                ))
                used_spans.add(span_key)

        # ── Extract verb phrases (actions) ──
        for token in doc:
            if token.pos_ == "VERB" and token.dep_ != "aux":
                # Collect the verb and its direct dependents
                verb_tokens = [token]
                for child in token.children:
                    if child.dep_ in ("prt", "advmod", "aux", "auxpass", "neg"):
                        verb_tokens.append(child)

                verb_tokens.sort(key=lambda t: t.i)
                start_tok = verb_tokens[0]
                end_tok = verb_tokens[-1]
                span_key = (start_tok.i, end_tok.i + 1)

                if span_key not in used_spans:
                    vp_text = doc[start_tok.i: end_tok.i + 1].text
                    phrases.append(Phrase(
                        text=vp_text,
                        phrase_type=PhraseType.ACTION,
                        char_start=start_tok.idx,
                        char_end=end_tok.idx + len(end_tok.text),
                    ))
                    used_spans.add(span_key)

        # ── Extract attribute phrases (adjectives / adverbial modifiers) ──
        for token in doc:
            if token.pos_ in ("ADJ", "ADV") and token.dep_ in (
                "amod", "advmod", "acomp", "attr", "npadvmod"
            ):
                span_key = (token.i, token.i + 1)
                if span_key not in used_spans:
                    phrases.append(Phrase(
                        text=token.text,
                        phrase_type=PhraseType.ATTRIBUTE,
                        char_start=token.idx,
                        char_end=token.idx + len(token.text),
                    ))
                    used_spans.add(span_key)

        # ── Also extract prepositional phrases as attributes ──
        for token in doc:
            if token.dep_ == "prep":
                subtree = list(token.subtree)
                if len(subtree) > 1:
                    start_tok = subtree[0]
                    end_tok = subtree[-1]
                    span_key = (start_tok.i, end_tok.i + 1)
                    if span_key not in used_spans:
                        pp_text = doc[start_tok.i: end_tok.i + 1].text
                        if len(pp_text.split()) <= 6:  # avoid overly long PPs
                            phrases.append(Phrase(
                                text=pp_text,
                                phrase_type=PhraseType.ATTRIBUTE,
                                char_start=start_tok.idx,
                                char_end=end_tok.idx + len(end_tok.text),
                            ))
                            used_spans.add(span_key)

        # Sort by position in text
        phrases.sort(key=lambda ph: ph.char_start)
        return phrases


def align_phrases_to_tokens(
    phrases: List[Phrase],
    response_text: str,
    tokenizer,
    response_token_ids: List[int],
    response_start_idx: int,
) -> List[Phrase]:
    """
    Align character-level phrase spans to token indices in the model's
    tokenized sequence.

    Args:
        phrases: extracted phrases with character offsets
        response_text: the full response string
        tokenizer: the model's tokenizer
        response_token_ids: token IDs of the response portion
        response_start_idx: index where response tokens start in the full sequence

    Returns:
        phrases with token_ids populated
    """
    # Decode each token to build a character→token map
    char_to_token = {}
    current_char = 0

    for local_idx, tid in enumerate(response_token_ids):
        token_str = tokenizer.decode([tid])
        # Handle special tokens that decode to empty
        if not token_str:
            continue
        # Match the token string to response_text
        pos = response_text.find(token_str, max(0, current_char - 5))
        if pos == -1:
            # Fuzzy: try stripped version
            stripped = token_str.strip()
            if stripped:
                pos = response_text.find(stripped, max(0, current_char - 5))
        if pos >= 0:
            for c in range(pos, pos + len(token_str)):
                char_to_token[c] = local_idx
            current_char = pos + len(token_str)
        else:
            # Fallback: assign to current character position
            for c in range(current_char, min(current_char + max(1, len(token_str)), len(response_text))):
                char_to_token[c] = local_idx
            current_char = min(current_char + max(1, len(token_str)), len(response_text))

    # Map each phrase to its token indices
    for phrase in phrases:
        token_indices = set()
        for c in range(phrase.char_start, min(phrase.char_end, len(response_text))):
            if c in char_to_token:
                token_indices.add(char_to_token[c])

        if token_indices:
            phrase.token_ids = [
                response_start_idx + idx for idx in sorted(token_indices)
            ]
        else:
            # Fallback: find closest token
            mid_char = (phrase.char_start + phrase.char_end) // 2
            closest = min(char_to_token.keys(), key=lambda c: abs(c - mid_char), default=0)
            if closest in char_to_token:
                phrase.token_ids = [response_start_idx + char_to_token[closest]]
            else:
                phrase.token_ids = [response_start_idx]

    return phrases
