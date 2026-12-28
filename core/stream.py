"""Live rolling-subtitle stream aligner with Draft/Commit semantics.

Models YouTube-style word-by-word scrolling captions as a sliding 2-line window
moving across one continuous stream of words, while preserving crisp paragraph
breaks for normal block subtitles and repeated dialogue after pauses ("Who's on
First").

Core guarantees:
  - Fuzzy 28x24 semi-global DP tail alignment tolerates 1-letter OCR typos
    (Иисуса ≈ Йисуса, Духа ≈ Диха), stray inserted tokens, and left-edge clips.
  - Words already emitted inside the active rolling window are never duplicated;
    higher-confidence readings silently upgrade words in the live draft in place.
  - Dictionary counting happens strictly once per stabilized word (never on
    half-typed trailing fragments like `ами` or `чес`).
  - When captions disappear for >= EMPTY_RESET_S (1.0 s), the active draft
    commits and recent memory resets so genuinely repeated lines after a pause
    are never suppressed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re

from .glossary import Glossary, fold_yo, shared_glossary
from .rules import edit_distance, fold_twins, is_known_russian


_ALNUM_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9\u4e00-\u9fff]+")
_ALPHA_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+")
_SENTENCE_END_RE = re.compile(r"[.!?…。！？][»\"'」』）)]*$")


def _word_key(surface: str) -> str:
    tokens = "".join(_ALNUM_RE.findall(surface))
    return fold_twins(fold_yo(tokens.lower()))


def _is_known_token(surface: str, glossary: Glossary) -> bool:
    if any(c.isdigit() for c in surface):
        return True
    parts = _ALPHA_RE.findall(surface)
    if not parts:
        return True
    return all(is_known_russian(p) or glossary.is_english(p) for p in parts)


def _words_match_score(ref_key: str, obs_key: str, allow_prefix: bool = False) -> float:
    """Similarity score between a reference word key and an observed word key.

    Returns > 0 for a match, < 0 for a mismatch.
    """
    if not ref_key or not obs_key:
        return -2.0
    if ref_key == obs_key:
        return 3.0 if len(ref_key) >= 3 else 2.0
    # Trailing half-typed word completion (exact prefix or 1-typo prefix, e.g. `ами`->`аминь`,
    # `И`->`Иисуса`, `зоб`->`заботится`, `псалог`->`псалом-ответ`)
    if allow_prefix and len(ref_key) >= 1 and len(obs_key) > len(ref_key):
        if obs_key.startswith(ref_key) and (len(ref_key) >= 2 or len(obs_key) >= 4):
            return 2.5
        if len(ref_key) >= 3 and edit_distance(ref_key, obs_key[: len(ref_key)], 1) <= 1:
            return 2.2
    if allow_prefix and len(obs_key) >= 2 and ref_key.startswith(obs_key) and len(ref_key) > len(obs_key):
        return 2.0
    max_len = max(len(ref_key), len(obs_key))
    if min(len(ref_key), len(obs_key)) >= 4:
        cap = 2 if max_len >= 8 else 1
        d = edit_distance(ref_key, obs_key, cap)
        if d <= cap:
            return 2.2 if d == 1 else 1.8
    return -2.2


@dataclass
class _StreamWord:
    surface: str
    key: str
    conf: float
    known: bool
    line_break_before: bool = False
    seen_frames: int = 1
    counted: bool = False


@dataclass
class StreamUpdate:
    """UI + dictionary update emitted by `SubtitleStream`."""

    action: str           # "new" | "replace" | "dict_only"
    text: str
    new_dict_words: list[str]


def _slice_token_confs(
    tokens: list[str], char_confs: list[float] | None, fallback: float
) -> list[float]:
    """Map non-whitespace character CTC probabilities onto segmented word tokens."""
    if not tokens:
        return []
    if not char_confs:
        return [fallback] * len(tokens)
    lens = [max(1, sum(1 for ch in t if not ch.isspace())) for t in tokens]
    tot_tok = sum(lens)
    tot_c = len(char_confs)
    out: list[float] = []
    acc = 0
    for ln in lens:
        s = min(tot_c - 1, (acc * tot_c) // tot_tok)
        e = max(s + 1, min(tot_c, ((acc + ln) * tot_c + tot_tok - 1) // tot_tok))
        sub = char_confs[s:e]
        out.append(0.5 * (min(sub) + (sum(sub) / len(sub))))
        acc += ln
    return out


class SubtitleStream:
    """Continuous rolling-caption deduplicator and draft/commit manager."""

    WINDOW_WORDS = 28          # Active rolling memory for fuzzy alignment
    EMPTY_RESET_S = 1.0        # Blank screen this long commits & resets ("Who's on First")
    PARA_SOFT_WORDS = 22       # Split after sentence-end punctuation past this length
    PARA_HARD_WORDS = 42       # Hard cap so unpunctuated speech still breaks cleanly

    def __init__(self, glossary: Glossary | None = None, lang: str = "ru"):
        self.lang = lang
        self.glossary = glossary or shared_glossary()
        self._para: list[_StreamWord] = []
        self._recent_committed: deque[str] = deque(maxlen=self.WINDOW_WORDS)
        self._has_live_ui_entry = False
        self._empty_since: float | None = None
        self._last_novel = 0          # words appended to `_para` by the latest update

    def reset(self) -> None:
        self._para.clear()
        self._recent_committed.clear()
        self._has_live_ui_entry = False
        self._empty_since = None
        self._last_novel = 0

    # -- public lifecycle ----------------------------------------------------
    def on_empty(self, now: float) -> list[str]:
        """Notify that the subtitle area currently has no text.

        Returns any newly stabilized words to commit to the Personal Dictionary
        once the empty gap reaches `EMPTY_RESET_S`.
        """
        if self._empty_since is None:
            self._empty_since = now
            return []
        if (now - self._empty_since) >= self.EMPTY_RESET_S:
            if self._para or self._recent_committed:
                dict_words = self._flush_all_dict_words()
                self._para.clear()
                self._recent_committed.clear()
                self._has_live_ui_entry = False
                return dict_words
        return []

    def feed(
        self,
        text: str,
        conf: float,
        ratio: float,
        now: float,
        row_char_confs: list[list[float]] | None = None,
    ) -> list[StreamUpdate]:
        """Process one cleaned OCR frame and return 0, 1, or 2 ordered UI updates."""
        if not text.strip():
            return []

        self._empty_since = None

        # Only drop truly unreadable noise; prefer instant first-frame display
        # and let subsequent frames clean up messy words in place.
        if self._para and conf < 0.50 and ratio < 0.45:
            return []

        rows = text.split("\n")
        aligned_row_confs: list[list[float] | None]
        if row_char_confs and len(row_char_confs) == len(rows):
            aligned_row_confs = list(row_char_confs)
        elif row_char_confs:
            # Cross-line hyphen stitch merged two rows: redistribute proportionally across rows
            flat = [c for rc in row_char_confs for c in rc]
            row_lens = [max(1, sum(1 for ch in r if not ch.isspace())) for r in rows]
            tot_r = sum(row_lens)
            aligned_row_confs = []
            acc_r = 0
            for rl in row_lens:
                s = min(len(flat), (acc_r * len(flat)) // tot_r) if flat else 0
                e = min(len(flat), ((acc_r + rl) * len(flat) + tot_r - 1) // tot_r) if flat else 0
                aligned_row_confs.append(flat[s:e] if e > s else None)
                acc_r += rl
        else:
            aligned_row_confs = [None] * len(rows)

        obs: list[_StreamWord] = []
        for row_idx, row in enumerate(rows):
            if self.lang == "zh" and hasattr(self.glossary, "tokenize_words"):
                row_toks = self._zh_tokens(row)
            else:
                row_toks = row.split()
            tok_confs = _slice_token_confs(row_toks, aligned_row_confs[row_idx], conf)
            first_kept_in_row = True
            for tok, w_conf in zip(row_toks, tok_confs):
                k = _word_key(tok)
                if self.lang == "zh" and k and hasattr(self.glossary, "fold_chars"):
                    k = self.glossary.fold_chars(k)
                if not (k or tok in {">>", "[__]", "[музыка]"}):
                    continue
                if self.lang == "zh":
                    tok_known = (
                        any(c.isdigit() for c in tok)
                        or (hasattr(self.glossary, "has_word") and self.glossary.has_word(tok))
                        or self.glossary.is_english(tok)
                    )
                else:
                    tok_known = _is_known_token(tok, self.glossary)
                obs.append(
                    _StreamWord(
                        surface=tok,
                        key=k,
                        conf=w_conf,
                        known=tok_known,
                        line_break_before=first_kept_in_row,
                    )
                )
                first_kept_in_row = False
        if not obs:
            return []

        # Alignment runs on keyed words only: marker tokens (`>>`, `[__]`, `[музыка]`)
        # have an empty key, can never match, and would make a line fail to align with
        # itself. They stay in `_para` / `obs` (and the transcript); `pmap` / `omap`
        # translate keyed positions back to full-list positions.
        omap = [j for j, w in enumerate(obs) if w.key]
        if not omap:
            return []
        obs_keyed = [obs[j] for j in omap]

        def _aligned():
            pm = [i for i, w in enumerate(self._para) if w.key]
            # Build combined rolling reference window: recent committed keys + active draft
            ref_committed = list(self._recent_committed)
            rk = ref_committed + [self._para[i].key for i in pm]
            if len(rk) > self.WINDOW_WORDS:
                trim = len(rk) - self.WINDOW_WORDS
                rk = rk[trim:]
                off = max(0, len(ref_committed) - trim)
                start = max(0, trim - len(ref_committed))
            else:
                off = len(ref_committed)
                start = 0
            al = self._align_tail(rk, obs_keyed, para_len=len(pm)) if rk else None
            return al, pm, off, start

        # Fuzzy semi-global tail alignment against the reference window
        alignment, pmap, para_offset_in_ref, para_start_idx = _aligned()

        # A junk tail appended on the previous frame (graphic text beside the line, e.g.
        # 打拋豬 -> 打拋豬人) makes the next clean read look like a new subtitle. If the
        # words added last frame were never seen again, retry without them.
        trimmed = False
        if alignment is None and self._para and self._last_novel > 0:
            fresh = 0
            for w in reversed(self._para[-self._last_novel:]):
                if w.seen_frames != 1:
                    break
                fresh += 1
            if 0 < fresh < len(self._para):
                saved = self._para[-fresh:]
                del self._para[-fresh:]
                alignment, pmap, para_offset_in_ref, para_start_idx = _aligned()
                if alignment is None:
                    self._para.extend(saved)
                    pmap = [i for i, w in enumerate(self._para) if w.key]
                else:
                    trimmed = True
                    self._last_novel = 0

        if alignment is not None:
            keyed_pairs, keyed_consumed = alignment
            matched_pairs = [(r, omap[o]) for r, o in keyed_pairs]
            obs_consumed = omap[keyed_consumed - 1] + 1 if keyed_consumed > 0 else 0
            # 1. Self-heal a messy low-confidence tail span in `_para` when a cleaner frame
            #    anchors on both sides (instant messy-first display, clean-up on next frame!)
            changed_draft = trimmed
            spliced = False
            first_r, first_o = matched_pairs[0]
            last_r, last_o = matched_pairs[-1]
            if (
                len(matched_pairs) >= 2
                and first_r >= para_offset_in_ref
                and last_r >= para_offset_in_ref
            ):
                p_first = pmap[para_start_idx + (first_r - para_offset_in_ref)]
                p_last = pmap[para_start_idx + (last_r - para_offset_in_ref)]
                if 0 <= p_first <= p_last < len(self._para):
                    old_span = self._para[p_first : p_last + 1]
                    new_span = obs[first_o : last_o + 1]
                    min_old_conf = min(w.conf for w in old_span)
                    min_new_conf = min(w.conf for w in new_span)
                    old_known = sum(1 for w in old_span if w.known) / float(len(old_span))
                    new_known = sum(1 for w in new_span if w.known) / float(len(new_span))
                    low_conf_heal = (
                        p_first < p_last
                        and min_old_conf < 0.72
                        and min_new_conf >= min_old_conf + 0.12
                        and new_known >= old_known
                    )
                    space_split_heal = (
                        len(new_span) > len(old_span)
                        and new_known > old_known
                        and all(w.known for w in new_span)
                        and "".join(w.key for w in old_span) == "".join(w.key for w in new_span)
                    )
                    dropped_word_heal = (
                        p_first < p_last
                        and len(new_span) > len(old_span)
                        and min_new_conf >= 0.80
                        and new_known >= old_known
                    )
                    if (low_conf_heal or space_split_heal or dropped_word_heal) and (
                        [w.surface for w in old_span] != [w.surface for w in new_span]
                    ):
                        old_counted = {w.key for w in old_span if w.counted}
                        for w in new_span:
                            if w.key in old_counted:
                                w.counted = True
                            w.seen_frames = 2
                        self._para[p_first : p_last + 1] = new_span
                        changed_draft = True
                        spliced = True

            # 2. Otherwise upgrade individual matched words near the active tail of `_para`
            #    (never mutate words buried earlier in a finished sentence!)
            if not spliced:
                tail_floor = max(0, len(self._para) - 4)
                for r_idx, o_idx in matched_pairs:
                    if r_idx >= para_offset_in_ref:
                        p_idx = pmap[para_start_idx + (r_idx - para_offset_in_ref)]
                        if tail_floor <= p_idx < len(self._para):
                            if self._maybe_upgrade(
                                self._para[p_idx],
                                obs[o_idx],
                                is_tail=(p_idx == len(self._para) - 1),
                            ):
                                changed_draft = True

            # 3. Screen rows are the authority for line breaks: every matched word in
            #    the live draft takes its "starts a screen line" mark from this frame.
            if not spliced:
                for r_idx, o_idx in matched_pairs:
                    if r_idx >= para_offset_in_ref:
                        p_idx = pmap[para_start_idx + (r_idx - para_offset_in_ref)]
                        if 0 < p_idx < len(self._para):
                            lb = obs[o_idx].line_break_before
                            if self._para[p_idx].line_break_before != lb:
                                self._para[p_idx].line_break_before = lb
                                changed_draft = True

            # 4. Append ONLY genuinely novel words strictly past the matched prefix
            novel = obs[obs_consumed:]
            if novel:
                # Filter out single-char low-confidence trailing noise before appending
                while len(novel) > 0 and len(novel[-1].key) <= 1 and not novel[-1].known and novel[-1].conf < 0.78:
                    novel.pop()

            if not novel and not changed_draft:
                # Nothing visually changed — only harvest stabilized words for the dictionary
                dict_words = self._harvest_stable_dict_words()
                if dict_words:
                    return [StreamUpdate("dict_only", "", dict_words)]
                return []

            # Allow messy words onto the live screen immediately; only skip pure non-word specks
            if novel and max(w.conf for w in novel) < 0.55 and not any(w.known for w in novel):
                return []

            self._para.extend(novel)
            self._last_novel = len(novel)
            return self._emit_after_append()

        # No overlap with active stream -> distinct new subtitle / scene / speaker!
        updates: list[StreamUpdate] = []
        if self._para:
            # Silently flush any remaining stable words from the finished paragraph
            flushed = self._flush_all_dict_words()
            if flushed:
                updates.append(StreamUpdate("dict_only", "", flushed))
            # Repeat window = the entry just finished only (rolling captions re-show the
            # previous line; anything older that re-appears is a real repeat / rewind).
            self._recent_committed.clear()
            for w in self._para:
                if w.key:
                    self._recent_committed.append(w.key)
            self._para.clear()
            self._has_live_ui_entry = False

        self._para.extend(obs)
        self._last_novel = 0
        dict_words = self._harvest_stable_dict_words()
        self._has_live_ui_entry = True
        updates.append(StreamUpdate("new", self._render_para(), dict_words))
        return updates

    # -- alignment & upgrading -----------------------------------------------
    def _align_tail(
        self,
        ref_keys: list[str],
        obs: list[_StreamWord],
        para_len: int = 0,
    ) -> tuple[list[tuple[int, int]], int] | None:
        """Semi-global DP matching a suffix/subrange of `ref_keys` to a prefix of `obs`.

        Returns `(matched_pairs, obs_consumed_count)` or `None` if unrelated.
        """
        m = len(ref_keys)
        n = len(obs)
        if m == 0 or n == 0:
            return None

        obs_keys = [w.key for w in obs]
        NEG = -1e9
        GAP_REF = -1.6   # word dropped from obs
        GAP_OBS = -1.6   # stray extra word inserted in obs

        # dp[i][j] = best alignment score ending at ref_keys[i-1], obs_keys[j-1]
        # Free start anywhere in ref_keys (dp[i][0] = 0), small penalty for skipping
        # 1-2 clipped leading tokens in obs.
        dp = [[NEG] * (n + 1) for _ in range(m + 1)]
        bt = [[0] * (n + 1) for _ in range(m + 1)]  # 0=stop, 1=diag, 2=up(skip ref), 3=left(skip obs)

        for i in range(m + 1):
            dp[i][0] = 0.0
            if n >= 1:
                dp[i][1] = -1.2  # 1 clipped leading word in obs
            if n >= 2:
                dp[i][2] = -2.6  # 2 clipped leading words in obs
            if n >= 3 and self.lang == "zh":
                dp[i][3] = -4.0  # 3 junk leading tokens (stray glyphs / graphic text) in obs

        for i in range(1, m + 1):
            rk = ref_keys[i - 1]
            is_ref_end = (i == m)
            for j in range(1, n + 1):
                ok = obs_keys[j - 1]
                sc = _words_match_score(rk, ok, allow_prefix=is_ref_end)
                best = dp[i - 1][j - 1] + sc
                move = 1
                up = dp[i - 1][j] + GAP_REF
                if up > best:
                    best = up
                    move = 2
                left = dp[i][j - 1] + GAP_OBS
                if left > best:
                    best = left
                    move = 3
                # 1-to-2 split (`Этону` -> `Это Ну`) and 2-to-1 merge (`Это Ну` -> `Этону`)
                if j >= 2:
                    sc_sp = _words_match_score(
                        rk, obs_keys[j - 2] + ok, allow_prefix=is_ref_end
                    )
                    if sc_sp > 0:
                        sp = dp[i - 1][j - 2] + sc_sp - 0.1
                        if sp > best:
                            best = sp
                            move = 4
                if i >= 2:
                    sc_mg = _words_match_score(
                        ref_keys[i - 2] + rk, ok, allow_prefix=is_ref_end
                    )
                    if sc_mg > 0:
                        mg = dp[i - 2][j - 1] + sc_mg - 0.1
                        if mg > best:
                            best = mg
                            move = 5
                if best > dp[i][j]:
                    dp[i][j] = best
                    bt[i][j] = move

        # Candidate end positions:
        #   1) Reaching the tail of ref (i in {m, m-1}, allowing 1 trailing draft glitch) -> rolling extension
        #   2) Consuming all of obs (j == n) anywhere inside ref -> complete containment / flicker re-read
        best_score = NEG
        best_pos: tuple[int, int] | None = None

        # Check tail-of-ref endpoints (rolling extension or full match)
        for i in range(max(1, m - 1), m + 1):
            # Slight bonus for aligning all the way to the very last ref word
            end_bonus = 0.5 if i == m else 0.0
            for j in range(1, n + 1):
                s = dp[i][j] + end_bonus
                if s > best_score:
                    best_score = s
                    best_pos = (i, j)

        # Check full-obs containment anywhere in ref (e.g. a shorter top-line flicker)
        for i in range(1, m + 1):
            s = dp[i][n]
            if s > best_score:
                best_score = s
                best_pos = (i, n)

        if best_pos is None or best_score < 2.4:
            return None

        # Backtrack to verify real matched words & character mass
        ei, ej = best_pos
        i, j = ei, ej
        pairs: list[tuple[int, int]] = []
        matched_chars = 0
        while i > 0 and j > 0 and bt[i][j] != 0:
            mv = bt[i][j]
            if mv == 1:
                rk, ok = ref_keys[i - 1], obs_keys[j - 1]
                if _words_match_score(rk, ok, allow_prefix=(i == m)) > 0:
                    pairs.append((i - 1, j - 1))
                    matched_chars += min(len(rk), len(ok))
                i -= 1
                j -= 1
            elif mv == 4 and j >= 2:
                rk = ref_keys[i - 1]
                ok2 = obs_keys[j - 2] + obs_keys[j - 1]
                pairs.append((i - 1, j - 1))
                pairs.append((i - 1, j - 2))
                matched_chars += min(len(rk), len(ok2))
                i -= 1
                j -= 2
            elif mv == 5 and i >= 2:
                rk2 = ref_keys[i - 2] + ref_keys[i - 1]
                ok = obs_keys[j - 1]
                pairs.append((i - 1, j - 1))
                pairs.append((i - 2, j - 1))
                matched_chars += min(len(rk2), len(ok))
                i -= 2
                j -= 1
            elif mv == 2:
                i -= 1
            else:
                j -= 1

        pairs.reverse()
        if not pairs:
            return None

        # Guard against coincidental 1-word overlap between two unrelated block subtitles
        # (e.g. "Это возможно." followed by "Возможно, мы подождем...").
        # Require >= 2 matched words totaling >= 6 chars (or >= 2 CJK chars in zh),
        # unless the active draft itself is just 1 word long.
        min_chars = 2 if self.lang == "zh" else 6
        n_matched = len(pairs)
        if n_matched == 1:
            r0, o0 = pairs[0]
            single_draft = (para_len == 1 or m == 1) and r0 == m - 1 and o0 == 0
            exact_single_repeat = single_draft and n == 1 and ref_keys[r0] == obs_keys[o0]
            if not (exact_single_repeat or (single_draft and matched_chars >= (1 if self.lang == "zh" else 3))):
                return None
        elif matched_chars < min_chars:
            return None

        # For full-obs containment strictly BEFORE the end of ref (mid-sentence echo like
        # "будет выглядеть?" echoing earlier words in a long sentence), require >= 3 words
        # so distinct short follow-up questions are never swallowed or spliced mid-sentence!
        if ej == n and ei < m - 1 and n_matched < 3:
            return None

        # If obs had leading unaligned words (skip > 0), demand stronger anchor
        # so an unrelated sentence sharing one common word doesn't falsely align.
        first_obs = pairs[0][1]
        # Chinese: a few stray leading tokens (一, 小, 2, a card's 優勝獎) glued onto an
        # otherwise strongly matching line must not split it into a new entry.
        if (
            self.lang == "zh"
            and 1 <= first_obs <= 3
            and n_matched >= 2
            and matched_chars >= 3
            and n_matched >= 0.6 * (n - first_obs)   # the rest of the line, not 2 shared words
        ):
            return pairs, ej
        if first_obs >= 2 and (n_matched < 3 or matched_chars < 9):
            return None
        if first_obs == 1 and (n_matched < 2 or matched_chars < 7):
            # Exception: 1-word clip on a single long word (>= 7 chars)
            if not (n_matched == 1 and matched_chars >= 7 and pairs[0][0] == m - 1):
                return None

        return pairs, ej

    @staticmethod
    def _maybe_upgrade(dst: _StreamWord, src: _StreamWord, is_tail: bool) -> bool:
        """Upgrade a live draft word in place when `src` is a cleaner/completed reading."""
        dst.seen_frames += 1
        if dst.surface == src.surface:
            dst.conf = max(dst.conf, src.conf)
            return False

        # Trailing half-typed word finished typing (exact or 1-typo prefix:
        # `ами` -> `аминь»`, `зоб` -> `заботится`, `псалог` -> `псалом-ответ.`)
        if is_tail and dst.key and len(src.key) > len(dst.key):
            exact_pref = src.key.startswith(dst.key)
            fuzzy_pref = (
                len(dst.key) >= 3
                and edit_distance(dst.key, src.key[: len(dst.key)], 1) <= 1
            )
            if (exact_pref or fuzzy_pref) and (
                src.known or (not dst.known) or src.conf >= dst.conf - 0.05
            ):
                dst.surface = src.surface
                dst.key = src.key
                dst.conf = src.conf
                dst.known = src.known
                return True

        # Upgrade unknown/garbled word to a known dictionary word (`Йисуса` -> `Иисуса`, `Диха` -> `Духа`)
        if src.known and not dst.known and src.conf >= 0.65:
            dst.surface = src.surface
            dst.key = src.key
            dst.conf = src.conf
            dst.known = True
            return True

        # Upgrade fuzzy-matched word when the newer reading is higher confidence
        # (e.g. `ест` at 0.88 -> `есть` at 0.96, `потом` -> `потому`, `Диха` -> `Духа`)
        if src.known and src.conf > dst.conf + 0.03 and (
            src.key.startswith(dst.key)
            or (min(len(src.key), len(dst.key)) >= 4 and edit_distance(src.key, dst.key, 1) <= 1)
        ):
            dst.surface = src.surface
            dst.key = src.key
            dst.conf = src.conf
            dst.known = True
            return True

        # Upgrade punctuation only on the active trailing word (never inject `?`/`.` mid-sentence!)
        if is_tail and src.key == dst.key and len(src.surface) > len(dst.surface) and src.conf >= dst.conf - 0.05:
            dst.surface = src.surface
            dst.conf = max(dst.conf, src.conf)
            return True

        return False

    # -- paragraph breaking & dictionary harvesting --------------------------
    def _emit_after_append(self) -> list[StreamUpdate]:
        """Emit live draft update, splitting cleanly into a new paragraph if long."""
        split_at = self._find_paragraph_split()
        if split_at is None:
            dict_words = self._harvest_stable_dict_words()
            action = "replace" if self._has_live_ui_entry else "new"
            self._has_live_ui_entry = True
            return [StreamUpdate(action, self._render_para(), dict_words)]

        # Split `_para` into [committed_part] + [remainder]
        head = self._para[:split_at]
        tail = self._para[split_at:]

        head_dict: list[str] = []
        self._recent_committed.clear()
        for w in head:
            if not w.counted and (w.known or w.seen_frames >= 2):
                w.counted = True
                head_dict.append(w.surface)
            if w.key:
                self._recent_committed.append(w.key)

        head_text = self._render_words(head)
        updates: list[StreamUpdate] = []
        if head_text:
            action = "replace" if self._has_live_ui_entry else "new"
            updates.append(StreamUpdate(action, head_text, head_dict))

        self._para = tail
        if self._para:
            self._para[0].line_break_before = False
            tail_dict = self._harvest_stable_dict_words()
            self._has_live_ui_entry = True
            updates.append(StreamUpdate("new", self._render_para(), tail_dict))
        else:
            self._has_live_ui_entry = False
        return updates

    def _find_paragraph_split(self) -> int | None:
        n = len(self._para)
        if n < self.PARA_SOFT_WORDS:
            return None
        # Split only where a screen line starts, so one on-screen line never spans two
        # entries. Prefer a line start right after sentence-ending punctuation.
        starts = [i for i in range(10, n) if self._para[i].line_break_before]
        for idx in reversed(starts):
            if _SENTENCE_END_RE.search(self._para[idx - 1].surface):
                return idx
        if n >= self.PARA_HARD_WORDS:
            return starts[-1] if starts else n - 4
        return None

    def _harvest_stable_dict_words(self) -> list[str]:
        """Count words that are no longer at the tentative typing edge."""
        out: list[str] = []
        n = len(self._para)
        # Words appended by the latest frame wait for a second sighting: a junk tail
        # (graphic text beside the line) gets trimmed on the next frame and must never
        # reach the dictionary. Real words are counted one append later or on flush.
        fresh_from = n - min(self._last_novel, n)
        for idx, w in enumerate(self._para):
            if w.counted:
                continue
            if idx >= fresh_from and w.seen_frames < 2:
                continue
            is_trailing = (idx == n - 1)
            # Trailing token waits until either another word follows it OR it's a high-conf known word seen >=2x
            if is_trailing:
                if w.known and w.conf >= 0.85 and w.seen_frames >= 2:
                    w.counted = True
                    out.append(w.surface)
            else:
                if w.known or w.seen_frames >= 2:
                    w.counted = True
                    out.append(w.surface)
        return out

    def _flush_all_dict_words(self) -> list[str]:
        out: list[str] = []
        for w in self._para:
            if not w.counted and (w.known or w.seen_frames >= 2):
                w.counted = True
                out.append(w.surface)
        return out

    def _render_words(self, words: list[_StreamWord]) -> str:
        if not words:
            return ""
        parts = [words[0].surface]
        for prev, w in zip(words, words[1:]):
            if w.line_break_before:
                sep = "\n"
            elif self.lang == "zh" and (
                ("\u4e00" <= prev.surface[-1] <= "\u9fff")
                or ("\u4e00" <= w.surface[0] <= "\u9fff")
            ):
                sep = ""
            else:
                sep = " "
            parts.append(sep + w.surface)
        return "".join(parts)

    def _zh_tokens(self, row: str) -> list[str]:
        """Segment a Chinese row on its traditional/variant-folded form (so 發呆 and
        發獃 segment the same way) but return the surfaces as actually read."""
        if not hasattr(self.glossary, "fold_chars"):
            return self.glossary.tokenize_words(row)
        folded = self.glossary.fold_chars(row)
        out: list[str] = []
        i = 0
        for tok in self.glossary.tokenize_words(folded):
            while i < len(row) and row[i].isspace():
                i += 1
            out.append(row[i : i + len(tok)])
            i += len(tok)
        return out

    def _render_para(self) -> str:
        return self._render_words(self._para)
