# Copyright © 2026 Apple Inc.

from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

SPAN = 100
TIMES = 5


class RepeatStop:
    """Decide, while a reply is being written, that it is only repeating itself.

    Give it each token as it is written, with its text. Once the same ``SPAN``
    tokens have been written ``TIMES`` times, it answers with how many of the
    reply's tokens to keep: up to where the second copy starts, or later, to the
    end of the last tool call that hadn't been written before. So no tool call is
    lost, and half a call is never left behind. Copies written before that last
    new call stay.

    ``call_open`` and ``call_close`` mark one tool call, empty for a tokenizer
    without tool calls. They are looked for in the text, as the server does when
    it reads the calls. ``prompt`` is the text the reply's own turn starts with.
    If it ends inside a tool call, a cut in that call keeps nothing.
    """

    def __init__(self, call_open: str = "", call_close: str = "", prompt: str = ""):
        self.call_open = call_open
        self.call_close = call_close
        self.tokens: List[int] = []
        self._starts: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        self._text = ""
        # How long the text is after each token.
        self._ends: List[int] = []
        # Where to look for the next marker, and where the open call starts.
        self._from = 0
        self._opened: Optional[int] = None
        # What the prompt already holds of the open call.
        self._given = ""
        self._calls: Set[str] = set()
        # The tokens each closed call spans.
        self._closed: List[Tuple[int, int]] = []
        self._new_call_end = 0
        if call_open:
            opened = prompt.rfind(call_open)
            if opened > prompt.rfind(call_close):
                self._opened = 0
                self._given = prompt[opened:]

    def add(self, token: int, text: str) -> Optional[int]:
        self.tokens.append(token)
        self._text += text
        self._ends.append(len(self._text))
        if self.call_open:
            self._find_calls()
        start = len(self.tokens) - SPAN
        if start < 0:
            return None
        starts = self._starts[tuple(self.tokens[start:])]
        starts.append(start)
        if len(starts) != TIMES:
            return None
        return max(self._before_open_call(starts[1]), self._new_call_end)

    def _find_calls(self):
        while True:
            marker = self.call_open if self._opened is None else self.call_close
            at = self._text.find(marker, self._from)
            if at < 0:
                # The marker may have begun at the end of the text.
                self._from = max(self._from, len(self._text) - len(marker) + 1)
                return
            self._from = at + len(marker)
            if self._opened is None:
                self._opened = at
                continue
            call = self._given + self._text[self._opened : self._from]
            end = bisect_left(self._ends, self._from) + 1
            self._closed.append((self._tokens_before(self._opened), end))
            if call not in self._calls:
                self._calls.add(call)
                self._new_call_end = end
            self._opened, self._given = None, ""

    def _tokens_before(self, position: int) -> int:
        """How many tokens end at or before this place in the text."""
        return bisect_right(self._ends, position)

    def _before_open_call(self, keep: int) -> int:
        if self._opened is not None:
            keep = min(keep, self._tokens_before(self._opened))
        for opened, closed in self._closed:
            if opened < keep < closed:
                return opened
        return keep
