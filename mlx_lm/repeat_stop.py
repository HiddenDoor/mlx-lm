# Copyright © 2026 Apple Inc.

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

SPAN = 100
TIMES = 5


class RepeatStop:
    """Decide, while a reply is being written, that it is only repeating itself.

    Give it each token as it is written. Once the same ``SPAN`` tokens have been
    written ``TIMES`` times, it answers with how many of the reply's tokens to
    keep: up to where the second copy starts, or later, to the end of the last
    tool call that hadn't been written before. So no tool call is lost, and half
    a call is never left behind. Copies written before that last new call stay.

    ``call_open`` and ``call_close`` are the tokens that mark one tool call,
    empty for a tokenizer without tool calls. ``prompt`` is the start of the
    reply's own turn. If it ends inside a tool call, the reply starts there too,
    and a cut in that call keeps nothing.
    """

    def __init__(
        self,
        prompt: List[int],
        call_open: Sequence[int] = (),
        call_close: Sequence[int] = (),
    ):
        self.call_open = list(call_open)
        self.call_close = list(call_close)
        self.tokens: List[int] = []
        self._starts: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        self._calls: Set[Tuple[int, ...]] = set()
        self._new_call_end = 0
        self._given = 0
        opened = _rfind(prompt, self.call_open)
        if opened > _rfind(prompt, self.call_close):
            for token in prompt[opened:]:
                self.add(token)
            self._given = len(self.tokens)

    def add(self, token: int) -> Optional[int]:
        self.tokens.append(token)
        if self.call_close and self.tokens[-len(self.call_close) :] == self.call_close:
            opened = _rfind(self.tokens, self.call_open)
            closed = _rfind(self.tokens[:-1], self.call_close)
            call = tuple(self.tokens[opened:])
            if opened > closed and call not in self._calls:
                self._calls.add(call)
                self._new_call_end = len(self.tokens)
        start = len(self.tokens) - SPAN
        if start < 0:
            return None
        starts = self._starts[tuple(self.tokens[start:])]
        starts.append(start)
        if len(starts) != TIMES:
            return None
        keep = max(self._before_open_call(starts[1]), self._new_call_end)
        return max(keep - self._given, 0)

    @property
    def written(self) -> int:
        return len(self.tokens) - self._given

    def _before_open_call(self, keep: int) -> int:
        opened = _rfind(self.tokens[:keep], self.call_open)
        closed = _rfind(self.tokens[:keep], self.call_close)
        return opened if opened > closed else keep


def _rfind(tokens: List[int], marker: List[int]) -> int:
    """Where the last ``marker`` in ``tokens`` starts, or -1."""
    n = len(marker)
    if n == 0:
        return -1
    starts = range(len(tokens) - n, -1, -1)
    return next((i for i in starts if tokens[i : i + n] == marker), -1)
