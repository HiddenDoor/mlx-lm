# Copyright © 2026 Apple Inc.

import itertools
import unittest

from mlx_lm.repeat_stop import SPAN, TIMES, RepeatStop

OPEN, CLOSE = 1, 2
# A closing marker written as ordinary tokens.
SPELLED_CLOSE = [3, 4]
WORDS = {OPEN: "<call>", CLOSE: "</call>", 3: "</ca", 4: "ll>"}


def text(tokens):
    return "".join(WORDS.get(t, f" {t}") for t in tokens)


def cut(tokens, prompt=(), markers=("<call>", "</call>")):
    """(tokens written when the reply is cut, tokens kept), or None."""
    rule = RepeatStop(*markers, text(prompt))
    for n, token in enumerate(tokens, 1):
        keep = rule.add(token, text([token]))
        if keep is not None:
            return n, keep
    return None


class TestRepeatStop(unittest.TestCase):
    def setUp(self):
        # Tokens that never repeat unless a test repeats them.
        self.new = itertools.count(1000)

    def some(self, n):
        return [next(self.new) for _ in range(n)]

    def copies(self, copy, times=TIMES):
        """The same passage several times, a new token after each."""
        return [t for _ in range(times) for t in [*copy, next(self.new)]]

    def call(self, n=3):
        return [OPEN, *self.some(n), CLOSE]

    def test_fifth_copy_cuts_and_the_first_is_kept(self):
        before, copy = self.some(30), self.some(250)
        written, kept = cut(before + copy * 7)
        self.assertEqual(written, 30 + 250 * (TIMES - 1) + SPAN)
        self.assertEqual(kept, 280)
        self.assertIsNone(cut(before + copy * (TIMES - 1)))

    def test_copies_can_be_apart_but_not_shorter(self):
        copy = self.some(SPAN)
        self.assertEqual(cut(self.copies(copy))[1], SPAN + 1)
        self.assertIsNone(cut(self.copies(copy[1:])))

    def test_no_half_call_is_kept(self):
        first = self.call()
        reply = [*first, OPEN, *self.copies(self.some(SPAN))]
        self.assertEqual(cut(reply)[1], len(first))

    def test_no_call_is_lost_only_copies(self):
        # Neighboring calls share their closing and opening text, so the
        # repeated passage starts inside the call before.
        shared = self.some(20)
        first, a, b = (
            [OPEN, *shared, *self.some(SPAN), *shared, CLOSE] for _ in range(3)
        )
        self.assertEqual(cut(first + (a + b) * 7)[1], len(first + a + b))

    def test_a_new_call_among_the_copies_is_kept(self):
        copy, late = self.some(SPAN), self.call()
        start = self.copies(copy, 3) + late
        self.assertEqual(cut(start + late + self.copies(copy, 2))[1], len(start))

    def test_a_marker_written_as_ordinary_tokens_counts(self):
        copy, late = self.some(SPAN), [OPEN, *self.some(3), *SPELLED_CLOSE]
        start = self.copies(copy, 3) + late
        self.assertEqual(cut(start + self.copies(copy, 2))[1], len(start))

    def test_an_opening_marker_inside_a_call_does_not_start_one(self):
        # Two different calls that both end in the same text after a marker.
        copy, end = self.some(SPAN), [OPEN, *self.some(2), CLOSE]
        first, other = ([OPEN, *self.some(2), *end] for _ in range(2))
        start = first + self.copies(copy, 3) + other
        self.assertEqual(cut(start + self.copies(copy, 2))[1], len(start))

    def test_a_closing_marker_without_a_call_is_not_a_call(self):
        self.assertEqual(cut([CLOSE] * 200), (SPAN + TIMES - 1, 1))

    def test_a_reply_that_starts_inside_a_call_from_the_prompt(self):
        prompt = [*self.call(), *self.some(5), OPEN, *self.some(4)]
        self.assertEqual(cut(self.copies(self.some(SPAN)), prompt)[1], 0)
        rest, copy = [*self.some(3), CLOSE], self.some(SPAN)
        self.assertEqual(cut(rest + self.copies(copy), prompt)[1], len(rest) + SPAN + 1)

    def test_repeats_in_the_prompt_do_not_count(self):
        self.assertEqual(cut([7] * 200, [OPEN, *[7] * 200]), (SPAN + TIMES - 1, 0))

    def test_a_tokenizer_without_tool_calls(self):
        copies = self.copies(self.some(SPAN))
        self.assertEqual(cut(copies, markers=("", ""))[1], SPAN + 1)


if __name__ == "__main__":
    unittest.main()
