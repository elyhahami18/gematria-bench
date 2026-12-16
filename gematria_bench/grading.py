"""Grading rule used for all reported results.

Parsed answer = the first integer in the reply, after removing commas between digits.
A reply is correct if the parsed answer equals the gold sum. Replies with no integer are wrong.
"""
import re

INT = r"\d[\d,]*"


def ints(s):
    return [int(x.replace(",", "")) for x in re.findall(INT, s or "")]


def parse_answer(s):
    v = ints(s)
    return v[0] if v else None


def is_correct(s, gold):
    return parse_answer(s) == gold


def wilson(k, n, z=1.96):
    """95% Wilson score interval, returned as fractions in [0, 1]."""
    import math
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
