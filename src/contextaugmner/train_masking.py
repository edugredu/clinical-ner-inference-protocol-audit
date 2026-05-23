from __future__ import annotations


def find_subsequence(sequence: list[int], pattern: list[int]) -> int:
    if not pattern:
        return -1
    end = len(sequence) - len(pattern) + 1
    for i in range(max(end, 0)):
        if sequence[i : i + len(pattern)] == pattern:
            return i
    return -1


def find_response_start_index(sequence: list[int], marker_patterns: list[list[int]]) -> int:
    for pattern in marker_patterns:
        idx = find_subsequence(sequence, pattern)
        if idx >= 0:
            return idx + len(pattern)
    return -1
