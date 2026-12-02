"""Efficiency regression guards for the beam-search allocation shapes.

Each test aligns a reduced-scale variant of the pathological cases from
``benchmarks/bench_error_align.py`` and asserts a ceiling on Python-allocated
memory (``tracemalloc``) around the ``error_align`` call.

Why tracemalloc and not wall time or peak RSS:

- Wall time and RSS vary with CI runner load, platform, and interpreter; they flake.
- tracemalloc counts Python object allocations deterministically on every machine.
- The guarded regression classes (matrices converted to Python lists of Python
  ints; unbounded finished-path retention; per-expansion history copies) allocate
  gigabytes at benchmark scale. At the reduced scale used here, a regression
  still allocates several times the ceiling, while correct code stays far below.

Full-scale measurements, including the pre-fix numbers, live in the benchmark::

    poetry run python benchmarks/bench_error_align.py --case all --runs 3
"""

import random
import tracemalloc

from error_align import error_align

CONSONANTS = "bcdfghklmnprstvz"
VOWELS = "aeiou"

# Reduced scale: the guarded allocations are quadratic in the span size, so a
# 150-word reference keeps each test well under a second while a regression
# still exceeds the ceilings below by a comfortable multiple.
REF_WORDS = 150


def _pseudo_words(rng: random.Random, count: int, exclude: set[str]) -> list[str]:
    """Generate unique pseudo-words of alternating consonants and vowels.

    The words share the character alphabet with regular text but never equal
    any word in the exclude set, so word-level matches are absent by design.
    """
    words: list[str] = []
    while len(words) < count:
        length = rng.randint(4, 8)
        word = "".join(rng.choice(CONSONANTS) if i % 2 == 0 else rng.choice(VOWELS) for i in range(length))
        if word not in exclude:
            words.append(word)
            exclude.add(word)
    return words


def _make_pair(name: str) -> tuple[str, str]:
    """Generate the (ref, hyp) pair for a pathological case at reduced scale.

    Mirrors ``benchmarks.bench_error_align.make_case``: the same seeded recipe
    and shapes, with 150 reference words instead of 500.
    """
    rng = random.Random(1234)
    ref_words = _pseudo_words(rng, REF_WORDS, set())
    ref = " ".join(ref_words)

    if name == "rewrite":
        hyp_words = _pseudo_words(rng, REF_WORDS, set(ref_words))
        return ref, " ".join(hyp_words)

    if name == "repeat3x":
        cycle = _pseudo_words(rng, 5, set(ref_words))
        return ref, " ".join(cycle[i % len(cycle)] for i in range(3 * REF_WORDS))

    if name == "garbage3x":
        hyp_words = _pseudo_words(rng, 3 * REF_WORDS, set(ref_words))
        return ref, " ".join(hyp_words)

    raise ValueError(f"Unknown case: {name}.")


def _peak_python_allocations(ref: str, hyp: str) -> int:
    """Run one alignment under tracemalloc and return the peak traced memory in bytes."""
    tracemalloc.start()
    alignments = error_align(ref, hyp)
    assert alignments, "Expected a non-empty alignment."
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def test_full_rewrite_allocations_stay_bounded():
    """Guard: the character-level distance matrices stay C++-resident.

    A same-length anchor-free rewrite sends the whole span to the character-level
    beam search. The pre-fix code converted the distance and backtrace matrices
    to Python lists of Python ints (~48 bytes per cell), which dominated memory
    use. Correct code keeps them in C++ and stays far below the ceiling.
    """
    ref, hyp = _make_pair("rewrite")
    assert _peak_python_allocations(ref, hyp) < 32 * 1024**2  # fixed code peaks at ~5 MB


def test_repeated_tokens_allocations_stay_bounded():
    """Guard: beam-search finished paths stay bounded and path history is shared, not copied.

    A 3x repeated-token hypothesis with no word-level anchors exercised the
    pre-fix defects directly: every beam expansion deep-copied the path's
    segment history, and finished paths were never pruned. Correct code shares
    the history copy-on-append and keeps only the best finished path.
    """
    ref, hyp = _make_pair("repeat3x")
    assert _peak_python_allocations(ref, hyp) < 256 * 1024**2  # fixed code peaks at ~99 MB


def test_unmatchable_garbage_allocations_stay_bounded():
    """Guard: maximally disjoint spans keep the alignment within the same ceilings.

    A 3x hypothesis of unique unmatchable tokens creates one large insert-heavy
    span; it must not allocate more Python memory than the other shapes.
    """
    ref, hyp = _make_pair("garbage3x")
    assert _peak_python_allocations(ref, hyp) < 64 * 1024**2  # fixed code peaks at ~9 MB
