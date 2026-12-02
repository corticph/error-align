import pytest
from typeguard import suppress_type_checks

from error_align import error_align
from error_align._cpp_beam_search import error_align_beam_search as cpp_error_align_beam_search
from error_align._cpp_edit_distance import (
    compute_error_align_distance_matrix as cpp_compute_error_align_distance_matrix,
)
from error_align._cpp_edit_distance import (
    compute_levenshtein_distance_matrix as cpp_compute_levenshtein_distance_matrix,
)
from error_align.backtrace_graph import BacktraceGraph
from error_align.beam_search import _cpp_path_to_py_path
from error_align.beam_search import error_align_beam_search as python_error_align_beam_search
from error_align.edit_distance import compute_error_align_distance_matrix, compute_levenshtein_distance_matrix
from error_align.error_align import get_rapidfuzz_match_indices, prepare_graph_metadata
from error_align.graph_metadata import SubgraphMetadata
from error_align.utils import (
    Alignment,
    OpType,
    basic_normalizer,
    categorize_char,
    ensure_length_preservation,
    is_consonant,
    is_vowel,
)


@pytest.mark.parametrize("word_level_method", ["rapidfuzz", "unambiguous"])
def test_error_align(word_level_method: str) -> None:
    """Test error alignment for an example including all substitution types."""

    ref = "This is a substitution test deleted."
    hyp = "Inserted this is a contribution test."

    alignments = error_align(ref, hyp, word_level_method=word_level_method)
    expected_ops = [
        OpType.INSERT,  # Inserted
        OpType.MATCH,  # This
        OpType.MATCH,  # is
        OpType.MATCH,  # a
        OpType.SUBSTITUTE,  # contribution -> substitution
        OpType.MATCH,  # test
        OpType.DELETE,  # deleted
    ]

    for op, alignment in zip(expected_ops, alignments, strict=True):
        assert alignment.op_type == op


@pytest.mark.parametrize(
    ("ref_norm", "hyp_norm", "expected"),
    [
        # Replace: equal lengths, only the differing token is excluded.
        (["this", "is", "a", "test"], ["this", "is", "a", "pest"], [(0, 0), (1, 1), (2, 2)]),
        # Insertion: hyp longer; "b" stays matched at (hyp=2, ref=1).
        (["a", "b"], ["a", "x", "b"], [(0, 0), (2, 1)]),
        # Deletion: ref longer; "c" stays matched at (hyp=1, ref=2).
        (["a", "b", "c"], ["a", "c"], [(0, 0), (1, 2)]),
    ],
)
def test_get_rapidfuzz_match_indices(ref_norm: list[str], hyp_norm: list[str], expected: list[tuple[int, int]]) -> None:
    """Match indices are inferred as the complement of rapidfuzz edit ops, in (hyp_idx, ref_idx) order."""

    assert get_rapidfuzz_match_indices(ref_norm, hyp_norm) == expected


def test_error_align_unknown_word_level_method() -> None:
    """An unknown word-level method raises a clear error."""

    with pytest.raises(ValueError, match="Unknown word_level_method"):
        error_align("a b c", "a x c", word_level_method="nonsense")


def test_beam_search_cpp_vs_python() -> None:
    """Test that the C++ and Python beam search implementations produce the same results."""

    ref = "This is a substitution test deleted."
    hyp = "Inserted this is a contribution test."

    graph_metadata = prepare_graph_metadata(ref, hyp)
    subgraph_metadata = SubgraphMetadata(
        ref_raw=graph_metadata.ref_raw,
        hyp_raw=graph_metadata.hyp_raw,
        ref_token_matches=graph_metadata.ref_token_matches,
        hyp_token_matches=graph_metadata.hyp_token_matches,
        ref_norm=graph_metadata.ref_norm,
        hyp_norm=graph_metadata.hyp_norm,
    )

    path_cpp = cpp_error_align_beam_search(src=subgraph_metadata)
    path_cpp_converted = _cpp_path_to_py_path(path_cpp)
    path_python = python_error_align_beam_search(src=subgraph_metadata)

    assert path_cpp_converted.open_cost == path_python.open_cost
    assert path_cpp_converted.closed_cost == path_python.closed_cost
    assert path_cpp_converted.cost == path_python.cost
    assert path_cpp_converted.norm_cost == path_python.norm_cost
    assert path_cpp_converted.sort_id == path_python.sort_id


def test_error_align_identical() -> None:
    """Test error alignment for full match."""

    ref = "This is a test."
    hyp = "This is a test."

    alignments = error_align(ref, hyp)

    for alignment in alignments:
        assert alignment.op_type == OpType.MATCH


def test_partial_substitution_and_insertion() -> None:
    """Test error alignment for partial substitutions and insertions with compound markers."""

    ref = "test"
    hyp = "testpartial"

    alignments = error_align(ref, hyp)

    assert len(alignments) == 2
    assert alignments[0].op_type == OpType.SUBSTITUTE
    assert alignments[0].left_compound is False
    assert alignments[0].right_compound is True
    assert alignments[1].op_type == OpType.INSERT
    assert alignments[1].left_compound is True
    assert alignments[1].right_compound is False


def test_categorize_char() -> None:
    """Test character categorization."""

    assert categorize_char("<") == 0  # Delimiters
    assert categorize_char("b") == 1  # Consonants
    assert categorize_char("a") == 2  # Vowels
    assert categorize_char("'") == 3  # Unvoiced characters


def test_representations() -> None:
    """Test the string representation of Alignment objects."""

    # Test DELETE operation
    delete_alignment = error_align("deleted", "")[0]
    assert repr(delete_alignment) == 'Alignment(DELETE: "deleted")'

    # Test INSERT operation with compound markers
    insert_alignment = error_align("", "inserted")[0]
    assert repr(insert_alignment) == 'Alignment(INSERT: "inserted")'

    # Test SUBSTITUTE operation with compound markers
    substitute_alignment = error_align("substitution", "substitutiontesting")[0]
    assert substitute_alignment.left_compound is False
    assert substitute_alignment.right_compound is True
    assert repr(substitute_alignment) == 'Alignment(SUBSTITUTE: "substitution"- -> "substitution")'

    # Test MATCH operation without compound markers
    match_alignment = error_align("test", "test")[0]
    assert repr(match_alignment) == 'Alignment(MATCH: "test" == "test")'


@suppress_type_checks
def test_input_type_checks() -> None:
    """Test input type checks for ErrorAlign class."""

    try:
        _ = error_align(ref=123, hyp="valid")  # type: ignore
    except TypeError as e:
        assert str(e) == "Reference sequence must be a string."

    try:
        _ = error_align(ref="valid", hyp=456)  # type: ignore
    except TypeError as e:
        assert str(e) == "Hypothesis sequence must be a string."


def test_backtrace_graph() -> None:
    """Test backtrace graph generation."""

    ref = "This is a test."
    hyp = "This is a pest."

    # Create ErrorAlign instance and generate backtrace graph.
    graph_metadata = prepare_graph_metadata(ref, hyp)
    subgraph_metadata = SubgraphMetadata(
        ref_raw=graph_metadata.ref_raw,
        hyp_raw=graph_metadata.hyp_raw,
        ref_token_matches=graph_metadata.ref_token_matches,
        hyp_token_matches=graph_metadata.hyp_token_matches,
        ref_norm=graph_metadata.ref_norm,
        hyp_norm=graph_metadata.hyp_norm,
    )
    backtrace_matrix = compute_error_align_distance_matrix(
        subgraph_metadata.ref,
        subgraph_metadata.hyp,
        backtrace=True,
    )
    graph = BacktraceGraph(backtrace_matrix)

    # Check basic properties of the graph.
    assert isinstance(graph.get_path(), list)
    assert isinstance(graph.get_path(sample=True), list)
    for index in graph._iter_topological_order():
        assert isinstance(index, tuple)


# Ref/hyp pairs shared by the C++ matrix tests: parity, indexing, and graph consumption.
# Covers code-point strings, token lists, embedded token forms, all UTF-8 byte widths,
# and degenerate shapes (empty sides, single tokens, prefixes, disjoint texts).
CPP_MATRIX_PAIRS = [
    pytest.param("kitten", "sitting", id="classic-levenshtein"),
    pytest.param("This is a substitution test deleted.", "Inserted this is a contribution test.", id="sentence"),
    pytest.param("<hello>", "<hallo>", id="embedded-tokens"),
    pytest.param("abc", "", id="all-deletes"),
    pytest.param("", "abc", id="all-inserts"),
    pytest.param("", "", id="both-empty"),
    pytest.param("a", "b", id="single-substitution"),
    pytest.param("abcd", "wxyz", id="disjoint-same-length"),
    pytest.param("abc", "abcdef", id="prefix"),
    pytest.param("héllo wörld", "hello world", id="utf8-2byte"),
    pytest.param("日本語のテスト", "日本語テスト", id="utf8-3byte"),
    pytest.param("hi 🙂", "hi 🙃", id="utf8-4byte"),
    pytest.param(["This", "is"], ["this", "be"], id="token-lists"),
]

# Sentence-level pairs for the BacktraceGraph consumption test; kept non-empty so the
# graph-building path itself stays exercised (matrix-level degenerates live above).
CPP_GRAPH_PAIRS = [
    pytest.param("This is a substitution test deleted.", "Inserted this is a contribution test.", id="mixed-ops"),
    pytest.param("the cat sat on the mat", "the cat sat on a mat", id="mostly-matches"),
    pytest.param("one two three", "four five six", id="no-matches"),
    pytest.param("same words same words", "same words same words", id="identical"),
    pytest.param("héllo wörld wide", "hello world wide", id="utf8-2byte"),
    pytest.param("hello world", "hello", id="pure-deletes"),
]


@pytest.mark.parametrize(("ref", "hyp"), CPP_MATRIX_PAIRS)
def test_distance_matrix_cpp_vs_python(ref: str | list[str], hyp: str | list[str]) -> None:
    """Test that the C++ distance matrices match the pure-Python reference."""

    for cpp_func, py_func in (
        (cpp_compute_levenshtein_distance_matrix, compute_levenshtein_distance_matrix),
        (cpp_compute_error_align_distance_matrix, compute_error_align_distance_matrix),
    ):
        cpp_score = cpp_func(ref, hyp, backtrace=False).tolist()
        py_score = py_func(ref, hyp, backtrace=False)
        assert cpp_score == py_score

        cpp_backtrace = cpp_func(ref, hyp, backtrace=True).tolist()
        py_backtrace = py_func(ref, hyp, backtrace=True)
        assert cpp_backtrace == py_backtrace


@pytest.mark.parametrize(("ref", "hyp"), CPP_MATRIX_PAIRS)
def test_cpp_matrix_indexing(ref: str | list[str], hyp: str | list[str]) -> None:
    """Test that the C++ matrix objects support list-like nested indexing."""

    matrix = cpp_compute_error_align_distance_matrix(ref, hyp, backtrace=True)
    assert len(matrix) == len(hyp) + 1
    assert len(matrix[0]) == len(ref) + 1
    assert isinstance(matrix[0][0], int)
    assert matrix[-1][-1] == matrix[len(matrix) - 1][len(matrix[0]) - 1]

    with pytest.raises(IndexError):
        _ = matrix[len(matrix)]
    with pytest.raises(IndexError):
        _ = matrix[0][len(matrix[0])]

    rows = matrix.tolist()
    assert len(rows) == len(hyp) + 1
    assert all(isinstance(value, int) for row in rows for value in row)
    if len(matrix) > 1 and len(matrix[0]) > 2:
        assert rows[1][2] == matrix[1][2]


@pytest.mark.parametrize(("ref", "hyp"), CPP_GRAPH_PAIRS)
def test_backtrace_graph_with_cpp_matrix(ref: str, hyp: str) -> None:
    """Test that BacktraceGraph consumes the C++-resident backtrace matrix like a list of lists."""

    graph_metadata = prepare_graph_metadata(ref, hyp)
    ref_embedded = "".join(f"<{t}>" for t in graph_metadata.ref_norm)
    hyp_embedded = "".join(f"<{t}>" for t in graph_metadata.hyp_norm)

    cpp_matrix = cpp_compute_error_align_distance_matrix(ref_embedded, hyp_embedded, backtrace=True)
    py_matrix = compute_error_align_distance_matrix(ref_embedded, hyp_embedded, backtrace=True)

    cpp_graph = BacktraceGraph(cpp_matrix)
    py_graph = BacktraceGraph(py_matrix)

    assert cpp_graph.get_node_set() == py_graph.get_node_set()
    assert cpp_graph.get_unambiguous_token_span_matches(ref_embedded) == py_graph.get_unambiguous_token_span_matches(
        ref_embedded
    )


def test_levenshtein_distance_matrix() -> None:
    """Test Levenshtein distance matrix computation."""

    ref = "kitten"
    hyp = "sitting"

    distance_matrix = compute_levenshtein_distance_matrix(ref, hyp)

    assert distance_matrix[-1][-1] == 3


def test_alignment_validation() -> None:
    """Test alignment validation for mismatched inputs."""

    try:
        Alignment(OpType.MATCH, ref="something", hyp=None)
        raise AssertionError("Expected ValueError for MATCH with None hyp.")
    except ValueError:
        pass

    try:
        Alignment(OpType.INSERT, ref="something", hyp=None)
        raise AssertionError("Expected ValueError for INSERT with None hyp.")
    except ValueError:
        pass

    try:
        Alignment(OpType.DELETE, ref=None, hyp="something")
        raise AssertionError("Expected ValueError for DELETE with None ref.")
    except ValueError:
        pass

    try:
        Alignment(OpType.SUBSTITUTE, ref=None, hyp="something")
        raise AssertionError("Expected ValueError for SUBSTITUTE with None ref.")
    except ValueError:
        pass


def test_alignment_representation() -> None:
    """Test the string representation of Alignment objects."""

    alignment = Alignment(OpType.MATCH, ref="test", hyp="test")
    assert repr(alignment) == 'Alignment(MATCH: "test" == "test")'

    alignment = Alignment(OpType.INSERT, ref=None, hyp="inserted")
    assert repr(alignment) == 'Alignment(INSERT: "inserted")'

    alignment = Alignment(OpType.DELETE, ref="deleted", hyp=None)
    assert repr(alignment) == 'Alignment(DELETE: "deleted")'

    alignment = Alignment(OpType.SUBSTITUTE, ref="old", hyp="new")
    assert repr(alignment) == 'Alignment(SUBSTITUTE: "new" -> "old")'


def test_normalization_guardrails() -> None:
    """Test normalization guardrails."""

    def bad_normalizer(text: str) -> str:
        return text + "_"

    normalizer = ensure_length_preservation(bad_normalizer)

    try:
        normalizer("test")
        raise AssertionError("Expected ValueError for length mismatch.")
    except ValueError:
        pass


def test_is_vowel_and_is_consonant_with_empty_unidecode() -> None:
    """Regression test: characters that unidecode to '' must return False instead of crashing."""
    # U+0300 (combining grave accent) unidecodes to an empty string
    assert is_vowel("\u0300") is False
    assert is_consonant("\u0300") is False


def test_basic_normalizer_dotted_capital_i() -> None:
    """Regression test: U+0130 (İ) must not expand length when lowercased."""
    result = basic_normalizer("İstanbul")
    assert result == "istanbul"
    assert len(result) == len("İstanbul")
