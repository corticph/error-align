#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

// --- Enums and Constants -----------------------------------------------------

enum OpType {
    MATCH = 0,
    INSERT = 1,
    DELETE = 2,
    SUBSTITUTE = 3
};

const std::unordered_set<std::string> DELIMITERS = {"<", ">"};

// --- Custom hash for std::vector<OpType> -------------------------------------

struct VectorHash {
    std::size_t operator()(const std::vector<OpType>& v) const noexcept {
        std::size_t h = 0;
        for (auto op : v) {
            h ^= std::hash<int>()(static_cast<int>(op)) + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        return h;
    }
};

// --- Hardcoded OP_TYPE_COMBO_MAP ---------------------------------------------

static const std::unordered_map<int, std::vector<OpType>> OP_TYPE_COMBO_MAP = {
    {0, {MATCH}},
    {1, {INSERT}},
    {2, {DELETE}},
    {3, {SUBSTITUTE}},
    {4, {MATCH, INSERT}},
    {5, {MATCH, DELETE}},
    {6, {MATCH, SUBSTITUTE}},
    {7, {INSERT, DELETE}},
    {8, {INSERT, SUBSTITUTE}},
    {9, {DELETE, SUBSTITUTE}},
    {10, {MATCH, INSERT, DELETE}},
    {11, {MATCH, INSERT, SUBSTITUTE}},
    {12, {MATCH, DELETE, SUBSTITUTE}},
    {13, {INSERT, DELETE, SUBSTITUTE}},
    {14, {MATCH, INSERT, DELETE, SUBSTITUTE}},
};

// Build inverse map: vector<OpType> → int
static std::unordered_map<std::vector<OpType>, int, VectorHash> build_inverse_combo_map() {
    std::unordered_map<std::vector<OpType>, int, VectorHash> inv;
    for (const auto& kv : OP_TYPE_COMBO_MAP)
        inv[kv.second] = kv.first;
    return inv;
}

static const std::unordered_map<std::vector<OpType>, int, VectorHash> OP_TYPE_COMBO_MAP_INV =
    build_inverse_combo_map();

int op_code(const std::vector<OpType>& ops) {
    auto it = OP_TYPE_COMBO_MAP_INV.find(ops);
    if (it != OP_TYPE_COMBO_MAP_INV.end())
        return it->second;
    throw std::runtime_error("Invalid op combination");
}

// --- Tokenizer for string input ----------------------------------------------

// Split UTF-8 string into individual Unicode code points
std::vector<std::string> utf8_split(const std::string& text) {
    std::vector<std::string> chars;
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        size_t char_len = 0;

        if (c < 0x80)               // 1-byte ASCII
            char_len = 1;
        else if ((c >> 5) == 0x6)   // 110xxxxx -> 2 bytes
            char_len = 2;
        else if ((c >> 4) == 0xE)   // 1110xxxx -> 3 bytes
            char_len = 3;
        else if ((c >> 3) == 0x1E)  // 11110xxx -> 4 bytes
            char_len = 4;
        else
            throw std::runtime_error("Invalid UTF-8 sequence");

        if (i + char_len > text.size())
            throw std::runtime_error("Truncated UTF-8 sequence");

        chars.emplace_back(text.substr(i, char_len));
        i += char_len;
    }
    return chars;
}

// --- Cost Functions ----------------------------------------------------------

inline std::tuple<int, int, int> get_levenshtein_values(const std::string& ref_token,
                                                         const std::string& hyp_token) {
    int diag_cost = (ref_token == hyp_token) ? 0 : 1;
    return {1, 1, diag_cost};
}

inline std::tuple<int, int, int> get_error_align_values(const std::string& ref_token,
                                                         const std::string& hyp_token) {
    int diag_cost;
    if (ref_token == hyp_token) {
        diag_cost = 0;
    } else if (DELIMITERS.count(ref_token) || DELIMITERS.count(hyp_token)) {
        diag_cost = 3;  // Will never be chosen (insert+delete=2)
    } else {
        diag_cost = 2;
    }
    return {1, 1, diag_cost};
}

// --- C++-resident matrices ---------------------------------------------------
//
// Matrices are stored flat, row-major, in C++ memory and exposed with
// list-like nested indexing (matrix[i][j], len(matrix), negative indices),
// so consumers can treat them exactly like the list-of-lists matrices from
// the pure-Python fallback. Keeping cell values out of Python objects avoids
// ~48 bytes of Python int/list overhead per cell: a 49M-cell backtrace matrix
// costs ~49 MB (uint8) instead of ~2.3 GB.
//
// Rows hold a shared_ptr to the matrix data, so a row cannot outlive its
// matrix's storage and the parent matrix is kept alive while rows exist.

template <typename T>
struct MatrixData {
    std::vector<T> values;  // Row-major: index i * ref_dim + j.
    int hyp_dim = 0;
    int ref_dim = 0;
};

template <typename T>
class MatrixRow {
public:
    MatrixRow(std::shared_ptr<MatrixData<T>> data, int row) : data_(std::move(data)), row_(row) {}

    int len() const { return data_->ref_dim; }

    T get(int j) const {
        if (j < 0) j += data_->ref_dim;
        if (j < 0 || j >= data_->ref_dim)
            throw py::index_error("matrix row index out of range");
        return data_->values[static_cast<size_t>(row_) * data_->ref_dim + j];
    }

private:
    std::shared_ptr<MatrixData<T>> data_;
    int row_;
};

template <typename T>
class PyMatrix {
public:
    PyMatrix(std::shared_ptr<MatrixData<T>> data) : data_(std::move(data)) {}

    int len() const { return data_->hyp_dim; }

    MatrixRow<T> row(int i) {
        if (i < 0) i += data_->hyp_dim;
        if (i < 0 || i >= data_->hyp_dim)
            throw py::index_error("matrix index out of range");
        return MatrixRow<T>(data_, i);
    }

    std::pair<int, int> shape() const { return {data_->hyp_dim, data_->ref_dim}; }

    py::list tolist() const {
        py::list rows;
        for (int i = 0; i < data_->hyp_dim; ++i) {
            py::list row;
            for (int j = 0; j < data_->ref_dim; ++j)
                row.append(py::cast(data_->values[static_cast<size_t>(i) * data_->ref_dim + j]));
            rows.append(row);
        }
        return rows;
    }

private:
    std::shared_ptr<MatrixData<T>> data_;
};

using ScoreMatrix = PyMatrix<int>;          // Distance/score matrix.
using BacktraceMatrix = PyMatrix<uint8_t>;  // Backtrace op-combination codes (0-14).
using ScoreMatrixRow = MatrixRow<int>;
using BacktraceMatrixRow = MatrixRow<uint8_t>;

// --- Core Distance Matrix Computation ----------------------------------------

// Operation costs for one (ref, hyp) token pair, by DP mode.
inline std::tuple<int, int, int> get_costs(const std::string& mode,
                                           const std::string& ref_token,
                                           const std::string& hyp_token) {
    if (mode == "levenshtein")
        return get_levenshtein_values(ref_token, hyp_token);
    return get_error_align_values(ref_token, hyp_token);
}

// Compute the full score matrix. Only used when the caller asks for the score
// (backtrace=false); the backtrace path never materializes the score matrix.
std::shared_ptr<MatrixData<int>> compute_score_matrix(const std::vector<std::string>& ref,
                                                       const std::vector<std::string>& hyp,
                                                       const std::string& mode) {
    const int ref_dim = static_cast<int>(ref.size()) + 1;
    const int hyp_dim = static_cast<int>(hyp.size()) + 1;

    auto data = std::make_shared<MatrixData<int>>();
    data->hyp_dim = hyp_dim;
    data->ref_dim = ref_dim;
    data->values.assign(static_cast<size_t>(hyp_dim) * ref_dim, 0);
    std::vector<int>& score = data->values;

    for (int j = 0; j < ref_dim; ++j)
        score[j] = j;
    for (int i = 0; i < hyp_dim; ++i)
        score[static_cast<size_t>(i) * ref_dim] = i;

    for (int i = 1; i < hyp_dim; ++i) {
        for (int j = 1; j < ref_dim; ++j) {
            int ins_cost, del_cost, diag_cost;
            std::tie(ins_cost, del_cost, diag_cost) = get_costs(mode, ref[j - 1], hyp[i - 1]);
            const int ins_val = score[static_cast<size_t>(i - 1) * ref_dim + j] + ins_cost;
            const int del_val = score[static_cast<size_t>(i) * ref_dim + (j - 1)] + del_cost;
            const int diag_val = score[static_cast<size_t>(i - 1) * ref_dim + (j - 1)] + diag_cost;
            score[static_cast<size_t>(i) * ref_dim + j] = std::min({ins_val, del_val, diag_val});
        }
    }
    return data;
}

// Compute only the backtrace matrix. The DP score state is kept as two rolling
// rows (O(ref_dim) memory) instead of a full (hyp_dim x ref_dim) matrix, which
// is discarded by every caller that requests a backtrace.
std::shared_ptr<MatrixData<uint8_t>> compute_backtrace_matrix(const std::vector<std::string>& ref,
                                                                const std::vector<std::string>& hyp,
                                                                const std::string& mode) {
    const int ref_dim = static_cast<int>(ref.size()) + 1;
    const int hyp_dim = static_cast<int>(hyp.size()) + 1;

    auto data = std::make_shared<MatrixData<uint8_t>>();
    data->hyp_dim = hyp_dim;
    data->ref_dim = ref_dim;
    data->values.assign(static_cast<size_t>(hyp_dim) * ref_dim, 0);
    std::vector<uint8_t>& backtrace = data->values;

    backtrace[0] = static_cast<uint8_t>(op_code({MATCH}));
    for (int j = 1; j < ref_dim; ++j)
        backtrace[j] = static_cast<uint8_t>(op_code({DELETE}));
    for (int i = 1; i < hyp_dim; ++i)
        backtrace[static_cast<size_t>(i) * ref_dim] = static_cast<uint8_t>(op_code({INSERT}));

    std::vector<int> prev_row(ref_dim);  // Score row i-1.
    std::vector<int> cur_row(ref_dim);   // Score row i.
    for (int j = 0; j < ref_dim; ++j)
        prev_row[j] = j;  // Score row 0.

    for (int i = 1; i < hyp_dim; ++i) {
        cur_row[0] = i;
        for (int j = 1; j < ref_dim; ++j) {
            int ins_cost, del_cost, diag_cost;
            std::tie(ins_cost, del_cost, diag_cost) = get_costs(mode, ref[j - 1], hyp[i - 1]);
            const int ins_val = prev_row[j] + ins_cost;
            const int del_val = cur_row[j - 1] + del_cost;
            const int diag_val = prev_row[j - 1] + diag_cost;
            const int new_val = std::min({ins_val, del_val, diag_val});
            cur_row[j] = new_val;

            // The order of operations matters: it defines the combination code.
            std::vector<OpType> pos_ops;
            if (diag_val == new_val && diag_cost <= 0)
                pos_ops.push_back(MATCH);
            if (ins_val == new_val)
                pos_ops.push_back(INSERT);
            if (del_val == new_val)
                pos_ops.push_back(DELETE);
            if (diag_val == new_val && diag_cost > 0)
                pos_ops.push_back(SUBSTITUTE);
            backtrace[static_cast<size_t>(i) * ref_dim + j] = static_cast<uint8_t>(op_code(pos_ops));
        }
        std::swap(prev_row, cur_row);
    }
    return data;
}

// --- Unified entrypoints (handle str or list[str]) ---------------------------

static std::vector<std::string> to_tokens(const py::object& obj) {
    if (py::isinstance<py::str>(obj))
        return utf8_split(obj.cast<std::string>());
    return obj.cast<std::vector<std::string>>();
}

// NOTE: When backtrace=True, only the backtrace matrix is computed and
// returned; the score matrix is never materialized. When backtrace=False,
// only the score matrix is returned. Both stay C++-resident and are never
// converted to Python lists of Python ints.
py::object compute_levenshtein_distance_matrix(py::object ref_obj, py::object hyp_obj, bool backtrace) {
    const std::vector<std::string> ref = to_tokens(ref_obj);
    const std::vector<std::string> hyp = to_tokens(hyp_obj);
    if (backtrace)
        return py::cast(BacktraceMatrix(compute_backtrace_matrix(ref, hyp, "levenshtein")));
    return py::cast(ScoreMatrix(compute_score_matrix(ref, hyp, "levenshtein")));
}

py::object compute_error_align_distance_matrix(py::object ref_obj, py::object hyp_obj, bool backtrace) {
    const std::vector<std::string> ref = to_tokens(ref_obj);
    const std::vector<std::string> hyp = to_tokens(hyp_obj);
    if (backtrace)
        return py::cast(BacktraceMatrix(compute_backtrace_matrix(ref, hyp, "error_align")));
    return py::cast(ScoreMatrix(compute_score_matrix(ref, hyp, "error_align")));
}

// --- Expose OP_TYPE_COMBO_MAP_INV -------------------------------------------

py::dict get_op_type_combo_map_inv() {
    py::dict d;
    for (const auto& kv : OP_TYPE_COMBO_MAP_INV) {
        py::tuple key_tuple(kv.first.size());
        for (size_t i = 0; i < kv.first.size(); ++i)
            key_tuple[i] = static_cast<int>(kv.first[i]);
        d[key_tuple] = kv.second;
    }
    return d;
}

// ----------------- PYBIND11 MODULE -----------------
PYBIND11_MODULE(_cpp_edit_distance, m) {
    m.doc() = "C++ accelerated Levenshtein and ErrorAlign distance matrix computations";

    py::class_<ScoreMatrixRow>(m, "ScoreMatrixRow")
        .def("__len__", &ScoreMatrixRow::len)
        .def("__getitem__", &ScoreMatrixRow::get);

    py::class_<BacktraceMatrixRow>(m, "BacktraceMatrixRow")
        .def("__len__", &BacktraceMatrixRow::len)
        .def("__getitem__", &BacktraceMatrixRow::get);

    py::class_<ScoreMatrix>(m, "ScoreMatrix")
        .def("__len__", &ScoreMatrix::len)
        .def("__getitem__", &ScoreMatrix::row)
        .def("shape", &ScoreMatrix::shape)
        .def("tolist", &ScoreMatrix::tolist);

    py::class_<BacktraceMatrix>(m, "BacktraceMatrix")
        .def("__len__", &BacktraceMatrix::len)
        .def("__getitem__", &BacktraceMatrix::row)
        .def("shape", &BacktraceMatrix::shape)
        .def("tolist", &BacktraceMatrix::tolist);

    m.def("compute_levenshtein_distance_matrix", &compute_levenshtein_distance_matrix,
          py::arg("ref"), py::arg("hyp"), py::arg("backtrace") = false,
          "Compute the Levenshtein score matrix (backtrace=False) or the backtrace matrix "
          "only (backtrace=True). Both stay C++-resident.");

    m.def("compute_error_align_distance_matrix", &compute_error_align_distance_matrix,
          py::arg("ref"), py::arg("hyp"), py::arg("backtrace") = false,
          "Compute the ErrorAlign score matrix (backtrace=False) or the backtrace matrix "
          "only (backtrace=True). Both stay C++-resident.");

    m.def("get_op_type_combo_map_inv", &get_op_type_combo_map_inv,
          "Return the mapping of operation-type combinations to integer codes");
}
