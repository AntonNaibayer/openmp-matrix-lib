#include "linlab/matrix.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "linlab/config.hpp"
#include "linlab/vector.hpp"

namespace {
void validate_matmul_dims(const linlab::Matrix& A, const linlab::Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions are incompatible for multiplication");
    }
}
}  // namespace

namespace linlab {
// конструкторы
Matrix::Matrix(std::size_t rows, std::size_t cols, Scalar init) {
    if ((rows == 0) != (cols == 0)) {
        throw std::invalid_argument("Matrix cannot have zero rows with non-zero cols or vice versa");
    }
    rows_ = rows;
    cols_ = cols;
    data_.assign(rows * cols, init);
};
Matrix::Matrix(std::initializer_list<std::initializer_list<Scalar>> values) {
    if (values.size() == 0) {
        rows_ = 0;
        cols_ = 0;
        return;
    }

    const std::size_t expected_cols = values.begin()->size();

    if (expected_cols == 0) {
        throw std::invalid_argument("Matrix rows cannot be empty");
    }

    for (const auto& row : values) {
        if (row.size() != expected_cols) {
            throw std::invalid_argument("All rows in initializer_list must have the same size");
        }
    }

    rows_ = values.size();
    cols_ = expected_cols;

    data_.reserve(rows_ * cols_);
    for (const auto& row : values) {
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

Matrix::Matrix(Matrix&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)), cols_(std::exchange(other.cols_, 0)), data_(std::move(other.data_)) {}
Matrix& Matrix::operator=(Matrix&& other) noexcept {
    if (this != &other) {
        rows_ = std::exchange(other.rows_, 0);
        cols_ = std::exchange(other.cols_, 0);
        data_ = std::move(other.data_);
    }
    return *this;
}

// Фабричные методы для частых матриц
Matrix Matrix::zeros(std::size_t rows, std::size_t cols) { return Matrix(rows, cols, 0.0); }
Matrix Matrix::identity(std::size_t n) {
    Matrix I(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        I(i, i) = 1.0;
    }
    return I;
}

std::size_t Matrix::rows() const noexcept { return rows_; }
std::size_t Matrix::cols() const noexcept { return cols_; }
std::size_t Matrix::size() const noexcept { return rows_ * cols_; }
bool Matrix::is_square() const noexcept { return (rows_ == cols_) && (rows_ > 0); }

Scalar* Matrix::data() noexcept { return data_.data(); }
const Scalar* Matrix::data() const noexcept { return data_.data(); }

// Указатель на начало r-й строки — удобно и быстро для построчного обхода в OpenMP
Scalar* Matrix::row_ptr(std::size_t r) noexcept {
    assert(r < rows_);
    return data_.data() + r * cols_;
}
const Scalar* Matrix::row_ptr(std::size_t r) const noexcept {
    assert(r < rows_);
    return data_.data() + r * cols_;
}

Scalar& Matrix::operator()(std::size_t r, std::size_t c) noexcept {
    assert(r < rows_ && c < cols_);
    return data_[r * cols_ + c];
}
const Scalar& Matrix::operator()(std::size_t r, std::size_t c) const noexcept {
    assert(r < rows_ && c < cols_);
    return data_[r * cols_ + c];
}
Scalar& Matrix::at(std::size_t r, std::size_t c) {
    if (r >= rows_ || c >= cols_) {
        throw std::out_of_range("Matrix indices out of range");
    }
    return data_[r * cols_ + c];
}
const Scalar& Matrix::at(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) {
        throw std::out_of_range("Matrix indices out of range");
    }
    return data_[r * cols_ + c];
}

Matrix& Matrix::operator+=(const Matrix& rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
        throw std::invalid_argument("Matrix dimensions mismatch");
    }

    Scalar* dst = data_.data();
    const Scalar* src = rhs.data_.data();

#pragma omp parallel for if (data_.size() >= kOmpMinMatElems) schedule(static)
    for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
        dst[i] += src[i];
    }

    return *this;
}

Matrix& Matrix::operator-=(const Matrix& rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
        throw std::invalid_argument("Matrix dimensions mismatch");
    }

    Scalar* dst = data_.data();
    const Scalar* src = rhs.data_.data();

#pragma omp parallel for if (data_.size() >= kOmpMinMatElems) schedule(static)
    for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
        dst[i] -= src[i];
    }

    return *this;
}

Matrix& Matrix::operator*=(Scalar alpha) {
    Scalar* dst = data_.data();

#pragma omp parallel for if (data_.size() >= kOmpMinMatElems) schedule(static)
    for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
        dst[i] *= alpha;
    }

    return *this;
}

Matrix Matrix::transpose() const {
    Matrix T(cols_, rows_, 0.0);
    if (cols_ == 0 || rows_ == 0) {
        return T;
    }
#pragma omp parallel for if (data_.size() >= kOmpMinMatElems) schedule(static)
    for (omp_idx i = 0; i < static_cast<omp_idx>(rows_); ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            T(j, i) = (*this)(i, j);
        }
    }
    return T;
}

Scalar Matrix::frobenius_norm() const {
    Scalar sum = 0.0;

    const Scalar* dst = data_.data();

#pragma omp parallel for reduction(+ : sum) if (data_.size() >= kOmpMinMatElems) schedule(static)
    for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
        sum += dst[i] * dst[i];
    }
    return std::sqrt(sum);
}

Matrix operator+(const Matrix& lhs, const Matrix& rhs) {
    Matrix res = lhs;
    res += rhs;
    return res;
}

Matrix operator-(const Matrix& lhs, const Matrix& rhs) {
    Matrix res = lhs;
    res -= rhs;
    return res;
}

Matrix operator*(Scalar alpha, const Matrix& m) {
    Matrix res = m;
    res *= alpha;
    return res;
}

Matrix operator*(const Matrix& m, Scalar alpha) {
    Matrix res = m;
    res *= alpha;
    return res;
}

Vector operator*(const Matrix& A, const Vector& x) {
    if (A.cols() != x.size()) {
        throw std::invalid_argument("invalid arg");
    }
    Vector res(A.rows(), 0.0);
#pragma omp parallel for if (A.size() >= kOmpMinMatElems) schedule(static)
    for (omp_idx i = 0; i < static_cast<omp_idx>(A.rows()); ++i) {
        const Scalar* row = A.row_ptr(i);
        const Scalar* px = x.data();
        Scalar sum = 0.0;
        for (omp_idx j = 0; j < static_cast<omp_idx>(A.cols()); ++j) {
            sum += row[j] * px[j];
        }
        res[i] = sum;
    }
    return res;
}

Matrix matmul_naive(const Matrix& A, const Matrix& B) {
    validate_matmul_dims(A, B);
    Matrix C(A.rows(), B.cols(), 0.0);
    if (C.size() == 0) {
        return C;
    }

    for (std::size_t i = 0; i < A.rows(); ++i) {
        for (std::size_t j = 0; j < B.cols(); ++j) {
            Scalar sum = 0.0;
            for (std::size_t k = 0; k < A.cols(); ++k) {
                sum += A(i, k) * B(k, j);
            }
            C(i, j) = sum;
        }
    }

    return C;
}

Matrix matmul_ikj(const Matrix& A, const Matrix& B) {
    validate_matmul_dims(A, B);
    Matrix C(A.rows(), B.cols());
    if (C.size() == 0) {
        return C;
    }
    const std::size_t ops = A.cols() * A.rows() * B.cols();

#pragma omp parallel for schedule(static) if (ops >= kOmpMinGemmOps)
    for (omp_idx i = 0; i < static_cast<omp_idx>(A.rows()); ++i) {
        Scalar* row_c = C.row_ptr(i);
        const Scalar* row_a = A.row_ptr(i);
        for (std::size_t k = 0; k < A.cols(); ++k) {
            const Scalar a_ik = row_a[k];
            const Scalar* row_b = B.row_ptr(k);
            for (std::size_t j = 0; j < B.cols(); ++j) {
                row_c[j] += a_ik * row_b[j];
            }
        }
    }

    return C;
}

Matrix matmul_tiled(const Matrix& A, const Matrix& B, std::size_t tile) {
    if (tile == 0) {
        throw std::invalid_argument("Tile size must be greater than zero");
    }
    validate_matmul_dims(A, B);

    const std::size_t M = A.rows();
    const std::size_t K = A.cols();
    const std::size_t N = B.cols();

    Matrix C(M, N, 0.0);
    if (C.size() == 0) {
        return C;
    }
    const std::size_t ops = M * N * K;

#pragma omp parallel for schedule(static) if (ops >= kOmpMinGemmOps)
    for (omp_idx ii = 0; ii < static_cast<omp_idx>(M); ii += static_cast<omp_idx>(tile)) {
        const std::size_t i_start = static_cast<std::size_t>(ii);
        const std::size_t i_max = std::min(i_start + tile, M);

        for (std::size_t kk = 0; kk < K; kk += tile) {
            const std::size_t k_max = std::min(kk + tile, K);

            for (std::size_t jj = 0; jj < N; jj += tile) {
                const std::size_t j_max = std::min(jj + tile, N);

                // Внутри тайла — быстрый порядок i - k - j
                for (std::size_t i = i_start; i < i_max; ++i) {
                    Scalar* row_c = C.row_ptr(i);
                    const Scalar* row_a = A.row_ptr(i);
                    for (std::size_t k = kk; k < k_max; ++k) {
                        const Scalar a_ik = row_a[k];
                        const Scalar* row_b = B.row_ptr(k);
                        for (std::size_t j = jj; j < j_max; ++j) {
                            row_c[j] += a_ik * row_b[j];
                        }
                    }
                }
            }
        }
    }

    return C;
}

Matrix operator*(const Matrix& A, const Matrix& B) { return matmul_tiled(A, B); }

}  // namespace linlab