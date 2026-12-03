#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "linlab/config.hpp"
#include "linlab/matrix.hpp"
#include "linlab/vector.hpp"

namespace linlab::test {
inline void ExpectMatrixNear(const linlab::Matrix& actual, const linlab::Matrix& expected,
                      linlab::Scalar tol = linlab::kDefaultTol) {
    ASSERT_EQ(actual.rows(), expected.rows());
    ASSERT_EQ(actual.cols(), expected.cols());

    std::size_t failures = 0;
    for (std::size_t i = 0; i < actual.rows(); ++i) {
        for (std::size_t j = 0; j < actual.cols(); ++j) {
            if (std::abs(actual(i, j) - expected(i, j)) > tol) {
                EXPECT_NEAR(actual(i, j), expected(i, j), tol) << "Mismatch at (" << i << ", " << j << ")";
                if (++failures >= 5) FAIL() << "Too many mismatches";
            }
        }
    }
}

inline void ExpectVectorsNear(const linlab::Vector& actual, const linlab::Vector& expected,
                       linlab::Scalar tol = linlab::kDefaultTol) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol) << "Mismatch at index " << i;
    }
}

template <typename MulFunc>
void CheckBasicMatMul(MulFunc mul) {
    // проверка ошибок размерности: (2x3) * (2x3) нельзя умножить
    linlab::Matrix A23(2, 3, 1.0);
    EXPECT_THROW((void)mul(A23, A23), std::invalid_argument);
    EXPECT_THROW((void)mul(linlab::Matrix(0, 0), A23), std::invalid_argument);

    // пустые матрицы: (0x0) * (0x0) -> (0x0)
    linlab::Matrix empty_res = mul(linlab::Matrix(0, 0), linlab::Matrix(0, 0));
    EXPECT_EQ(empty_res.rows(), 0);
    EXPECT_EQ(empty_res.cols(), 0);

    // ручной пример: (2x3) * (3x2) -> (2x2)
    linlab::Matrix A{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    linlab::Matrix B{{7.0, 8.0}, {9.0, 10.0}, {11.0, 12.0}};
    linlab::Matrix expected{{58.0, 64.0}, {139.0, 154.0}};
    ExpectMatrixNear(mul(A, B), expected, 1e-9);

    // умножение на единичную матрицу: I * A == A и A * I == A
    ExpectMatrixNear(mul(linlab::Matrix::identity(2), A), A, 1e-9);
    ExpectMatrixNear(mul(A, linlab::Matrix::identity(3)), A, 1e-9);
}
}  // namespace linlab::test
