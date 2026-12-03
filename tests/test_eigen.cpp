#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "linlab/eigen.hpp"
#include "linlab/matrix.hpp"
#include "test_helpers.hpp"

namespace {

void CheckQRInvariants(const linlab::Matrix& A, const linlab::QRResult& qr, double tol = linlab::kDefaultTol) {
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();

    // проверка размерностей Q (m x m) и R (m x n)
    ASSERT_EQ(qr.Q.rows(), m);
    ASSERT_EQ(qr.Q.cols(), m);
    ASSERT_EQ(qr.R.rows(), m);
    ASSERT_EQ(qr.R.cols(), n);

    // точность разложения: Q * R == A
    linlab::test::ExpectMatrixNear(qr.Q * qr.R, A, tol);

    // ортогональность: Q^T * Q == I_m
    linlab::test::ExpectMatrixNear(qr.Q.transpose() * qr.Q, linlab::Matrix::identity(m), tol);

    // верхняя треугольность: все элементы строго ниже диагонали (i > j) равны 0
    int subdiag_failures = 0;
    for (std::size_t i = 0; i != m; ++i) {
        const std::size_t j_max = std::min(i, n);
        for (std::size_t j = 0; j != j_max; ++j) {
            if (std::abs(qr.R(i, j)) > tol) {
                EXPECT_NEAR(qr.R(i, j), 0.0, tol);
                if (++subdiag_failures >= 5) {
                    FAIL();
                }
            }
        }
    }
}

void CheckEigenInvariants(const linlab::Matrix& A,
                          const linlab::EigenResult& eig,
                          double tol = linlab::kDefaultTol) {
    const std::size_t n = A.rows();

    // размерности и сортировка по возрастанию
    ASSERT_EQ(eig.values.size(), n);
    ASSERT_EQ(eig.vectors.rows(), n);
    ASSERT_EQ(eig.vectors.cols(), n);

    for (std::size_t i = 0; i + 1 < n; ++i) {
        EXPECT_LE(eig.values[i], eig.values[i + 1] + tol);
    }

    // ортонормированность собственных векторов: V^T * V == I_n
    linlab::test::ExpectMatrixNear(
        eig.vectors.transpose() * eig.vectors, linlab::Matrix::identity(n), tol);

    // спектральное разложение: A * V == V * Lambda
    const linlab::Matrix AV = A * eig.vectors;
    linlab::Matrix VLambda(n, n, 0.0);
    for (std::size_t i = 0; i != n; ++i) {
        for (std::size_t j = 0; j != n; ++j) {
            VLambda(i, j) = eig.vectors(i, j) * eig.values[j];
        }
    }
    linlab::test::ExpectMatrixNear(AV, VLambda, tol);

    // инвариант следа: sum(lambda_i) == tr(A)
    double trace_A = 0.0;
    double sum_eig = 0.0;
    for (std::size_t i = 0; i != n; ++i) {
        trace_A += A(i, i);
        sum_eig += eig.values[i];
    }
    EXPECT_NEAR(sum_eig, trace_A, tol * static_cast<double>(n));
}

}  // namespace

TEST(EigenTest, QRInvalidInput) {
    EXPECT_THROW((void)linlab::qr_decompose(linlab::Matrix(0, 0)), std::invalid_argument);
}

TEST(EigenTest, QRCornerCases) {
    // матрица 1 x 1 (цикл Хаусхолдера делает 0 шагов)
    const linlab::Matrix single{{-5.0}};
    const linlab::QRResult qr_single = linlab::qr_decompose(single);
    CheckQRInvariants(single, qr_single, 1e-12);
    EXPECT_NEAR(qr_single.Q(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(qr_single.R(0, 0), -5.0, 1e-12);

    // нулевая матрица 4 x 4 (защита от деления на ноль при норме столбца == 0)
    const linlab::Matrix zeros = linlab::Matrix::zeros(4, 4);
    linlab::QRResult qr_zeros;
    EXPECT_NO_THROW(qr_zeros = linlab::qr_decompose(zeros));
    CheckQRInvariants(zeros, qr_zeros, 1e-12);

    // единичная и уже верхнетреугольная матрицы
    const linlab::Matrix eye = linlab::Matrix::identity(4);
    CheckQRInvariants(eye, linlab::qr_decompose(eye), 1e-12);

    const linlab::Matrix upper{{2.0, -1.0, 3.0}, {0.0, 4.0, 5.0}, {0.0, 0.0, -6.0}};
    CheckQRInvariants(upper, linlab::qr_decompose(upper), 1e-12);

    // вырожденная матрица (линейно зависимые столбцы) — обязана отработать без исключений
    const linlab::Matrix singular{{1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}, {3.0, 6.0, 9.0}};
    linlab::QRResult qr_singular;
    EXPECT_NO_THROW(qr_singular = linlab::qr_decompose(singular));
    CheckQRInvariants(singular, qr_singular, 1e-11);
}

TEST(EigenTest, QRRectangular) {
    // высокая матрица 5 x 3 (m > n — классический случай МНК)
    const linlab::Matrix tall{{1.0, 2.0, -1.0},
                              {3.0, 0.0, 2.0},
                              {-2.0, 4.0, 1.0},
                              {0.0, -3.0, 5.0},
                              {2.0, 1.0, -4.0}};
    CheckQRInvariants(tall, linlab::qr_decompose(tall), 1e-11);

    // широкая матрица 3 x 5 (m < n)
    const linlab::Matrix wide{{1.0, -2.0, 3.0, 0.0, 4.0},
                              {2.0, 1.0, -1.0, 5.0, -3.0},
                              {-1.0, 3.0, 2.0, -2.0, 1.0}};
    CheckQRInvariants(wide, linlab::qr_decompose(wide), 1e-11);
}

TEST(EigenTest, QROpenMPLarge) {
    constexpr std::size_t N = 200;
    linlab::Matrix A(N, N, 0.0);

    for (std::size_t i = 0; i != N; ++i) {
        for (std::size_t j = 0; j != N; ++j) {
            A(i, j) = std::sin(static_cast<double>(i * 3 + j * 7 + 1)) +
                      std::cos(static_cast<double>(i) - static_cast<double>(j));
        }
    }

    const linlab::QRResult qr = linlab::qr_decompose(A);
    CheckQRInvariants(A, qr, 1e-10);
}

TEST(EigenTest, EigenInvalidInputs) {
    EXPECT_THROW((void)linlab::eigen_symmetric(linlab::Matrix(0, 0)), std::invalid_argument);
    EXPECT_THROW((void)linlab::eigen_symmetric(linlab::Matrix(2, 3, 1.0)), std::invalid_argument);

    const linlab::Matrix non_sym{{1.0, 2.0}, {3.0, 4.0}};
    EXPECT_THROW((void)linlab::eigen_symmetric(non_sym), std::invalid_argument);
}

TEST(EigenTest, EigenCornerCases) {
    // матрица 1 x 1
    const linlab::Matrix single{{-7.0}};
    const linlab::EigenResult eig_single = linlab::eigen_symmetric(single);
    CheckEigenInvariants(single, eig_single, 1e-12);
    EXPECT_NEAR(eig_single.values[0], -7.0, 1e-12);

    // нулевая матрица 4 x 4
    const linlab::Matrix zeros = linlab::Matrix::zeros(4, 4);
    const linlab::EigenResult eig_zeros = linlab::eigen_symmetric(zeros);
    CheckEigenInvariants(zeros, eig_zeros, 1e-12);
    for (std::size_t i = 0; i != 4; ++i) {
        EXPECT_NEAR(eig_zeros.values[i], 0.0, 1e-12);
    }

    // диагональная матрица с неотсортированными значениями -> должна отсортироваться по возрастанию
    const linlab::Matrix diag_unsorted{{5.0, 0.0, 0.0}, {0.0, -2.0, 0.0}, {0.0, 0.0, 3.0}};
    const linlab::EigenResult eig_diag = linlab::eigen_symmetric(diag_unsorted);
    CheckEigenInvariants(diag_unsorted, eig_diag, 1e-12);
    EXPECT_NEAR(eig_diag.values[0], -2.0, 1e-12);
    EXPECT_NEAR(eig_diag.values[1], 3.0, 1e-12);
    EXPECT_NEAR(eig_diag.values[2], 5.0, 1e-12);

    // матрица с нулями на диагонали (проверка сдвига Уилкинсона на зацикливание)
    const linlab::Matrix swap_mat{{0.0, 1.0}, {1.0, 0.0}};
    const linlab::EigenResult eig_swap = linlab::eigen_symmetric(swap_mat);
    CheckEigenInvariants(swap_mat, eig_swap, 1e-12);
    EXPECT_NEAR(eig_swap.values[0], -1.0, 1e-12);
    EXPECT_NEAR(eig_swap.values[1], 1.0, 1e-12);

    // кратные собственные значения: I_4 (все 1.0) и diag(2, 2, -1)
    const linlab::Matrix eye = linlab::Matrix::identity(4);
    const linlab::EigenResult eig_eye = linlab::eigen_symmetric(eye);
    CheckEigenInvariants(eye, eig_eye, 1e-12);
    for (std::size_t i = 0; i != 4; ++i) {
        EXPECT_NEAR(eig_eye.values[i], 1.0, 1e-12);
    }

    const linlab::Matrix mult{{2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, -1.0}};
    const linlab::EigenResult eig_mult = linlab::eigen_symmetric(mult);
    CheckEigenInvariants(mult, eig_mult, 1e-12);
    EXPECT_NEAR(eig_mult.values[0], -1.0, 1e-12);
    EXPECT_NEAR(eig_mult.values[1], 2.0, 1e-12);
    EXPECT_NEAR(eig_mult.values[2], 2.0, 1e-12);

    // плотная вырожденная симметричная матрица ранга 1 (четыре 0.0 и одна 5.0)
    const linlab::Matrix rank1(5, 5, 1.0);
    const linlab::EigenResult eig_rank1 = linlab::eigen_symmetric(rank1);
    CheckEigenInvariants(rank1, eig_rank1, 1e-11);
    for (std::size_t i = 0; i != 4; ++i) {
        EXPECT_NEAR(eig_rank1.values[i], 0.0, 1e-11);
    }
    EXPECT_NEAR(eig_rank1.values[4], 5.0, 1e-11);
}

TEST(EigenTest, EigenSmallAnalytic) {
    // классическая 1D-матрица Лапласа 3 x 3 с точными собственными значениями: 2 - sqrt(2), 2, 2 + sqrt(2)
    const linlab::Matrix laplacian{{2.0, -1.0, 0.0}, {-1.0, 2.0, -1.0}, {0.0, -1.0, 2.0}};
    const linlab::EigenResult eig = linlab::eigen_symmetric(laplacian);

    CheckEigenInvariants(laplacian, eig, 1e-11);
    const double s2 = std::sqrt(2.0);
    EXPECT_NEAR(eig.values[0], 2.0 - s2, 1e-11);
    EXPECT_NEAR(eig.values[1], 2.0, 1e-11);
    EXPECT_NEAR(eig.values[2], 2.0 + s2, 1e-11);
}

TEST(EigenTest, EigenLargeSymmetric) {
    constexpr std::size_t N = 100;
    linlab::Matrix B(N, N, 0.0);
    for (std::size_t i = 0; i != N; ++i) {
        for (std::size_t j = 0; j != N; ++j) {
            B(i, j) = std::sin(static_cast<double>(i * 5 + j * 11 + 3));
        }
    }
    const linlab::Matrix A = 0.5 * (B + B.transpose());

    const linlab::EigenResult eig = linlab::eigen_symmetric(A);
    CheckEigenInvariants(A, eig, 1e-9);
}