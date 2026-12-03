#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "linlab/matrix.hpp"
#include "linlab/vector.hpp"

#include "test_helpers.hpp"

TEST(TestMatrix, ConstructionAndFactories) {
    // пустая матрица
    linlab::Matrix Empty{};

    EXPECT_EQ(Empty.rows(), 0);
    EXPECT_EQ(Empty.cols(), 0);
    EXPECT_EQ(Empty.size(), 0);

    // инициализация списком
    linlab::Matrix A{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    EXPECT_EQ(A.rows(), 2.0);
    EXPECT_EQ(A.cols(), 3.0);
    EXPECT_EQ(A.size(), 6.0);
    EXPECT_FALSE(A.is_square());  // A - не квадратная матрица
    EXPECT_EQ(A(1, 0), 4.0);
    EXPECT_EQ(A.row_ptr(1)[2], 6.0);

    // проверяем что храним именно построчно, а не по столбцам
    for (std::size_t k = 0; k < A.size(); ++k) {
        EXPECT_DOUBLE_EQ(A.data()[k], static_cast<double>(k + 1));
    }

    // проверка фабрик
    // проверка правильно созданной матрицы из нулей
    linlab::Matrix Zero = linlab::Matrix::zeros(5, 4);
    EXPECT_FALSE(Zero.is_square());
    for (std::size_t i = 0; i < Zero.rows(); ++i) {
        for (std::size_t j = 0; j < Zero.cols(); ++j) {
            EXPECT_EQ(Zero(i, j), 0.0);
        }
    }

    // проверка правильно созданной единичной матрицы
    linlab::Matrix I = linlab::Matrix::identity(3);
    EXPECT_TRUE(I.is_square());
    for (std::size_t i = 0; i < I.rows(); ++i) {
        for (std::size_t j = 0; j < I.cols(); ++j) {
            if (i == j) {
                EXPECT_EQ(I(i, i), 1.0);
            } else {
                EXPECT_EQ(I(i, j), 0.0);
            }
        }
    }

    // корнер-кейс инициализации
    EXPECT_THROW((linlab::Matrix{{1.0, 2.0}, {3.0}}), std::invalid_argument);

    // запрещено создавать матрицу 0 * cols и rows * 0
    EXPECT_NO_THROW(linlab::Matrix(0, 0));
    EXPECT_THROW(linlab::Matrix(0, 5), std::invalid_argument);
    EXPECT_THROW(linlab::Matrix(5, 0), std::invalid_argument);
}

TEST(TestMatrix, MoveSemantics) {
    // перемещение без копирования
    linlab::Matrix A{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
    linlab::Scalar* old_ptr = A.data();
    linlab::Matrix B = std::move(A);

    EXPECT_EQ(B.data(), old_ptr);
    EXPECT_EQ(B.rows(), 3);
    EXPECT_EQ(B.cols(), 3);
    EXPECT_EQ(B.size(), 9);
    EXPECT_EQ(A.rows(), 0);
    EXPECT_EQ(A.cols(), 0);
    EXPECT_EQ(A.size(), 0);
}

TEST(TestMatrix, BoundsAndMismatch) {
    linlab::Matrix A{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
    linlab::Matrix B{{7.0, 4.0, 3.0}, {2.0, 6.0, 5.0}};
    linlab::Matrix C{{1.0, 0.0}, {4.0, 5.0}, {7.0, 8.0}};

    linlab::Vector x{1.0, 2.0};

    // выходом за пределы
    EXPECT_THROW(A.at(A.rows(), 0), std::out_of_range);
    EXPECT_THROW(A.at(0, A.cols()), std::out_of_range);

    // розные размеры матриц
    EXPECT_THROW((void)(A + C), std::invalid_argument);
    EXPECT_THROW((void)(A - C), std::invalid_argument);
    EXPECT_THROW((void)(A += C), std::invalid_argument);
    EXPECT_THROW((void)(A -= C), std::invalid_argument);
    EXPECT_THROW((void)(A + B), std::invalid_argument);

    EXPECT_THROW((void)(A * x), std::invalid_argument);
}

TEST(TestMatrix, BasicMathAndTranspose) {
    linlab::Matrix A{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
    linlab::Matrix B{{7.0, 4.0, 3.0}, {2.0, 6.0, 5.0}, {1.0, 8.0, 9.0}};
    linlab::Matrix C{{1.0, 0.0}, {4.0, 5.0}, {7.0, 8.0}};

    linlab::test::ExpectMatrixNear(A + B, {{8.0, 6.0, 6.0}, {6.0, 11.0, 11.0}, {8.0, 16.0, 18.0}}, 1e-9);
    linlab::test::ExpectMatrixNear(A - B, {{-6.0, -2.0, 0.0}, {2.0, -1.0, 1.0}, {6.0, 0.0, 0.0}});

    linlab::Matrix A_copy1 = A;
    A_copy1 += B;
    linlab::test::ExpectMatrixNear(A_copy1, {{8.0, 6.0, 6.0}, {6.0, 11.0, 11.0}, {8.0, 16.0, 18.0}}, 1e-9);

    linlab::Matrix A_copy2 = A;
    A_copy2 -= B;
    linlab::test::ExpectMatrixNear(A_copy2, {{-6.0, -2.0, 0.0}, {2.0, -1.0, 1.0}, {6.0, 0.0, 0.0}});

    linlab::Matrix A2{{2.0, 4.0, 6.0}, {8.0, 10.0, 12.0}, {14.0, 16.0, 18.0}};
    linlab::test::ExpectMatrixNear(2 * A, A2, 1e-9);
    linlab::test::ExpectMatrixNear(A * 2, A2, 1e-9);

    // норма Фробениуса
    linlab::Matrix F{{3.0, 0.0}, {0.0, 4.0}};
    EXPECT_NEAR(F.frobenius_norm(), 5.0, 1e-9);

    // транспонирование
    linlab::Matrix CT = C.transpose();
    linlab::test::ExpectMatrixNear(CT, {{1.0, 4.0, 7.0}, {0.0, 5.0, 8.0}}, 1e-9);
    linlab::test::ExpectMatrixNear(CT.transpose(), C, 1e-9);
}

TEST(TestMatrix, MatrixVectorMultiplication) {
    linlab::Matrix A{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    linlab::Matrix I = linlab::Matrix::identity(3);
    linlab::Matrix Zero = linlab::Matrix::zeros(4, 3);
    linlab::Vector x{1.0, 2.0, 3.0};

    linlab::Vector y = A * x;
    EXPECT_EQ(y.size(), 2);
    linlab::test::ExpectVectorsNear(y, {14.0, 32.0}, 1e-9);

    linlab::test::ExpectVectorsNear(I * x, x, 1e-9);
    linlab::test::ExpectVectorsNear(Zero * x, {0.0, 0.0, 0.0, 0.0}, 1e-9);
}

TEST(TestMatrix, OpenMPLargeMatrices) {
    linlab::Matrix A(500, 500, 1.0);
    linlab::Matrix B(500, 500, 3.0);
    linlab::Matrix C(600, 400, 1.0);
    linlab::Matrix ApB(500, 500, 4.0);
    linlab::Matrix Am2(500, 500, 2.0);

    linlab::Vector x(500, 2.0);
    linlab::Vector Ax(500, 1000.0);
    linlab::Vector y(400, 2.0);
    linlab::Vector Cy(600, 800.0);

    linlab::test::ExpectMatrixNear(A + B, ApB, 1e-9);
    linlab::test::ExpectMatrixNear(2.0 * A, Am2, 1e-9);
    EXPECT_NEAR(A.frobenius_norm(), 500, 1e-9);

    linlab::Matrix CT = C.transpose();
    EXPECT_EQ(CT.rows(), C.cols());
    EXPECT_EQ(CT.cols(), C.rows());

    linlab::test::ExpectVectorsNear(A * x, Ax, 1e-9);
    linlab::test::ExpectVectorsNear(C * y, Cy, 1e-9);
}

TEST(TestMatrix, MatMulBasic) {
    linlab::test::CheckBasicMatMul(linlab::matmul_naive);
    linlab::test::CheckBasicMatMul(linlab::matmul_ikj);
    linlab::test::CheckBasicMatMul([](const auto& a, const auto& b) { return linlab::matmul_tiled(a, b); });
    linlab::test::CheckBasicMatMul([](const auto& a, const auto& b) { return a * b; });
}

TEST(TestMatrix, MatMulTiledAndOpenMP) {
    linlab::Matrix A(137, 95, 0.0);
    linlab::Matrix B(95, 139, 0.0);

    // запролняем матрицу A разными числами
    for (std::size_t i = 0; i < A.rows(); ++i) {
        for (std::size_t j = 0; j < A.cols(); ++j) {
            A(i, j) = static_cast<linlab::Scalar>((i * 7 + j) % 13 - 5.0);
        }
    }

    // заполняем матрицу B разными числами
    for (std::size_t i = 0; i < B.rows(); ++i) {
        for (std::size_t j = 0; j < B.cols(); ++j) {
            B(i, j) = static_cast<linlab::Scalar>((i * 7 + j) % 11 - 7.0);
        }
    }

    // считаем эталон
    linlab::Matrix ref = linlab::matmul_naive(A, B);

    linlab::test::ExpectMatrixNear(linlab::matmul_ikj(A, B), ref, 1e-9);
    linlab::test::ExpectMatrixNear(linlab::matmul_tiled(A, B, 16), ref, 1e-9);
    linlab::test::ExpectMatrixNear(linlab::matmul_tiled(A, B, 64), ref, 1e-9);
    linlab::test::ExpectMatrixNear(A * B, ref, 1e-9);

    EXPECT_THROW((void)linlab::matmul_tiled(A, B, 0), std::invalid_argument);
}
