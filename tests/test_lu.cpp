#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "linlab/config.hpp"
#include "linlab/lu.hpp"
#include "linlab/matrix.hpp"
#include "linlab/vector.hpp"
#include "test_helpers.hpp"

TEST(LuTest, PivotingAndZeroDiagonal) {
    linlab::Matrix A({{0.0, 1.0}, {1.0, 0.0}});

    // проверка, что деление на ноль не произошло
    linlab::LUResult fact;
    EXPECT_NO_THROW(fact = linlab::lu_decompose(A, 1e-9));

    // знак перестановки -1 (перестановка (1, 0))
    EXPECT_EQ(fact.perm_sign, -1);

    // оперделитель матрица A = -1
    EXPECT_NEAR(linlab::determinant(A), -1.0, 1e-9);

    // обратная матрицы A сама матрица A
    linlab::test::ExpectMatrixNear(linlab::inverse(A), A, 1e-9);

    // решаем систему A * x = b для b = {3.0, 7.0} должно быть x = {7.0, 3.0}
    linlab::Vector b = {3.0, 7.0};
    linlab::Vector x = {7.0, 3.0};
    linlab::test::ExpectVectorsNear(linlab::lu_solve(fact, b), x, 1e-9);
    linlab::test::ExpectVectorsNear(linlab::solve(A, b), x, 1e-9);
}

TEST(LuTest, SingularAndInvalidInputs) {
    linlab::Matrix A({{1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}, {1.0, 0.0, 1.0}});
    linlab::Matrix Z = linlab::Matrix::zeros(3, 3);
    linlab::Matrix I = linlab::Matrix::identity(3);
    linlab::Matrix B(2, 3, 3.0);

    linlab::Vector b({1.0, 2.0, 3.0, 4.0});

    EXPECT_THROW((void)linlab::lu_decompose(A, 1e-9), std::runtime_error);
    EXPECT_THROW((void)linlab::inverse(A, 1e-9), std::runtime_error);

    EXPECT_THROW((void)linlab::lu_decompose(Z, 1e-9), std::runtime_error);
    EXPECT_THROW((void)linlab::inverse(Z, 1e-9), std::runtime_error);

    EXPECT_THROW((void)linlab::lu_decompose(B, 1e-9), std::invalid_argument);
    EXPECT_THROW((void)linlab::lu_decompose(linlab::Matrix(0, 0), 1e-9), std::invalid_argument);

    EXPECT_THROW((void)linlab::solve(I, b), std::invalid_argument);
}

TEST(LuTest, SolveAndDeterminant) {
    linlab::Matrix A({{2.0, 3.0, -1.0}, {4.0, -1.0, 2.0}, {-1.0, 2.0, 3.0}});
    linlab::Matrix B({{1.0, 0.0, 5.0}, {2.0, 1.0, 6.0}, {3.0, 4.0, 0.0}});
    linlab::Vector b({-2.0, 15.0, 5.0});
    linlab::Vector x({2.0, -1.0, 3.0});

    linlab::Vector y = linlab::solve(A, b);


    linlab::Scalar detA = linlab::determinant(A);
    linlab::Scalar detB = linlab::determinant(B);
    linlab::Scalar detAB = linlab::determinant(A * B);

    // проверка результата решения системы
    linlab::test::ExpectVectorsNear(y, x, 1e-9);

    // проверка нормы невязки ||Ax - b|| < 10^-11
    EXPECT_NEAR(linlab::norm(A * y - b), 0, 1e-11);

    // проверка на свойство определителя: det(A * B) = det(A) * det(B)
    EXPECT_NEAR(detAB, detA * detB, 1e-9);
}

TEST(LuTest, InverseAndOpenMPLarge){
    std::size_t N = 250;
    linlab::Matrix A(N, N, 0.0);


    // создаём матрицу А с диагональным приобладанием. Такая матрица гарантированно хорошо обусловена и невырождена
    for (std::size_t i = 0; i < N; ++i){
        for (std::size_t j = 0; j < N; ++j){
            A(i, j) = std::sin(static_cast<double>(i + j));
            if(i == j){
                A(i, i) += 20.0;
            }
        } 
    }
    linlab::Matrix A_inv = linlab::inverse(A);
    linlab::test::ExpectMatrixNear(A * A_inv, linlab::Matrix::identity(N), 1e-10);
}