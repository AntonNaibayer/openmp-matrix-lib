#pragma once

#include "linlab/config.hpp"
#include "linlab/matrix.hpp"
#include "linlab/vector.hpp"

#include <cstddef>
#include <vector>

namespace linlab {

struct LUResult {
    // упакованная матрица: верхний треугольник (включая диагональ) хранит U,
    // строго нижний треугольник хранит множители L (диагональ L подразумевается равной 1)
    Matrix lu;

    // вектор перестановок строк: piv[i] хранит исходный индекс строки, оказавшейся на позиции i.
    std::vector<std::size_t> piv;

    // знак перестановки: +1 для четного числа обменов строк, -1 для нечетного (нужно для det(A))
    int perm_sign = 1;
};

// факторизация PA = LU с частичным выбором главного элемента по столбцу
// бросает std::invalid_argument, если матрица не квадратная или пустая
// бросает std::runtime_error, если матрица вырождена (det(A) == 0)
[[nodiscard]] LUResult lu_decompose(const Matrix& A, double tol = kDefaultTol);

// решает систему A * x = b по готовому LU-разложению за O(n^2)
[[nodiscard]] Vector lu_solve(const LUResult& fact, const Vector& b);

// удобная обертка: делает lu_decompose(A) и сразу решает A * x = b
[[nodiscard]] Vector solve(const Matrix& A, const Vector& b);

// определитель квадратной матрицы через произведение диагонали U с учетом perm_sign
[[nodiscard]] Scalar determinant(const Matrix& A);

// обратная матрица A^(-1) через решение n независимых систем LU * x_j = P * e_j
[[nodiscard]] Matrix inverse(const Matrix& A, double tol = kDefaultTol);

} // namespace linlab