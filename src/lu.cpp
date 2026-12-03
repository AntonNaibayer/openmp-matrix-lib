#include "linlab/lu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "linlab/config.hpp"
#include "linlab/matrix.hpp"
#include "linlab/vector.hpp"

namespace linlab {
LUResult lu_decompose(const Matrix& A, double tol) {
    if (A.rows() == 0 || !A.is_square()) {
        throw std::invalid_argument("Matrix can't be no square and rows = 0");
    }
    std::size_t n = A.rows();

    // инициализируем структуру результат
    LUResult res;
    res.lu = A;
    res.piv.resize(n);  // выделяем память под перестановку 0, 1, ... n и заполняем
    std::iota(res.piv.begin(), res.piv.end(), std::size_t{0});
    res.perm_sign = 1;

    Scalar scale = *std::ranges::max_element(res.lu.data(), res.lu.data() + res.lu.size(),
                                             [](Scalar a, Scalar b) { return std::abs(a) < std::abs(b); });

    if(scale == 0.0){
        throw std::runtime_error("Matrix is zero (singular)");
    }

    // основной цикл
    for (std::size_t k = 0; k < n; ++k) {
        // ищем главный элемент  из строк k ... n-1
        Scalar maxim = std::abs(res.lu(k, k));
        std::size_t pivot_row = k;
        for (std::size_t r = k + 1; r < n; ++r) {
            Scalar ab = std::abs(res.lu(r, k));
            if (ab > maxim) {
                maxim = ab;
                pivot_row = r;
            }
        }
        // проверка на вырожденность
        if (maxim <= tol * scale) {
            throw std::runtime_error("Matrix is singular");
        }

        // если мы выбрали главный элемент не в строке k то надо свапнуть строки
        if (pivot_row != k) {
            // меняем местами элементы строк k и pivot_row по всем столбцам
            Scalar* pk = res.lu.row_ptr(k);
            Scalar* pr = res.lu.row_ptr(pivot_row);
            std::swap_ranges(pk, pk + n, pr);

            // менянем перестановку и её знак
            std::swap(res.piv[k], res.piv[pivot_row]);
            res.perm_sign = -res.perm_sign;
        }

        // исключение Гаусса
        const Scalar pivot = res.lu(k, k);
        const Scalar* row_k = res.lu.row_ptr(k);  // указатель на опорную строку
        const std::size_t rem = n - k - 1;
#pragma omp parallel for if (rem * rem >= kOmpMinMatElems) schedule(static)
        for (omp_idx i = static_cast<omp_idx>(k + 1); i < static_cast<omp_idx>(n); ++i) {
            Scalar* row_i = res.lu.row_ptr(i);
            const Scalar factor = row_i[k] / pivot;
            row_i[k] = factor;
            for (std::size_t j = k + 1; j < n; ++j) {
                row_i[j] -= factor * row_k[j];
            }
        }
    }

    return res;
}

Vector lu_solve(const LUResult& fact, const Vector& b) {
    const std::size_t n = fact.lu.rows();
    if (n == 0 || !fact.lu.is_square() || fact.piv.size() != n || b.size() != n) {
        throw std::invalid_argument("Invalid dimensions in lu_solve");
    }

    // применяем перестановку строк piv к вектору правой части: x = piv * b
    Vector x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = b[fact.piv[i]];
    }

    // прямая подстановка (решаем L * y = piv * b, на диагонали L подразумеваются единицы)
    for (std::size_t i = 0; i < n; ++i) {
        const Scalar* row_i = fact.lu.row_ptr(i);
        Scalar sum = x[i];
        for (std::size_t j = 0; j < i; ++j) {
            sum -= row_i[j] * x[j];
        }
        x[i] = sum;
    }

    // обратная подстановка (решаем U * x = y снизу вверх)
    for (std::size_t ii = n; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        const Scalar* row_i = fact.lu.row_ptr(i);
        Scalar sum = x[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= row_i[j] * x[j];
        }
        x[i] = sum / row_i[i];
    }

    return x;
}

Vector solve(const Matrix& A, const Vector& b) { return lu_solve(lu_decompose(A), b); }

Scalar determinant(const Matrix& A) {
    try {
        // lu_decompose сам проверит, что матрица не пустая и квадратная (иначе кинет invalid_argument),
        // и вырождена ли она (иначе кинет runtime_error)
        const LUResult fact = lu_decompose(A);
        const std::size_t n = fact.lu.rows();

        Scalar det = static_cast<Scalar>(fact.perm_sign);
        for (std::size_t i = 0; i < n; ++i) {
            det *= fact.lu(i, i);
        }
        return det;
    } catch (const std::runtime_error&) {
        return 0.0;
    }
}

Matrix inverse(const Matrix& A, double tol) {
    const LUResult fact = lu_decompose(A, tol);
    const std::size_t n = fact.lu.rows();

    Matrix inv(n, n, 0.0);

    // решаем n независимых систем A * col_j = e_j параллельно на всех потоках
#pragma omp parallel for schedule(static) if (n >= 64)
    for (omp_idx j = 0; j < static_cast<omp_idx>(n); ++j) {
        const std::size_t col_idx = static_cast<std::size_t>(j);
        Vector e(n, 0.0);
        e[col_idx] = 1.0;

        const Vector col = lu_solve(fact, e);
        for (std::size_t i = 0; i < n; ++i) {
            inv(i, col_idx) = col[i];
        }
    }

    return inv;
}

}  // namespace linlab
