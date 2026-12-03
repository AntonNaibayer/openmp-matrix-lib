#pragma once

#include "linlab/config.hpp"
#include "linlab/matrix.hpp"

namespace linlab {

struct QRResult {
    Matrix Q; // ортогональная матрица (m x m): Q^T * Q = I
    Matrix R; // верхнетреугольная (или трапециевидная) матрица (m x n)
};
struct EigenResult {
    Vector values;   // собственные значения (отсортированные по возрастанию)
    Matrix vectors;  // Ортогональная матрица (n x n): j-й столбец - собственный вектор для values[j]
};

// полное QR-разложение матрицы A (m x n) методом отражений Хаусхолдера
// работает для квадратных и прямоугольных матриц
// бросает std::invalid_argument для пустой матрицы (0 x 0)
[[nodiscard]] QRResult qr_decompose(const Matrix& A);

// поиск всех собственных значений и векторов вещественной симметричной матрицы A (n x n)
// бросает std::invalid_argument, если матрица пустая, не квадратная или не симметричная (|A(i,j) - A(j,i)| > sym_tol)
// бросает std::runtime_error, если алгоритм не сошелся за max_iter итераций
[[nodiscard]] EigenResult eigen_symmetric(const Matrix& A,
                                          std::size_t max_iter = 1000,
                                          double tol = kDefaultTol);

} // namespace linlab