#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

#include "linlab/config.hpp"
#include "linlab/vector.hpp"

namespace linlab {

class Matrix {
   public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols, Scalar init = 0.0);
    Matrix(std::initializer_list<std::initializer_list<Scalar>> values);

    // Правило пяти: при перемещении обнуляем rows_ и cols_ у исходной матрицы,
    // чтобы не оставлять сломанный инвариант (rows > 0 при пустом data_).
    ~Matrix() = default;
    Matrix(const Matrix&) = default;
    Matrix& operator=(const Matrix&) = default;
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    // Фабричные методы для частых матриц
    [[nodiscard]] static Matrix zeros(std::size_t rows, std::size_t cols);
    [[nodiscard]] static Matrix identity(std::size_t n);

    [[nodiscard]] std::size_t rows() const noexcept;
    [[nodiscard]] std::size_t cols() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;  // rows * cols
    [[nodiscard]] bool is_square() const noexcept;

    [[nodiscard]] Scalar* data() noexcept;
    [[nodiscard]] const Scalar* data() const noexcept;

    // Указатель на начало r-й строки — удобно и быстро для построчного обхода в OpenMP
    [[nodiscard]] Scalar* row_ptr(std::size_t r) noexcept;
    [[nodiscard]] const Scalar* row_ptr(std::size_t r) const noexcept;

    Scalar& operator()(std::size_t r, std::size_t c) noexcept;
    const Scalar& operator()(std::size_t r, std::size_t c) const noexcept;
    Scalar& at(std::size_t r, std::size_t c);
    const Scalar& at(std::size_t r, std::size_t c) const;

    Matrix& operator+=(const Matrix& rhs);
    Matrix& operator-=(const Matrix& rhs);
    Matrix& operator*=(Scalar alpha);

    [[nodiscard]] Matrix transpose() const;
    [[nodiscard]] Scalar frobenius_norm() const;  // sqrt(sum(A(r, c)^2))

   private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<Scalar> data_;  // Плоский Row-Major массив: индекс = r * cols_ + c
};

[[nodiscard]] Matrix operator+(const Matrix& lhs, const Matrix& rhs);
[[nodiscard]] Matrix operator-(const Matrix& lhs, const Matrix& rhs);
[[nodiscard]] Matrix operator*(Scalar alpha, const Matrix& m);
[[nodiscard]] Matrix operator*(const Matrix& m, Scalar alpha);

// умножение матрицы (M x N) на вектор (N) -> вектор (M)
[[nodiscard]] Vector operator*(const Matrix& A, const Vector& x);

//  умножение A (M x K) на B (K x N) -> C (M x N)
[[nodiscard]] Matrix operator*(const Matrix& A, const Matrix& B); 

// Явные варианты умножения для сравнения скорости в бенчмарках
[[nodiscard]] Matrix matmul_naive(const Matrix& A, const Matrix& B);
[[nodiscard]] Matrix matmul_ikj(const Matrix& A, const Matrix& B);
[[nodiscard]] Matrix matmul_tiled(const Matrix& A, const Matrix& B, std::size_t tile = kTileSize);

}  // namespace linlab