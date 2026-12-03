#pragma once

#include "linlab/config.hpp"

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace linlab {

class Vector {
public:
    // Конструкторы: пустой, заданной длины (заполнен init), и из списка {1.0, 2.0, 3.0}
    Vector() = default;
    explicit Vector(std::size_t n, Scalar init = 0.0);
    Vector(std::initializer_list<Scalar> values); // позволяет удобно инициализировать вектор фигурными скобками

    // Размеры и доступ к сырому массиву (нужно для OpenMP и проверки move)
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] Scalar* data() noexcept;
    [[nodiscard]] const Scalar* data() const noexcept;

    // Доступ к элементам: [] быстрый (без проверок), at() кидает std::out_of_range
    Scalar& operator[](std::size_t i) noexcept;
    const Scalar& operator[](std::size_t i) const noexcept;
    Scalar& at(std::size_t i);
    const Scalar& at(std::size_t i) const;

    // Изменяют текущий вектор на месте (при разной длине кидают std::invalid_argument)
    Vector& operator+=(const Vector& rhs);
    Vector& operator-=(const Vector& rhs);
    Vector& operator*=(Scalar alpha);

private:
    std::vector<Scalar> data_;
};

// Возвращают новый вектор
[[nodiscard]] Vector operator+(const Vector& lhs, const Vector& rhs);
[[nodiscard]] Vector operator-(const Vector& lhs, const Vector& rhs);
[[nodiscard]] Vector operator*(Scalar alpha, const Vector& v);
[[nodiscard]] Vector operator*(const Vector& v, Scalar alpha);

// Базовая линейная алгебра (BLAS Level 1)
[[nodiscard]] Scalar dot(const Vector& a, const Vector& b); // Скалярное произведение: sum(a[i] * b[i])
[[nodiscard]] Scalar norm(const Vector& v);                 // Длина (L2-норма): sqrt(dot(v, v))
void axpy(Scalar alpha, const Vector& x, Vector& y);        // y = y + alpha * x (in-place)

} // namespace linlab