#include "linlab/vector.hpp"
#include "linlab/config.hpp"

#include <omp.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace linlab {
// конаструкторы
Vector::Vector(std::size_t n, Scalar init) : data_(n, init) {};
Vector::Vector(std::initializer_list<Scalar> values) : data_(values) {};

// методы размеров и сырого доступа
std::size_t Vector::size() const noexcept { return data_.size(); };
bool Vector::empty() const noexcept { return data_.empty(); };
Scalar* Vector::data() noexcept { return data_.data(); };
const Scalar* Vector::data() const noexcept { return data_.data(); };

// доступ к элементам
Scalar& Vector::operator[](std::size_t i) noexcept { return data_[i]; };
const Scalar& Vector::operator[](std::size_t i) const noexcept { return data_[i]; };
Scalar& Vector::at(std::size_t i) { return data_.at(i); };
const Scalar& Vector::at(std::size_t i) const { return data_.at(i); };

// in-place составные операторы
Vector& Vector::operator+=(const Vector& rhs) {
    if (data_.size() != rhs.size()) {
        throw std::invalid_argument("Vector size mismatch");
    }
    Scalar* dst = data_.data();
    const Scalar* src = rhs.data();
    if (data_.size() >= kOmpMinVecSize) {
#pragma omp parallel for
        for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
            dst[i] += src[i];
        }

    } else {
        for (std::size_t i = 0; i < data_.size(); ++i) {
            dst[i] += src[i];
        }
    }
    return *this;
};

Vector& Vector::operator-=(const Vector& rhs) {
    if (data_.size() != rhs.size()) {
        throw std::invalid_argument("Vector size mismatch");
    }
    Scalar* dst = data_.data();
    const Scalar* src = rhs.data();
    if (data_.size() >= kOmpMinVecSize) {
#pragma omp parallel for
        for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
            dst[i] -= src[i];
        }

    } else {
        for (std::size_t i = 0; i < data_.size(); ++i) {
            dst[i] -= src[i];
        }
    }
    return *this;
};

Vector& Vector::operator*=(Scalar alpha) {
    Scalar* dst = data_.data();

    if (data_.size() >= kOmpMinVecSize) {
#pragma omp parallel for
        for (omp_idx i = 0; i < static_cast<omp_idx>(data_.size()); ++i) {
            dst[i] *= alpha;
        }

    } else {
        for (std::size_t i = 0; i < data_.size(); ++i) {
            dst[i] *= alpha;
        }
    }
    return *this;
};

// out-of-place методы
Vector operator+(const Vector& lhs, const Vector& rhs) {
    Vector res = lhs;
    res += rhs;
    return res;
}

Vector operator-(const Vector& lhs, const Vector& rhs) {
    Vector res = lhs;
    res -= rhs;
    return res;
}

Vector operator*(Scalar alpha, const Vector& v) {
    Vector res = v;
    res *= alpha;
    return res;
}

Vector operator*(const Vector& v, Scalar alpha) {
    Vector res = v;
    res *= alpha;
    return res;
}

//
Scalar dot(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector size mismatch");
    }
    Scalar sum = 0.0;
    const Scalar* pa = a.data();
    const Scalar* pb = b.data();
    if (a.size() >= kOmpMinVecSize) {
#pragma omp parallel for reduction(+ : sum)
        for (omp_idx i = 0; i < static_cast<omp_idx>(a.size()); ++i) {
            sum += pa[i] * pb[i];
        }

    } else {
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += pa[i] * pb[i];
        }
    }
    return sum;
}

Scalar norm(const Vector& v) {
    return std::sqrt(dot(v, v));
}

void axpy(Scalar alpha, const Vector& x, Vector& y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("Vector size mismatch");
    }
    const Scalar* px = x.data();
    Scalar* py = y.data();
    if (x.size() >= kOmpMinVecSize) {
#pragma omp parallel for
        for (omp_idx i = 0; i < static_cast<omp_idx>(y.size()); ++i){
            py[i] = py[i] + alpha * px[i];
        }
    }
    else{
        for (std::size_t i = 0; i < y.size(); ++i){
            py[i] = py[i] + alpha * px[i];
        } 
    }
}
}  // namespace linlab
