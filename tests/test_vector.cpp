#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "linlab/config.hpp"
#include "linlab/vector.hpp"

#include "test_helpers.hpp"

TEST(VectorTest, MoveSemantics) {
    // подготовка данных
    linlab::Vector a{1.0, 2.0, 3.0, 4.0};

    const linlab::Scalar* old_ptr = a.data();

    linlab::Vector b = std::move(a);

    EXPECT_EQ(b.data(), old_ptr);  // адресс должен остаться тем же
    EXPECT_EQ(b.size(), 4);        // размер переехал коректно
    EXPECT_DOUBLE_EQ(b[0], 1.0);   // данные на месте
}

TEST(VectorTest, BasicMath) {
    linlab::Vector v1 = {2.0, -1.0, 0.0};
    linlab::Vector v2 = {1.0, 2.0, 5.0};
    linlab::Vector v3 = {3.0, 4.0};

    // проверка скалярного произведения ортогональных векторов
    EXPECT_NEAR(linlab::dot(v1, v2), 0.0, linlab::kDefaultTol);

    // проверка нормы
    EXPECT_NEAR(linlab::norm(v3), 5.0, linlab::kDefaultTol);

    // проверка умножения на скаляр слева и справа
    linlab::Vector left = 2.0 * v1;
    linlab::Vector res = {4.0, -2.0, 0.0};
    linlab::test::ExpectVectorsNear(left, res);

    linlab::Vector right = v1 * 2.0;
    linlab::test::ExpectVectorsNear(right, res);
}

TEST(VectorTest, AliasingAndEmpty) {
    // подготовка данных
    const linlab::Vector v_orig = {13.0, 12.0, 1.0, -17.0};
    linlab::Vector v1 = v_orig;
    linlab::Vector v2 = v_orig;
    linlab::Vector v3 = v_orig;
    linlab::Vector e1{}, e2{};

    // проверка передачи одного и того же объекта
    v1 += v1;
    linlab::test::ExpectVectorsNear(v1, {26.0, 24.0, 2.0, -34.0});

    v2 -= v2;
    linlab::test::ExpectVectorsNear(v2, linlab::Vector(v2.size(), 0.0));

    linlab::axpy(2.0, v3, v3);
    linlab::test::ExpectVectorsNear(v3, {39.0, 36.0, 3.0, -51.0});

    // проверка пустых векторов
    EXPECT_TRUE(e1.empty());
    EXPECT_EQ(e1.size(), 0);
    EXPECT_NEAR(linlab::dot(e1, e2), 0.0, linlab::kDefaultTol);
    EXPECT_NEAR(linlab::norm(e1), 0.0, linlab::kDefaultTol);

    EXPECT_NO_THROW((void)(e1 + e2));
    EXPECT_NO_THROW(e1 += e2);
    EXPECT_TRUE((e1 + e2).empty());
}

TEST(VectorTest, BoundsAndMismatch) {
    // подготовка данных
    linlab::Vector v = {13.0, 12.0};
    const linlab::Vector cv = {17.0, 23.0};
    linlab::Vector v_other = {33.0, 16.0, 12.0};

    // проверка выхода за границу
    EXPECT_THROW((void)(v.at(2)), std::out_of_range);  // (void) чтобы компилятор не ругался на неиспользуемый результат
    EXPECT_THROW((void)(cv.at(10)), std::out_of_range);

    // проверка не совпадения размеров
    EXPECT_THROW(v += v_other, std::invalid_argument);
    EXPECT_EQ(v.size(), 2);
    EXPECT_THROW(v -= v_other, std::invalid_argument);
    EXPECT_THROW((void)(v + v_other), std::invalid_argument);
    EXPECT_THROW((void)(v - v_other), std::invalid_argument);
    EXPECT_THROW((void)dot(v, v_other), std::invalid_argument);
    EXPECT_THROW(linlab::axpy(7.0, v, v_other), std::invalid_argument);
}

TEST(VectorTest, OpenMPLargeVectors) {
    constexpr std::size_t N = 100000;  // гарантированно больше порога kOmpMinVecSize

    linlab::Vector a(N, 1.0);
    linlab::Vector b(N, 3.0);

    // проверка скалярных операций
    EXPECT_NEAR(linlab::dot(a, b), static_cast<double>(N) * (1.0 * 3.0), 1e-9);
    EXPECT_NEAR(linlab::norm(a), std::sqrt(static_cast<double>(N) * (1.0 * 1.0)), 1e-9);

    // проверка векторных операций
    linlab::test::ExpectVectorsNear(a + b, linlab::Vector(N, 4.0), 1e-9);
    linlab::test::ExpectVectorsNear(a - b, linlab::Vector(N, -2.0), 1e-9);
    linlab::axpy(3.0, a, b);  // b = b + 3.0 * a -> 3.0 + 3.0 * 1.0 = 6.0
    linlab::test::ExpectVectorsNear(b, linlab::Vector(N, 6.0), 1e-9);
}