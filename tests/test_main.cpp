#include <gtest/gtest.h>
#include <omp.h>

#include "linlab/config.hpp"

TEST(EnvironmentTest, OpenMPParallelReduction) {
#ifdef _OPENMP
    EXPECT_GT(_OPENMP, 0);
    EXPECT_GT(omp_get_max_threads(), 1);

    // задаем верхнюю границу и ожидаемый результат
    constexpr linlab::omp_idx N = 10000;
    constexpr long long expected = static_cast<long long>(N) * (N + 1) / 2;  // 50005000
    long long sum = 0;

// параллельно суммируем числа с помощью reduction
#pragma omp parallel for reduction(+ : sum)
    for (linlab::omp_idx i = 1; i <= N; ++i) {
        sum += i;
    }

    // сверяем результат с формулой
    EXPECT_EQ(sum, expected);
#else
    FAIL() << "Макрос _OPENMP не определен! Проверьте подключение OpenMP::OpenMP_CXX в CMakeLists.txt.";
#endif
}