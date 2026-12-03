#pragma once
#include <cstddef>

namespace linlab {

// 64-битный double: float не хватает точности для матричных разложений
using Scalar = double;
// pнаковый индекс для циклов OpenMP (MSVC запрещает беззнаковый size_t)
using omp_idx = std::ptrdiff_t;

// размер блока для умножения матриц: 64x64 double = 32 КБ, помещается в кэш CPU
inline constexpr std::size_t kTileSize = 64;

// порог длины вектора (~128 КБ). если вектор короче быстрее посчитать в 1 потоке без запуска OpenMP
inline constexpr std::size_t kOmpMinVecSize = 16384;

// порог элементов матрицы (~128x128) для включения OpenMP в базовых операциях
inline constexpr std::size_t kOmpMinMatElems = 16384;

// порог объема работы M*N*K (64^3) для распараллеливания умножения матриц A * B
inline constexpr std::size_t kOmpMinGemmOps = 262144;

// запас над погрешностью округления double
inline constexpr double kDefaultTol = 1e-12;

}  // namespace linlab