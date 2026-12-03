#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>

#include "linlab/config.hpp"
#include "linlab/eigen.hpp"
#include "linlab/lu.hpp"
#include "linlab/matrix.hpp"

namespace {

struct TimingResult {
    double avg_ms = 0.0;
    double checksum = 0.0;
};

template <typename Func>
TimingResult measure(Func&& fn, int runs) {
    // прогревочный запуск для стабилизации частот CPU и пула потоков OpenMP
    double total_checksum = fn();

    double total_ms = 0.0;
    for (int r = 0; r < runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        total_checksum += fn();
        const auto end = std::chrono::steady_clock::now();

        total_ms += std::chrono::duration<double, std::milli>(end - start).count();
    }

    // усредняем контрольную сумму по всем прогонам: защищает от DCE и не зависит от числа запусков
    const double avg_checksum = total_checksum / static_cast<double>(runs + 1);
    return {total_ms / static_cast<double>(runs), avg_checksum};
}

void print_gemm_row(const std::string& name,
                    const TimingResult& res,
                    double baseline_ms,
                    double total_gflops) {
    const double speedup = baseline_ms / res.avg_ms;
    const double gflops_per_sec = total_gflops / (res.avg_ms / 1000.0);

    std::cout << std::left << std::setw(32) << name
              << std::right << std::setw(12) << std::fixed << std::setprecision(2) << res.avg_ms
              << std::setw(12) << speedup << "x"
              << std::setw(12) << gflops_per_sec
              << std::setw(16) << std::setprecision(4) << res.checksum << "\n";
}

template <typename Func>
void bench_scaling(const std::string& name,
                   std::size_t n,
                   int runs,
                   int max_threads,
                   Func&& fn) {
    omp_set_num_threads(1);
    const TimingResult single = measure(fn, runs);

    omp_set_num_threads(max_threads);
    const TimingResult multi = measure(fn, runs);

    const double speedup = single.avg_ms / multi.avg_ms;

    std::cout << std::left << std::setw(24) << name
              << std::right << std::setw(8) << n
              << std::setw(14) << std::fixed << std::setprecision(2) << single.avg_ms
              << std::setw(14) << multi.avg_ms
              << std::setw(11) << speedup << "x"
              << std::setw(16) << std::setprecision(4) << multi.checksum << "\n";
}

linlab::Matrix make_dense(std::size_t n) {
    linlab::Matrix A(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            A(i, j) = std::sin(static_cast<double>(i * 3 + j * 7 + 1)) * 0.1;
        }
        // диагональное преобладание гарантирует хорошую обусловленность для LU и inverse
        A(i, i) += 20.0;
    }
    return A;
}

linlab::Matrix make_symmetric(std::size_t n) {
    linlab::Matrix A(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            const double val = std::sin(static_cast<double>(i * 5 + j * 11 + 3));
            A(i, j) = val;
            A(j, i) = val;
        }
    }
    return A;
}

void run_gemm_section(int max_threads) {
    constexpr std::size_t N = 1024;
    constexpr int kFastRuns = 5;
    const double total_gflops = 2.0 * static_cast<double>(N) * N * N / 1e9;

    std::cout << "=== 1. linlab GEMM Benchmark (" << N << " x " << N << ") ===\n";
    std::cout << "OpenMP max threads: " << max_threads << "\n";
    std::cout << "Total FLOPs per multiply: " << std::fixed << std::setprecision(3)
              << total_gflops << " GFLOP\n\n";

    linlab::Matrix A(N, N, 0.0);
    linlab::Matrix B(N, N, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            A(i, j) = static_cast<linlab::Scalar>((i * 3 + j) % 17) * 0.1;
            B(i, j) = static_cast<linlab::Scalar>((i * 5 + j * 2) % 19) * 0.1;
        }
    }

    std::cout << std::left << std::setw(32) << "Implementation"
              << std::right << std::setw(12) << "Time (ms)"
              << std::setw(13) << "Speedup"
              << std::setw(12) << "GFLOP/s"
              << std::setw(16) << "Checksum" << "\n";
    std::cout << std::string(85, '-') << "\n";

    // наивный алгоритм (1 прогон, так как работает долго)
    omp_set_num_threads(1);
    const TimingResult naive_res = measure(
        [&]() {
            const linlab::Matrix C = linlab::matmul_naive(A, B);
            return C(0, 0) + C(N - 1, N - 1);
        },
        1);
    print_gemm_row("matmul_naive (i-j-k, 1T)", naive_res, naive_res.avg_ms, total_gflops);

    // блочный алгоритм на 1 потоке (оценка чистого эффекта кэша и SIMD)
    const TimingResult tiled_1t_res = measure(
        [&]() {
            const linlab::Matrix C = linlab::matmul_tiled(A, B, 64);
            return C(0, 0) + C(N - 1, N - 1);
        },
        kFastRuns);
    print_gemm_row("matmul_tiled (tile=64, 1T)", tiled_1t_res, naive_res.avg_ms, total_gflops);

    // возвращаем все доступные потоки
    omp_set_num_threads(max_threads);

    // перестановка циклов i-k-j + OpenMP
    const TimingResult ikj_res = measure(
        [&]() {
            const linlab::Matrix C = linlab::matmul_ikj(A, B);
            return C(0, 0) + C(N - 1, N - 1);
        },
        kFastRuns);
    print_gemm_row("matmul_ikj (OMP)", ikj_res, naive_res.avg_ms, total_gflops);

    // блочное умножение + OpenMP для разных размеров тайла
    for (std::size_t tile : {32, 64, 128}) {
        const TimingResult tiled_res = measure(
            [&]() {
                const linlab::Matrix C = linlab::matmul_tiled(A, B, tile);
                return C(0, 0) + C(N - 1, N - 1);
            },
            kFastRuns);
        print_gemm_row(
            "matmul_tiled (tile=" + std::to_string(tile) + ", OMP)",
            tiled_res,
            naive_res.avg_ms,
            total_gflops);
    }

    std::cout << "\n";
}

void run_scaling_section(int max_threads) {
    std::cout << "=== 2. linlab OpenMP Scaling Benchmark ===\n";
    std::cout << "OpenMP threads: 1 vs " << max_threads << "\n\n";

    std::cout << std::left << std::setw(24) << "Operation"
              << std::right << std::setw(8) << "Size N"
              << std::setw(14) << "1T (ms)"
              << std::setw(14) << "OMP (ms)"
              << std::setw(12) << "Speedup"
              << std::setw(16) << "Checksum" << "\n";
    std::cout << std::string(88, '-') << "\n";

    // блочное умножение матриц
    {
        constexpr std::size_t N = 1024;
        const linlab::Matrix A = make_dense(N);
        const linlab::Matrix B = make_dense(N);
        bench_scaling("matmul_tiled (64)", N, 3, max_threads, [&]() {
            const linlab::Matrix C = linlab::matmul_tiled(A, B, 64);
            return C(0, 0) + C(N - 1, N - 1);
        });
    }

    // разложение LU с частичным выбором главного элемента
    {
        constexpr std::size_t N = 768;
        const linlab::Matrix A = make_dense(N);
        bench_scaling("lu_decompose", N, 3, max_threads, [&]() {
            const linlab::LUResult res = linlab::lu_decompose(A);
            return res.lu(0, 0) + res.lu(N - 1, N - 1);
        });
    }

    // обращение матрицы через LU
    {
        constexpr std::size_t N = 512;
        const linlab::Matrix A = make_dense(N);
        bench_scaling("inverse", N, 3, max_threads, [&]() {
            const linlab::Matrix inv = linlab::inverse(A);
            return inv(0, 0) + inv(N - 1, N - 1);
        });
    }

    // разложение QR (отражения Хаусхолдера)
    {
        constexpr std::size_t N = 512;
        const linlab::Matrix A = make_dense(N);
        bench_scaling("qr_decompose", N, 3, max_threads, [&]() {
            const linlab::QRResult qr = linlab::qr_decompose(A);
            return qr.R(0, 0) + qr.Q(0, 0);
        });
    }

    // собственные значения и векторы симметричной матрицы
    {
        constexpr std::size_t N = 384;
        const linlab::Matrix S = make_symmetric(N);
        bench_scaling("eigen_symmetric", N, 3, max_threads, [&]() {
            const linlab::EigenResult eig = linlab::eigen_symmetric(S);
            return eig.values[0] + eig.values[N - 1];
        });
    }
}

}  // namespace

int main() {
    const int max_threads = omp_get_max_threads();
    run_gemm_section(max_threads);
    run_scaling_section(max_threads);
    return 0;
}