#include "linlab/eigen.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace linlab {

QRResult qr_decompose(const Matrix& A) {
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();

    if (m == 0 || n == 0) {
        throw std::invalid_argument("Matrix must be non-empty for QR decomposition");
    }

    Matrix R = A;
    Matrix Q = Matrix::identity(m);

    const std::size_t k_max = std::min(m - 1, n);

    std::vector<Scalar> v;
    std::vector<Scalar> w;

    for (std::size_t k = 0; k != k_max; ++k) {
        const std::size_t len = m - k;
        v.resize(len);

        v[0] = R(k, k);
        Scalar norm_subdiag2 = 0.0;
        for (std::size_t p = 1; p != len; ++p) {
            const Scalar val = R(k + p, k);
            v[p] = val;
            norm_subdiag2 += val * val;
        }

        if (norm_subdiag2 == 0.0) {
            continue;
        }

        const Scalar x0 = v[0];
        const Scalar sigma = std::sqrt(x0 * x0 + norm_subdiag2);
        const Scalar alpha = (x0 >= 0.0) ? -sigma : sigma;
        v[0] = x0 - alpha;

        const Scalar norm_v2 = v[0] * v[0] + norm_subdiag2;
        if (norm_v2 == 0.0) {
            continue;
        }
        const Scalar beta = 2.0 / norm_v2;

        const std::size_t rem_cols = n - k - 1;
        if (rem_cols > 0) {
            w.assign(rem_cols, 0.0);

            for (std::size_t i = k; i != m; ++i) {
                const Scalar* row_r = R.row_ptr(i);
                const Scalar v_val = v[i - k];
                for (std::size_t j = k + 1; j != n; ++j) {
                    w[j - k - 1] += v_val * row_r[j];
                }
            }

#pragma omp parallel for schedule(static) if (len * rem_cols >= kOmpMinMatElems)
            for (omp_idx i = static_cast<omp_idx>(k); i < static_cast<omp_idx>(m); ++i) {
                const std::size_t row_idx = static_cast<std::size_t>(i);
                Scalar* row_r = R.row_ptr(row_idx);
                const Scalar factor = beta * v[row_idx - k];
                for (std::size_t j = k + 1; j != n; ++j) {
                    row_r[j] -= factor * w[j - k - 1];
                }
            }
        }

        R(k, k) = alpha;
        for (std::size_t i = k + 1; i != m; ++i) {
            R(i, k) = 0.0;
        }

#pragma omp parallel for schedule(static) if (m * len >= kOmpMinMatElems)
        for (omp_idx i = 0; i < static_cast<omp_idx>(m); ++i) {
            Scalar* row_q = Q.row_ptr(static_cast<std::size_t>(i));
            Scalar dot_val = 0.0;
            for (std::size_t j = k; j != m; ++j) {
                dot_val += row_q[j] * v[j - k];
            }
            const Scalar factor = beta * dot_val;
            for (std::size_t j = k; j != m; ++j) {
                row_q[j] -= factor * v[j - k];
            }
        }
    }

    return QRResult{std::move(Q), std::move(R)};
}

EigenResult eigen_symmetric(const Matrix& A, std::size_t max_iter, double tol) {
    // валидация размеров и симметричности
    const std::size_t n = A.rows();
    if (n == 0 || !A.is_square()) {
        throw std::invalid_argument("Matrix must be non-empty and square for eigen_symmetric");
    }

    Scalar scale = 0.0;
    for (std::size_t i = 0; i != n; ++i) {
        const Scalar* row_i = A.row_ptr(i);
        for (std::size_t j = 0; j != n; ++j) {
            scale = std::max(scale, std::abs(row_i[j]));
        }
    }

    const Scalar sym_limit = tol * std::max(1.0, scale);
    for (std::size_t i = 0; i != n; ++i) {
        for (std::size_t j = i + 1; j != n; ++j) {
            if (std::abs(A(i, j) - A(j, i)) > sym_limit) {
                throw std::invalid_argument("Matrix is not symmetric");
            }
        }
    }

    if (n == 1) {
        return EigenResult{Vector{A(0, 0)}, Matrix::identity(1)};
    }

    // приведение к трехдиагональной форме: A = Q * T * Q^T (отражения Хаусхолдера)
    Matrix T = A;
    Matrix Q = Matrix::identity(n);

    std::vector<Scalar> v;
    std::vector<Scalar> p;
    std::vector<Scalar> w;

    for (std::size_t k = 0; k + 2 < n; ++k) {
        const std::size_t len = n - k - 1;
        v.resize(len);

        v[0] = T(k + 1, k);
        Scalar norm_sub = 0.0;
        for (std::size_t idx = 1; idx != len; ++idx) {
            const Scalar val = T(k + 1 + idx, k);
            v[idx] = val;
            norm_sub += val * val;
        }

        if (norm_sub == 0.0) {
            continue;
        }

        const Scalar v0 = v[0];
        const Scalar sigma = std::sqrt(v0 * v0 + norm_sub);
        const Scalar alpha = (v0 >= 0.0) ? -sigma : sigma;
        v[0] = v0 - alpha;

        const Scalar norm_v2 = v[0] * v[0] + norm_sub;
        if (norm_v2 == 0.0) {
            continue;
        }
        const Scalar beta = 2.0 / norm_v2;

        // шаг А: p = beta * T_sub * v
        p.resize(len);
#pragma omp parallel for schedule(static) if (len * len >= kOmpMinMatElems)
        for (omp_idx r = 0; r < static_cast<omp_idx>(len); ++r) {
            const std::size_t ru = static_cast<std::size_t>(r);
            const Scalar* row_t = T.row_ptr(k + 1 + ru) + (k + 1);
            Scalar sum = 0.0;
            for (std::size_t c = 0; c != len; ++c) {
                sum += row_t[c] * v[c];
            }
            p[ru] = beta * sum;
        }

        // шаг Б: kappa = 0.5 * beta * (v^T * p), w = p - kappa * v
        Scalar v_dot_p = 0.0;
        for (std::size_t idx = 0; idx != len; ++idx) {
            v_dot_p += v[idx] * p[idx];
        }
        const Scalar kappa = 0.5 * beta * v_dot_p;

        w.resize(len);
        for (std::size_t idx = 0; idx != len; ++idx) {
            w[idx] = p[idx] - kappa * v[idx];
        }

        // шаг В: симметричное обновление ранга 2: T_sub <- T_sub - v * w^T - w * v^T
#pragma omp parallel for schedule(static) if (len * len >= kOmpMinMatElems)
        for (omp_idx i = static_cast<omp_idx>(k + 1); i < static_cast<omp_idx>(n); ++i) {
            const std::size_t ri = static_cast<std::size_t>(i);
            Scalar* row_t = T.row_ptr(ri);
            const Scalar vi = v[ri - (k + 1)];
            const Scalar wi = w[ri - (k + 1)];
            for (std::size_t j = k + 1; j != n; ++j) {
                const std::size_t cj = j - (k + 1);
                row_t[j] -= vi * w[cj] + wi * v[cj];
            }
        }

        // зачищаем k-й столбец и k-ю строку
        T(k + 1, k) = alpha;
        T(k, k + 1) = alpha;
        for (std::size_t i = k + 2; i != n; ++i) {
            T(i, k) = 0.0;
            T(k, i) = 0.0;
        }

        // накопление ортогональной матрицы Q <- Q * H
#pragma omp parallel for schedule(static) if (n * len >= kOmpMinMatElems)
        for (omp_idx i = 0; i < static_cast<omp_idx>(n); ++i) {
            Scalar* row_q = Q.row_ptr(static_cast<std::size_t>(i));
            Scalar dot_val = 0.0;
            for (std::size_t j = k + 1; j != n; ++j) {
                dot_val += row_q[j] * v[j - (k + 1)];
            }
            const Scalar factor = beta * dot_val;
            for (std::size_t j = k + 1; j != n; ++j) {
                row_q[j] -= factor * v[j - (k + 1)];
            }
        }
    }

    // извлекаем главную диагональ d и поддиагональ e
    std::vector<Scalar> d(n);
    std::vector<Scalar> e(n - 1);
    for (std::size_t i = 0; i != n; ++i) {
        d[i] = T(i, i);
    }
    for (std::size_t i = 0; i + 1 != n; ++i) {
        e[i] = T(i + 1, i);
    }

    // неявный QR-алгоритм со сдвигом Уилкинсона и вращениями Гивенса
    const Scalar conv_tol = std::min(tol, 1e-13);

    for (std::size_t m = n - 1; m != 0; --m) {
        bool converged = false;

        for (std::size_t iter = 0; iter != max_iter; ++iter) {
            // поиск неразложимого блока [l .. m] (дефляция)
            std::size_t l = m;
            while (l != 0) {
                const Scalar tst = std::abs(d[l - 1]) + std::abs(d[l]);
                if (std::abs(e[l - 1]) <= conv_tol * std::max(tst, scale)) {
                    e[l - 1] = 0.0;
                    break;
                }
                --l;
            }

            if (l == m) {
                converged = true;
                break;
            }

            // сдвиг Уилкинсона по нижнему блоку 2 x 2
            const Scalar delta = 0.5 * (d[m - 1] - d[m]);
            const Scalar sgn = (delta >= 0.0) ? 1.0 : -1.0;
            const Scalar em1 = e[m - 1];
            const Scalar denom = delta + sgn * std::hypot(delta, em1);
            const Scalar mu = (denom == 0.0) ? d[m] : (d[m] - (em1 * em1) / denom);

            // прогон выпуклости (bulge chasing) вращениями Гивенса от l до m - 1
            Scalar x = d[l] - mu;
            Scalar z = e[l];

            for (std::size_t k = l; k != m; ++k) {
                const Scalar r = std::hypot(x, z);
                const Scalar c = (r == 0.0) ? 1.0 : (x / r);
                const Scalar s = (r == 0.0) ? 0.0 : (z / r);

                if (k != l) {
                    e[k - 1] = r;
                }

                const Scalar dk = d[k];
                const Scalar dk1 = d[k + 1];
                const Scalar ek = e[k];

                d[k] = c * c * dk + 2.0 * c * s * ek + s * s * dk1;
                d[k + 1] = s * s * dk - 2.0 * c * s * ek + c * c * dk1;
                e[k] = c * s * (dk1 - dk) + (c * c - s * s) * ek;

                if (k + 1 != m) {
                    x = e[k];
                    z = s * e[k + 1];
                    e[k + 1] *= c;
                }

                // накопление собственных векторов: Q <- Q * G_k
                for (std::size_t i = 0; i != n; ++i) {
                    Scalar* row_q = Q.row_ptr(i);
                    const Scalar q0 = row_q[k];
                    const Scalar q1 = row_q[k + 1];
                    row_q[k] = c * q0 + s * q1;
                    row_q[k + 1] = -s * q0 + c * q1;
                }
            }
        }

        if (!converged) {
            throw std::runtime_error("eigen_symmetric failed to converge within max_iter");
        }
    }

    // сортировка собственных значений по возрастанию и перестановка столбцов V
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&d](std::size_t lhs, std::size_t rhs) {
        if (d[lhs] != d[rhs]) {
            return d[lhs] < d[rhs];
        }
        return lhs < rhs;
    });

    Vector values(n);
    Matrix vectors(n, n);
    for (std::size_t j = 0; j != n; ++j) {
        values[j] = d[order[j]];
    }
    for (std::size_t i = 0; i != n; ++i) {
        Scalar* dst_row = vectors.row_ptr(i);
        const Scalar* src_row = Q.row_ptr(i);
        for (std::size_t j = 0; j != n; ++j) {
            dst_row[j] = src_row[order[j]];
        }
    }

    return EigenResult{std::move(values), std::move(vectors)};
}

}  // namespace linlab