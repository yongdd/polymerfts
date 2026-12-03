/**
 * @file AndersonMixing.cpp
 * @brief Implementation of AndersonMixing base class.
 *
 * Provides the constructor and SVD-based least-squares solver for the
 * Anderson mixing algorithm. The actual mixing computation is implemented
 * in platform-specific derived classes (CpuAndersonMixing, CudaAndersonMixing).
 *
 * **Anderson Mixing Algorithm:**
 *
 * Given field history {w_i} and residual history {d_i}, find coefficients
 * {a_i} that minimize the linear combination of residuals:
 *
 *     min || Σ a_i d_i ||²  subject to Σ a_i = 1
 *
 * This leads to a least-squares problem solved via SVD (LAPACKE_dgelsd/zgelsd).
 *
 * **Template Instantiations:**
 *
 * - AndersonMixing<double>: Real field mixing
 * - AndersonMixing<std::complex<double>>: Complex field mixing
 */

#include <complex>
#include <algorithm>
#include <vector>
#include <type_traits>
#include <cmath>

// MSVC has no C99 _Complex, the default complex type of LAPACKE: use
// std::complex there. lapacke.h then declares lapack_make_complex_* with C
// linkage returning it (C4190); they are not called here.
#ifdef _MSC_VER
#define lapack_complex_float std::complex<float>
#define lapack_complex_double std::complex<double>
#pragma warning(push)
#pragma warning(disable : 4190)
#endif
#if __has_include(<lapacke.h>)
#include <lapacke.h>
#elif __has_include(<mkl_lapacke.h>)
#include <mkl_lapacke.h>
#else
#error "LAPACKE header not found. Install with: conda install --override-channels -c conda-forge openblas"
#endif
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include "AndersonMixing.h"
#include "CircularBuffer.h"
#include "GridLimits.h"

/**
 * @brief Construct Anderson mixing with given parameters.
 *
 * @param n_var       Number of field variables
 * @param max_hist    Maximum history length for mixing
 * @param start_error Error threshold to begin Anderson mixing
 * @param mix_min     Minimum mixing parameter (prevents instability)
 * @param mix_init    Initial mixing parameter
 */
template <typename T>
AndersonMixing<T>::AndersonMixing(int n_var, int max_hist,
    double start_error, double mix_min, double mix_init)
{
    check_anderson_variables(n_var);

    // The number of variables to be determined
    this->n_var = n_var;
    // Anderson mixing begin if error level becomes less then start_anderson_error
    this->start_error = start_error;
    // Maximum number of histories to calculate new field when using Anderson mixing
    this->max_hist = max_hist;
    // Minimum mixing parameter
    this->mix_min = mix_min;
    // Initialize mixing parameter
    this->mix = mix_init;
    this->mix_init = mix_init;
}

template <typename T>
void AndersonMixing<T>::build_normal_equations(CircularBuffer<T>& dots, T** u, T* v, int n)
{
    if constexpr (std::is_same_v<T, double>)
    {
        // Preserve the arithmetic order of the real-field implementation.
        for (int i = 0; i < n; ++i)
        {
            v[i] = dots.get(0, 0) - dots.get(0, i + 1);
            for (int j = 0; j < n; ++j)
                u[i][j] = dots.get(0, 0)
                          - dots.get(0, i + 1)
                          - dots.get(0, j + 1)
                          + dots.get(std::min(i + 1, j + 1), std::abs(i - j));
        }
    }
    else
    {
        // dots(p,q) = <r_p, r_(p+q)> only stores the upper triangle of the
        // residual products. The lower triangle is its conjugate, not a copy.
        const T norm(std::real(dots.get(0, 0)), 0.0);
        for (int i = 0; i < n; ++i)
        {
            const T past_current = std::conj(dots.get(0, i + 1));
            v[i] = norm - past_current;
            for (int j = i; j < n; ++j)
            {
                T past_product = dots.get(i + 1, j - i);
                if (i == j)
                    past_product = T(std::real(past_product), 0.0);
                u[i][j] = norm - past_current - dots.get(0, j + 1) + past_product;
                if (i == j)
                    u[i][j] = T(std::real(u[i][j]), 0.0);
                else
                    u[j][i] = std::conj(u[i][j]);
            }
        }
    }
}

/**
 * @brief Solve least-squares problem Ua = v via SVD (LAPACKE_dgelsd/zgelsd).
 *
 * Uses SVD decomposition for robust handling of ill-conditioned normal
 * equations (e.g., compressible model with condition number ~100).
 *
 * @param u Input matrix U (n × n), stored as pointer-to-pointer rows
 * @param v Input vector (size n)
 * @param a Output solution vector (size n)
 * @param n System size (number of history entries used)
 */
template <typename T>
void AndersonMixing<T>::find_an(T **u, T *v, T *a, int n)
{
    if (n <= 0) return;

    // Handle n=1 case directly (avoids LAPACK overhead and DLASCL warnings)
    if (n == 1)
    {
        if (std::abs(u[0][0]) > 1e-20)
            a[0] = v[0] / u[0][0];
        else
            a[0] = static_cast<T>(0.0);
        return;
    }

    // Skip LAPACK for zero/tiny matrices and for non-finite input (a diverged
    // iteration). An infinite element makes xerbla print DLASCL warnings to
    // stdout, and a NaN makes LAPACKE return an error; both give no mixing.
    auto is_finite = [](const T& x) { return std::isfinite(std::real(x)) && std::isfinite(std::imag(x)); };
    double max_elem = 0.0;
    bool finite = true;
    for (int i = 0; i < n; i++)
    {
        finite = finite && is_finite(v[i]);
        for (int j = 0; j < n; j++)
        {
            finite = finite && is_finite(u[i][j]);
            max_elem = std::max(max_elem, std::abs(u[i][j]));
        }
    }
    if (max_elem < 1e-20 || !finite)
    {
        for (int i = 0; i < n; i++)
            a[i] = static_cast<T>(0.0);
        return;
    }

    std::vector<double> s(n);  // singular values
    lapack_int rank;
    lapack_int info;

    if constexpr (std::is_same_v<T, double>)
    {
        // Copy to contiguous row-major array for LAPACKE
        std::vector<double> A(n * n);
        std::vector<double> b(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                A[i * n + j] = u[i][j];
            b[i] = v[i];
        }

        info = LAPACKE_dgelsd(LAPACK_ROW_MAJOR, n, n, 1,
                              A.data(), n, b.data(), 1,
                              s.data(), 1e-10, &rank);

        for (int i = 0; i < n; i++)
            a[i] = (info == 0) ? b[i] : 0.0;
    }
    else  // std::complex<double>
    {
        std::vector<std::complex<double>> A(n * n);
        std::vector<std::complex<double>> b(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                A[i * n + j] = u[i][j];
            b[i] = v[i];
        }

        info = LAPACKE_zgelsd(LAPACK_ROW_MAJOR, n, n, 1,
                              reinterpret_cast<lapack_complex_double*>(A.data()), n,
                              reinterpret_cast<lapack_complex_double*>(b.data()), 1,
                              s.data(), 1e-10, &rank);

        for (int i = 0; i < n; i++)
            a[i] = (info == 0) ? b[i] : std::complex<double>(0.0, 0.0);
    }
}

template <typename T>
int AndersonMixing<T>::linear_response_fields(const FourierTransform<T>& fourier,
                                              const FourierMultiplier<T>& multiplier) const
{
    const int n_grid = fourier.get_n_grid();
    if (this->n_var % n_grid != 0)
        throw_with_line_number("The " + std::to_string(this->n_var) + " variables of Anderson mixing are not "
            "whole fields of " + std::to_string(n_grid) + " grid points.");
    const int n_fields = this->n_var / n_grid;
    if (multiplier.get_owner() != &fourier)
        throw_with_line_number("A multiplier is used only with the transform that created it.");
    if (!multiplier.is_diagonal() && (multiplier.get_n_in() != n_fields || multiplier.get_n_out() != n_fields))
        throw_with_line_number("The linear response maps " + std::to_string(n_fields) + " fields to as many, "
            "but the multiplier takes " + std::to_string(multiplier.get_n_in()) + " and gives "
            + std::to_string(multiplier.get_n_out()) + ".");
    return n_fields;
}

template <typename T>
void AndersonMixing<T>::calculate_new_fields_linear_response(
    T* w_new, const T* w_current, const T* w_deriv,
    FourierTransform<T>& fourier, const FourierMultiplier<T>& multiplier,
    double old_error_level, double error_level)
{
    const int n_fields = linear_response_fields(fourier, multiplier);

    // Linear-response step w_lr = w_current + backward(M · forward(w_deriv)), then Anderson
    // mixing of w_lr with the residual w_lr - w_current
    std::vector<T> w_lr(this->n_var);
    std::vector<T> w_step(this->n_var);
    fourier.apply({{&multiplier, w_deriv, n_fields}}, n_fields, w_step.data());
    for (int i = 0; i < this->n_var; ++i)
    {
        w_lr[i] = w_current[i] + w_step[i];
        w_step[i] = w_lr[i] - w_current[i];
    }
    calculate_new_fields(w_new, w_lr.data(), w_step.data(), old_error_level, error_level);
}

// Explicit template instantiation
template class AndersonMixing<double>;
template class AndersonMixing<std::complex<double>>;
