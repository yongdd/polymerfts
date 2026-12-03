/**
 * @file CudaFourierTransform.h
 * @brief FourierTransform on the GPU (cuFFT and the CUDA cosine/sine transforms).
 *
 * A periodic box runs cuFFT (D2Z/Z2D for real fields, Z2Z for complex ones). A box
 * with walls runs CudaMakhoulTransform: one cuFFT of the grid, the DFT along the
 * periodic axes and the cosine or sine series along the walls, as MakhoulTransform
 * on the CPU.
 *
 * The multipliers stay in device memory. A call uploads its fields, transforms
 * and multiplies them on the device and downloads the result, all on the
 * transform's own stream; the call returns when the result is on the host.
 * apply_on_device() takes and gives fields in device memory instead (the LRAM
 * step of CudaAndersonMixing).
 * The device buffers grow to the largest call and are reused. On the device the
 * fields and coefficients of a call start an even number of doubles apart, so
 * that every field handed to cuFFT is aligned to 16 bytes (an odd number of
 * real grid points would misalign every second field).
 *
 * @see FourierTransform for the interface and layouts
 */

#ifndef CUDA_FOURIER_TRANSFORM_H_
#define CUDA_FOURIER_TRANSFORM_H_

#include <complex>
#include <memory>
#include <vector>

#include "CudaCommon.h"
#include "CudaMakhoulTransform.h"
#include "FourierTransform.h"

/// Multiplier values in device memory
template <typename T>
class CudaFourierMultiplier : public FourierMultiplier<T>
{
public:
    CudaFourierMultiplier(const FourierTransform<T>* owner, int n_out, int n_in, bool diagonal)
        : FourierMultiplier<T>(owner, n_out, n_in, diagonal) {}

    CudaDeviceBuffer<cuDoubleComplex> complex_values;   ///< complex coefficients
    CudaDeviceBuffer<double> real_values;               ///< real coefficients
};

template <typename T>
class CudaFourierTransform : public FourierTransform<T>
{
public:
    /**
     * @param cb Computation box; must outlive the transform
     * @param bc Transform of each axis (see FourierTransform)
     */
    CudaFourierTransform(ComputationBox<T>* cb, std::vector<BoundaryCondition> bc);

    /**
     * @brief out = backward(M · forward(in)) of n_fields fields in device memory.
     *
     * The fields are packed on the device, n_grid values apart, as apply() takes them on the
     * host; `in` and `out` may be the same array. M maps n_fields fields to as many (diagonal,
     * or n_in = n_out = n_fields). Returns when `out` is ready.
     */
    void apply_on_device(const FourierMultiplier<T>& multiplier, const CuDeviceData<T>* d_in, int n_fields,
                         CuDeviceData<T>* d_out);

protected:
    std::unique_ptr<FourierMultiplier<T>> store_multiplier(
        const std::complex<double>* values, long long n_values, int n_out, int n_in, bool diagonal) override;
    void apply_impl(const std::vector<FourierTerm<T>>& terms, int n_out, T* out) override;
    void forward_impl(const T* fields, int n_fields, double* coefficients) override;
    void backward_impl(const double* coefficients, int n_fields, T* fields) override;

private:
    using DeviceT = CuDeviceData<T>;

    CudaStream stream_;         ///< declared first: outlives the plans and transforms
    CufftPlan plan_forward_;    ///< periodic boxes: D2Z (real fields) or Z2Z
    CufftPlan plan_backward_;   ///< periodic boxes: Z2D (real fields) or Z2Z
    std::unique_ptr<CudaMakhoulTransform<T>> series_;   ///< boxes with walls (and periodic axes)

    CudaDeviceBuffer<DeviceT> d_fields_;           ///< fields of a call (inputs, then outputs)
    CudaDeviceBuffer<double> d_coefficients_in_;   ///< coefficients of the inputs of a term
    CudaDeviceBuffer<double> d_coefficients_out_;  ///< accumulated output coefficients
    long long field_pitch_ = 0;                    ///< elements of T from one device field to the next
    long long coefficient_pitch_ = 0;              ///< doubles from one field's device coefficients to the next

    /// Copy n_fields packed fields (host fields, or device fields with cudaMemcpyDeviceToDevice) to d_fields_
    void upload_fields(const T* fields, int n_fields, cudaMemcpyKind kind = cudaMemcpyHostToDevice);
    /// Copy the first n_fields fields of d_fields_ to packed fields (host, or device with cudaMemcpyDeviceToDevice)
    void download_fields(T* fields, int n_fields, cudaMemcpyKind kind = cudaMemcpyDeviceToHost);
    /// Copy n_fields coefficient arrays between the packed host layout and the device pitch
    void copy_coefficients(double* destination, const double* source, int n_fields, bool to_device);
    /// Transform the first n_fields fields of d_fields_ into `coefficients` (device)
    void transform_forward(int n_fields, double* d_coefficients);
    /// d_coefficients_out_ (+)= M · d_coefficients_in_, the n_out output fields of a term
    void multiply_term(const FourierMultiplier<T>& multiplier, int n_out, bool accumulate);
    /// Inverse-transform n_fields device coefficients into d_fields_; the coefficients
    /// are scratch afterwards (a periodic real transform overwrites them)
    void transform_backward(double* d_coefficients, int n_fields);
};

#endif
