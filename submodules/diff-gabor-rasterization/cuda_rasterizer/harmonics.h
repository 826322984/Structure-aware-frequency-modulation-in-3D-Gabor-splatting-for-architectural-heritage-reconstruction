// Shared CUDA/host equations. Host tests exercise the actual native derivatives.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define GABOR_HD __host__ __device__
#else
#define GABOR_HD
#endif

GABOR_HD inline float gabor_harmonic_a(float dc, float ac, float theta) {
    return dc + 0.5f * ac * cosf(theta);
}
GABOR_HD inline float gabor_harmonic_b(float dc, float ac, float theta) {
    return dc - 0.5f * ac * cosf(theta);
}
GABOR_HD inline float gabor_phase_derivative(float contrast_adjoint, float ac, float theta) {
    return -0.5f * contrast_adjoint * ac * sinf(theta);
}
GABOR_HD inline float gabor_frequency_derivative(float contrast_adjoint, float ac, float theta, float local_dot) {
    return gabor_phase_derivative(contrast_adjoint, ac, theta) * 6.283185307179586f * local_dot;
}
