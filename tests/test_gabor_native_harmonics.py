"""Finite-difference the same C++ equations invoked by the CUDA kernels."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class NativeHarmonicsTests(unittest.TestCase):
    def test_host_compiled_phase_and_frequency_derivatives(self):
        compiler = shutil.which('g++')
        if not compiler:
            self.skipTest('g++ unavailable')
        header_dir = Path(__file__).resolve().parents[1] / 'submodules/diff-gabor-rasterization/cuda_rasterizer'
        source = r'''
#include "harmonics.h"
#include <cstdio>
float field(float ac, float f, float phi) {
    float theta = 6.283185307179586f*f*0.31f+phi;
    return 0.8f*gabor_harmonic_a(0.2f, ac, theta)
         + 0.2f*gabor_harmonic_b(0.3f, ac, theta);
}
int main() {
    for (float ac : {0.0f, 0.1f, 1.0f, -0.2f}) {
        float eps=0.001f, f=0.7f, phi=0.4f;
        float theta=6.283185307179586f*f*0.31f+phi;
        float fd_phi=(field(ac,f,phi+eps)-field(ac,f,phi-eps))/(2*eps);
        float fd_f=(field(ac,f+eps,phi)-field(ac,f-eps,phi))/(2*eps);
        if (fabsf(fd_phi-gabor_phase_derivative(0.6f,ac,theta))>5e-5f) return 1;
        if (fabsf(fd_f-gabor_frequency_derivative(0.6f,ac,theta,0.31f))>5e-5f) return 2;
    }
    return 0;
}
'''
        # initializer_list is required by portable range-for over braced values.
        source = '#include <initializer_list>\n' + source
        with tempfile.TemporaryDirectory() as tmp:
            cpp, executable = Path(tmp)/'check.cpp', Path(tmp)/'check'
            cpp.write_text(source)
            subprocess.run([compiler, '-std=c++14', '-O2', '-I', str(header_dir), str(cpp), '-o', str(executable)], check=True, capture_output=True)
            subprocess.run([str(executable)], check=True, capture_output=True)
