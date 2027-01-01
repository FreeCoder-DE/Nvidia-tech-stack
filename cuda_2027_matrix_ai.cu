%%writefile cuda_2027_matrix_ai.cu
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

// Echter CUDA-Kernel für 2027: Skalierung und Bias-Addition für 20 Millionen KI-Gewichte
__global__ void scaleTensor2027(const float* input, float* output, float scale, float bias, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = input[idx] * scale + bias;
        output[idx] = (val > 0.0f) ? val : 0.0f; // ReLU-Aktivierung integriert!
    }
}

int main() {
    const int N = 20000000; // 20 Millionen KI-Tensor-Elemente
    size_t bytes = N * sizeof(float);

    std::vector<float> h_in(N, 1.5f);
    std::vector<float> h_out(N, 0.0f);

    float *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    scaleTensor2027<<<blocks, threads>>>(d_in, d_out, 2.0f, -0.5f, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    std::cout << "=== NVIDIA CUDA NEUJAHRS-BENCHMARK 2027 ===" << std::endl;
    std::cout << "Verarbeitete Tensor-Werte : " << N << std::endl;
    std::cout << "Tesla T4 Rechenzeit       : " << ms << " ms" << std::endl;
    std::cout << "Ergebnis-Check (Index 0)  : " << h_out[0] << " (Erwartet: 2.5)" << std::endl;

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}


%%bash
nvcc -O3 -arch=sm_75 cuda_2027_matrix_ai.cu -o cuda_2027
./cuda_2027
