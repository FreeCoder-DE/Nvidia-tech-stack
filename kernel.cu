#include <stdio.h>

__global__ void cudaKernStart() {
    printf("[CUDA C++] Hallo direkt von den NVIDIA GPU-Kernen!\n");
}

int main() {
    cudaKernStart<<<1, 1>>>();
    cudaDeviceSynchronize();
    return 0;
}









