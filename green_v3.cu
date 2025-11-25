#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <vector>

// Matrix dimensions
#define M 4096
#define N 4096
#define K 4096

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        CUresult err = call;                                              \
        if (err != CUDA_SUCCESS) {                                        \
            const char* errName;                                          \
            cuGetErrorName(err, &errName);                                \
            fprintf(stderr, "CUDA error in %s:%d: %s (%s)\n",             \
                    __FILE__, __LINE__, errName, #call);                  \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

#define CHECK_CUDA_ERROR(call)                                            \
    do {                                                                  \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess) {                                         \
            std::cerr << "CUDA Runtime Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";   \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

// Utility: Print resource information
void printResourceInfo(const CUdevResource& res, const char* name) {
    printf("%s:\n", name);
    printf("  Type: %d\n", res.type);
    printf("  SM Count: %d\n\n", res.sm.smCount);
}

// Create multiple partitioned green contexts and return as vector of CUcontext
std::vector<CUcontext> createPartitionedGreenContexts(
    CUdevice device, 
    unsigned int targetSmCountPerPartition, 
    unsigned int numPartitions)
{
    int totalSmCount = 0;
    CUDA_CHECK(cuDeviceGetAttribute(&totalSmCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    
    if (totalSmCount < 2) {
        printf("Not enough SMs to demonstrate partitioning. Found %d SMs.\n", totalSmCount);
        return {};
    }

    if (numPartitions == 0 || targetSmCountPerPartition == 0) {
        printf("Invalid partition parameters.\n");
        return {};
    }

    // Step 1: Get full device SM resource
    CUdevResource fullResource;
    CUDA_CHECK(cuDeviceGetDevResource(device, &fullResource, CU_DEV_RESOURCE_TYPE_SM));
    printResourceInfo(fullResource, "Full Device Resource");

    // Step 2: Split into partitions
    std::vector<CUdevResource> partitions(numPartitions);
    CUdevResource remainingResource{};
    unsigned int actualPartitions = numPartitions;

    printf("Splitting into %u partitions of at least %u SMs each...\n", numPartitions, targetSmCountPerPartition);
    CUDA_CHECK(cuDevSmResourceSplitByCount(
        partitions.data(),
        &actualPartitions,
        &fullResource,
        &remainingResource,
        0,  // flags
        targetSmCountPerPartition
    ));

    printf("Successfully created %u partitions.\n\n", actualPartitions);

    for (unsigned int i = 0; i < actualPartitions; ++i) {
        char name[64];
        sprintf(name, "Partition %u", i);
        printResourceInfo(partitions[i], name);
    }
    printResourceInfo(remainingResource, "Remaining Resource (unused)");

    // Step 3+: Create green contexts from each partition
    std::vector<CUcontext> contexts;

    for (unsigned int i = 0; i < actualPartitions; ++i) {
        CUdevResourceDesc desc{};
        CUDA_CHECK(cuDevResourceGenerateDesc(&desc, &partitions[i], 1));

        CUgreenCtx greenCtx;
        CUDA_CHECK(cuGreenCtxCreate(&greenCtx, desc, device, CU_GREEN_CTX_DEFAULT_STREAM));

        CUcontext ctx;
        CUDA_CHECK(cuCtxFromGreenCtx(&ctx, greenCtx));

        contexts.push_back(ctx);
        printf("Created context %u from partition with %d SMs\n", i, partitions[i].sm.smCount);
    }

    printf("Successfully created %zu partitioned contexts.\n\n", contexts.size());
    return contexts;
}

// Naive SGEMM kernel
__global__ void sgemm_naive(int m, int n, int k, float alpha, const float* A,
                            const float* B, float beta, float* C)
{
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < m && y < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[x * k + i] * B[i * n + y];
        }
        C[x * n + y] = alpha * sum + beta * C[x * n + y];
    }
}

int main(int argc, char* argv[])
{
    if (argc < 2 || argc > 3) {
        printf("Usage: %s <target_SM_count_per_partition> [num_partitions]\n", argv[0]);
        printf("Example: %s 20 3   -> 3 partitions, each with at least 20 SMs\n", argv[0]);
        return -1;
    }

    unsigned int targetSmCount = atoi(argv[1]);
    unsigned int numPartitions = (argc == 3) ? atoi(argv[2]) : 1;

    CUDA_CHECK(cuInit(0));

    CUdevice device;
    CUcontext primaryCtx;

    CUDA_CHECK(cuDeviceGet(&device, 0));
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&primaryCtx, device));
    CUDA_CHECK(cuCtxSetCurrent(primaryCtx));

    printf("=== Creating %u partitioned context(s) with ~%u SMs each ===\n\n", 
           numPartitions, targetSmCount);

    auto partitionedContexts = createPartitionedGreenContexts(device, targetSmCount, numPartitions);

    if (partitionedContexts.empty()) {
        printf("Failed to create partitioned contexts.\n");
        CUDA_CHECK(cuDevicePrimaryCtxRelease(device));
        return -1;
    }

    // Use first context
    CUDA_CHECK(cuCtxSetCurrent(partitionedContexts[0]));
    printf("Set first partitioned context as current (using ~%u SMs)\n\n", targetSmCount);

    // Allocate and initialize matrices
    float *h_A = new float[M * K];
    float *h_B = new float[K * N];
    float *h_C = new float[M * N];

    for (int i = 0; i < M * K; ++i) h_A[i] = 1.0f;
    for (int i = 0; i < K * N; ++i) h_B[i] = 2.0f;

    float *d_A, *d_B, *d_C;
    CHECK_CUDA_ERROR(cudaMalloc(&d_A, M * K * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_B, K * N * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_C, M * N * sizeof(float)));

    CHECK_CUDA_ERROR(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));

    const float alpha = 1.0f, beta = 0.0f;
    dim3 block(32, 32);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    CHECK_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_CUDA_ERROR(cudaEventCreate(&stop));

    // First kernel launch on context 0
    CHECK_CUDA_ERROR(cudaMemset(d_C, 0, M * N * sizeof(float)));
    CHECK_CUDA_ERROR(cudaEventRecord(start));
    sgemm_naive<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    CHECK_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_CUDA_ERROR(cudaEventSynchronize(stop));

    float time1;
    CHECK_CUDA_ERROR(cudaEventElapsedTime(&time1, start, stop));
    printf("SGEMM on Context 0: %.3f ms\n", time1);

    if (partitionedContexts.size() > 1) {
        // Switch to second context
        CHECK_CUDA_ERROR(cudaEventRecord(start));
        CUDA_CHECK(cuCtxSetCurrent(partitionedContexts[1]));
        CHECK_CUDA_ERROR(cudaEventRecord(stop));
        CHECK_CUDA_ERROR(cudaEventSynchronize(stop));

        float switchTime;
        CHECK_CUDA_ERROR(cudaEventElapsedTime(&switchTime, start, stop));
        printf("Context switch time (0 → 1): %.3f ms\n", switchTime);

        // Run kernel on second context
        CHECK_CUDA_ERROR(cudaMemset(d_C, 0, M * N * sizeof(float)));
        CHECK_CUDA_ERROR(cudaEventRecord(start));
        sgemm_naive<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
        CHECK_CUDA_ERROR(cudaGetLastError());
        CHECK_CUDA_ERROR(cudaEventRecord(stop));
        CHECK_CUDA_ERROR(cudaEventSynchronize(stop));

        float time2;
        CHECK_CUDA_ERROR(cudaEventElapsedTime(&time2, start, stop));
        printf("SGEMM on Context 1: %.3f ms\n", time2);
    }

    printf("\n=== Demo completed successfully ===\n");

    // Cleanup
    delete[] h_A; delete[] h_B; delete[] h_C;
    CHECK_CUDA_ERROR(cudaFree(d_A));
    CHECK_CUDA_ERROR(cudaFree(d_B));
    CHECK_CUDA_ERROR(cudaFree(d_C));
    CHECK_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_CUDA_ERROR(cudaEventDestroy(stop));

    // Destroy partitioned contexts (automatically releases green contexts)
    for (auto ctx : partitionedContexts) {
        CUDA_CHECK(cuCtxDestroy(ctx));
    }

    CUDA_CHECK(cuDevicePrimaryCtxRelease(device));

    return 0;
}