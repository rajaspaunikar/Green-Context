#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <string>
#include <sstream>

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        CUresult err = call;                                              \
        if (err != CUDA_SUCCESS) {                                        \
            const char* errName;                                          \
            cuGetErrorName(err, &errName);                                \
            fprintf(stderr, "CUDA Driver API error in %s:%d: %s (%s)\n",  \
                    __FILE__, __LINE__, errName, #call);                  \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

#define CHECK_RT(call)                                                    \
    do {                                                                  \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess) {                                         \
            std::cerr << "CUDA Runtime error: " << cudaGetErrorString(err)\
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";   \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

// Matrix dimensions
constexpr int M = 4096, N = 4096, K = 4096;

// Print resource info
void printResource(const CUdevResource& res, const char* name) {
    printf("%s → Type: %d, SM Count: %d\n", name, res.type, res.sm.smCount);
}

int createArrayofPrimaryContextFromGreenContext(CUdevice gpu0, CUcontext primaryContextArray[3], int targetSmCount, unsigned int numberOfPartitions)
{
    if (getDeviceInfo(gpu0) == -1)
    {
        return -1;
    }

    CUdevResource gpuResourceHandle;
    getGpuResourceHandle(gpu0, gpuResourceHandle);

    // Step 2: Partition the SM resource
    // We split 'smResource' into numberOfPartitions groups
    // with a minimum size of 'targetSmCount'.
    // The result is 'partitionResource' and the leftovers 'remainingResource'.
    CUdevResource arrayOfPartitionedResource[numberOfPartitions];
    CUdevResource remainingResource;
    printf("Step 2: Splitting resources to get %d partition of %u SMs...\n", numberOfPartitions, targetSmCount);
    CUDA_CHECK(cuDevSmResourceSplitByCount(
        arrayOfPartitionedResource,
        &numberOfPartitions,
        &gpuResourceHandle,
        &remainingResource,
        0,
        targetSmCount));

    printf("Number of partitions Created %u \n\n", numberOfPartitions);

    for (int partitionIndex = 0; partitionIndex < numberOfPartitions; partitionIndex++)
    {
        printf("----------------- Partition Index --------------------- %d\n", partitionIndex);
        printf("Partition Resource type %d\n", arrayOfPartitionedResource[partitionIndex].type);
        // printf("Minimum Number of SM required to partition this PARTITION %d\n" , arrayOfPartitionedResource[partitionIndex].sm.minSmPartitionSize); //Only available in the most latest version 13.0 cuda toolkit
        printf("SM count of this Partitioned Resource = %d\n\n", arrayOfPartitionedResource[partitionIndex].sm.smCount);
        // printf("Number of SM of this partition that are guaranteed to be run on the same GPC (smCount is a multiple of this value) %d\n\n" , arrayOfPartitionedResource[partitionIndex].sm.smCoscheduledAlignment);
    }

    printf("----------- Remaining Resource after the partition -----------\n");
    printf("SM Count : %d\n\n", remainingResource.sm.smCount);

    CUdevResource firstResourcePartition[1], secondResourcePartition[1], thirdResourcePartition[1];
    firstResourcePartition[0] = arrayOfPartitionedResource[0];
    secondResourcePartition[0] = arrayOfPartitionedResource[1];
    thirdResourcePartition[0] = arrayOfPartitionedResource[2];

    CUdevResourceDesc resourceDescriptor1, resourceDescriptor2, resourceDescriptor3;
    // Step 3: Generate a resource descriptor from our new partition
    printf("Step 3: Generating resource descriptor...\n");
    CUDA_CHECK(cuDevResourceGenerateDesc(
        &resourceDescriptor1,
        firstResourcePartition,
        1));

    CUDA_CHECK(cuDevResourceGenerateDesc(
        &resourceDescriptor2,
        secondResourcePartition,
        1));

    CUDA_CHECK(cuDevResourceGenerateDesc(
        &resourceDescriptor3,
        thirdResourcePartition,
        1));

    CUgreenCtx greenContext1, greenContext2, greenContext3;
    // Step 4: Create the green context from the descriptor
    // Note : This api will retain the primary context on device dev which is release when green context is destroyed.
    // IMPORTANY : This Api does not set the green context current
    printf("Step 4: Creating green context...\n");
    CUDA_CHECK(cuGreenCtxCreate(&greenContext1, resourceDescriptor1, gpu0, CU_GREEN_CTX_DEFAULT_STREAM));
    CUDA_CHECK(cuGreenCtxCreate(&greenContext2, resourceDescriptor2, gpu0, CU_GREEN_CTX_DEFAULT_STREAM));
    CUDA_CHECK(cuGreenCtxCreate(&greenContext3, resourceDescriptor3, gpu0, CU_GREEN_CTX_DEFAULT_STREAM));

    CUcontext primaryContext1, primaryContext2, primaryContext3;
    // Step 5: Convert the green context into a usable CUcontext
    printf("Step 5: Converting green context to a standard CUcontext...\n");
    // Convert the green context into a standard CUcontext
    CUDA_CHECK(cuCtxFromGreenCtx(&primaryContext1, greenContext1));
    CUDA_CHECK(cuCtxFromGreenCtx(&primaryContext2, greenContext2));
    CUDA_CHECK(cuCtxFromGreenCtx(&primaryContext3, greenContext3));

    primaryContextArray[0] = primaryContext1;
    primaryContextArray[1] = primaryContext2;
    primaryContextArray[2] = primaryContext3;
    return 1;
}

// Naive SGEMM kernel
__global__ void sgemm_naive(int m, int n, int k, float alpha, const float* A,
                            const float* B, float beta, float* C)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < m && y < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[x * k + i] * B[i * n + y];
        }
        C[x * n + y] = alpha * sum + beta * C[x * n + y];
    }
}

int main()
{
    CUDA_CHECK(cuInit(0));

    CUdevice device;
    CUcontext primaryCtx;
    CUDA_CHECK(cuDeviceGet(&device, 0));
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&primaryCtx, device));
    CUDA_CHECK(cuCtxSetCurrent(primaryCtx));

    // Interactive input
    int numPartitions;
    printf("How many partitions do you want to create? ");
    std::cin >> numPartitions;

    if (numPartitions <= 0 || numPartitions > 10) {
        printf("Invalid number of partitions.\n");
        return -1;
    }

    std::vector<unsigned int> targetSmCounts(numPartitions);
    printf("Enter target SM count for each partition (space-separated, %d values):\n", numPartitions);
    for (int i = 0; i < numPartitions; ++i) {
        std::cin >> targetSmCounts[i];
    }

    // Create partitions
    auto contexts = createPartitionedContexts(device, targetSmCounts);

    if (contexts.empty()) {
        printf("No contexts created. Exiting.\n");
        CUDA_CHECK(cuDevicePrimaryCtxRelease(device));
        return -1;
    }

    // Set first context as current
    CUDA_CHECK(cuCtxSetCurrent(contexts[0]));
    printf("Set context 0 as current (using %d SMs)\n\n", targetSmCounts[0]);

    // Allocate memory (using runtime API - works in any context)
    float *d_A, *d_B, *d_C;
    CHECK_RT(cudaMalloc(&d_A, M * K * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_B, K * N * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_C, M * N * sizeof(float)));

    // Initialize input
    std::vector<float> h_A(M * K, 1.0f), h_B(K * N, 2.0f);
    CHECK_RT(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(32, 32);
    dim3 grid((M + 31) / 32, (N + 31) / 32);

    cudaEvent_t start, stop;
    CHECK_RT(cudaEventCreate(&start));
    CHECK_RT(cudaEventCreate(&stop));

    // Run on first partition
    CHECK_RT(cudaMemset(d_C, 0, M * N * sizeof(float)));
    CHECK_RT(cudaEventRecord(start));
    sgemm_naive<<<grid, block>>>(M, N, K, 1.0f, d_A, d_B, 0.0f, d_C);
    CHECK_RT(cudaEventRecord(stop));
    CHECK_RT(cudaEventSynchronize(stop));
    float time1;
    CHECK_RT(cudaEventElapsedTime(&time1, start, stop));
    printf("SGEMM on Partition 0 (%d SMs): %.3f ms\n", targetSmCounts[0], time1);

    if (contexts.size() >= 2) {
        // Context switch
        CHECK_RT(cudaEventRecord(start));
        CUDA_CHECK(cuCtxSetCurrent(contexts[1]));
        CHECK_RT(cudaEventRecord(stop));
        CHECK_RT(cudaEventSynchronize(stop));
        float switchTime;
        CHECK_RT(cudaEventElapsedTime(&switchTime, start, stop));
        printf("Context switch time (0 → 1): %.3f ms\n", switchTime);

        // Run on second partition
        CHECK_RT(cudaMemset(d_C, 0, M * N * sizeof(float)));
        CHECK_RT(cudaEventRecord(start));
        sgemm_naive<<<grid, block>>>(M, N, K, 1.0f, d_A, d_B, 0.0f, d_C);
        CHECK_RT(cudaGetLastError());
        CHECK_RT(cudaEventRecord(stop));
        CHECK_RT(cudaEventSynchronize(stop));
        float time2;
        CHECK_RT(cudaEventElapsedTime(&time2, start, stop));
        printf("SGEMM on Partition 1 (%d SMs): %.3f ms\n", targetSmCounts[1], time2);
    }

    printf("\nDemo completed successfully!\n");

    // Cleanup
    CHECK_RT(cudaFree(d_A)); CHECK_RT(cudaFree(d_B)); CHECK_RT(cudaFree(d_C));
    CHECK_RT(cudaEventDestroy(start)); CHECK_RT(cudaEventDestroy(stop));

    for (auto ctx : contexts) {
        CUDA_CHECK(cuCtxDestroy(ctx));
    }
    CUDA_CHECK(cuDevicePrimaryCtxRelease(device));

    return 0;
}