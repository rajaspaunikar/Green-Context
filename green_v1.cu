#include <stdio.h>
#include <stdlib.h>
#include <cuda.h> // Driver API header
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Matrix dimensions
#define M 4096 // rows of A and C
#define N 4096 // columns of B and C
#define K 4096 // columns of A / rows of B

/**
 * @brief Error-checking macro for CUDA Driver API calls
 */
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        CUresult err = call;                                                  \
        if (err != CUDA_SUCCESS) {                                            \
            const char *errName;                                              \
            cuGetErrorName(err, &errName);                                    \
            fprintf(stderr, "CUDA error in %s:%d: %s (%s)\n",                 \
                    __FILE__, __LINE__, errName, #call);                      \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

/**
 * @brief Create Green Context Function
 */
void createGreenContext(CUdevice gpu0 , CUcontext * primaryContextConvertedFromGreenContext , int targetSmCount , unsigned int numberOfPartitions){
    int totalSmCount;

    // 2. Get total SM count on the device
    CUDA_CHECK(cuDeviceGetAttribute(&totalSmCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, gpu0));
    
    if (totalSmCount < 2) {
        printf("Not enough SMs to demonstrate partitioning. (Found %d)\n", totalSmCount);
        cuDevicePrimaryCtxRelease(gpu0);
        return;
    }


    CUdevResource gpuResourceHandle;
    CUdevResourceType type = CU_DEV_RESOURCE_TYPE_SM;

    // Step 1: Get the device's total SM resource handle
    printf("Step 1: Getting total SM resource handle...\n");
    CUresult retVal = cuDeviceGetDevResource(gpu0, &gpuResourceHandle, type);

    printf("Return Value of Cuda Device Get Resource %d\n" , retVal);
    printf("Resource type %d\n" , gpuResourceHandle.type);
    // printf("Minimum Number of SM required to partition this resource %d\n" , gpuResourceHandle.sm.minSmPartitionSize); //Only available in the most latest version 13.0 cuda toolkit
    printf("SM count of this resource %d\n\n" , gpuResourceHandle.sm.smCount);
    // printf("Number of SM that are guaranteed to be run on the same GPC (smCount is a multiple of this value) %d\n\n" , gpuResourceHandle.sm.smCoscheduledAlignment);


    // Step 2: Partition the SM resource
    // We split 'smResource' into numberOfPartitions groups
    // with a minimum size of 'targetSmCount'.
    // The result is 'partitionResource' and the leftovers 'remainingResource'.
    CUdevResource arrayOfPartitionedResource[2];
    CUdevResource remainingResource;
    printf("Step 2: Splitting resources to get a partition of %u SMs...\n", targetSmCount);
    CUDA_CHECK(cuDevSmResourceSplitByCount(
        arrayOfPartitionedResource,
        &numberOfPartitions,
        &gpuResourceHandle,  
        &remainingResource,          
        0,      
        targetSmCount            
    ));
    
    printf("Number of partitions Created %u \n\n" , numberOfPartitions);

    for(int partitionIndex = 0; partitionIndex < numberOfPartitions ; partitionIndex++){
        printf("----------------- Partition Index --------------------- %d\n" , partitionIndex);
        printf("Partition Resource type %d\n" , arrayOfPartitionedResource[partitionIndex].type);
        // printf("Minimum Number of SM required to partition this PARTITION %d\n" , arrayOfPartitionedResource[partitionIndex].sm.minSmPartitionSize); //Only available in the most latest version 13.0 cuda toolkit
        printf("SM count of this Partitioned Resource%d\n\n" , arrayOfPartitionedResource[partitionIndex].sm.smCount);
        // printf("Number of SM of this partition that are guaranteed to be run on the same GPC (smCount is a multiple of this value) %d\n\n" , arrayOfPartitionedResource[partitionIndex].sm.smCoscheduledAlignment);

    }

    printf("----------- Remaining Resource after the partition -----------\n");
    printf("SM Count : %d\n\n" , remainingResource.sm.smCount);


    CUdevResourceDesc resourceDescriptor;
    // Step 3: Generate a resource descriptor from our new partition
    printf("Step 3: Generating resource descriptor...\n");
    CUDA_CHECK(cuDevResourceGenerateDesc(
        &resourceDescriptor,       
        arrayOfPartitionedResource,  
        numberOfPartitions               
    ));

    CUgreenCtx greenContext;
    // Step 4: Create the green context from the descriptor
    // Note : This api will retain the primary context on device dev which is release when green context is destroyed.
    // IMPORTANY : This Api does not set the green context current 
    printf("Step 4: Creating green context...\n");
    CUDA_CHECK(cuGreenCtxCreate(&greenContext, resourceDescriptor, gpu0 , CU_GREEN_CTX_DEFAULT_STREAM));

    // Step 5: Convert the green context into a usable CUcontext
    printf("Step 5: Converting green context to a standard CUcontext...\n");
    CUDA_CHECK(cuCtxFromGreenCtx(primaryContextConvertedFromGreenContext, greenContext));
}



/**
 * @brief Sgemm Naive 
 */
__global__ void sgemm_naive(int m, int n, int k, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < m && y < n) {
    float tmp = 0.0f;
    for (int i = 0; i < k; ++i) {
      tmp += A[x * k + i] * B[i * n + y];
    }
    C[x * n + y] = alpha * tmp + beta * C[x * n + y];
  }
}

int main(int argC , char* argV[]) {

    if (argC > 1) {
        printf("Arguments: \n");
        for (int i = 1; i < argC; ++i) {
            printf(" %s \n" , argV[1]);
        }
    }



    CUdevice gpu0;
    CUcontext primaryContext;
    

    // 1. Initialize Driver API and get a primary context
    CUDA_CHECK(cuInit(0));
    CUDA_CHECK(cuDeviceGet(&gpu0, 0)); // Get device 0
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&primaryContext, gpu0));
    CUDA_CHECK(cuCtxSetCurrent(primaryContext));
    
    
    // We will request a partition
    unsigned int targetSmCount = atoi(argV[1]);
    unsigned int numberOfPartitions = 1;
    printf("Attempting to create a green context with %u SMs...\n\n", targetSmCount);

    // --- Green Context Setup ---

    CUcontext primaryContextConvertedFromGreenContext;
    createGreenContext(gpu0 , &primaryContextConvertedFromGreenContext , targetSmCount , numberOfPartitions);

    // Step 6 : Setting this converted Green context as current context
    printf("Step 6 : Setting this context as the current context for the program\n\n");
    CUDA_CHECK(cuCtxSetCurrent(primaryContextConvertedFromGreenContext));

    printf("\n--- Success! ---\n");
    printf("Created a 'partitionedCtx' backed by a green context.\n");
    printf("Any kernel launched while this context is current will be\n");
    printf("restricted to using only %u SMs.\n", targetSmCount);





    

    // Below GEMM
    // Host matrices
    float *h_A = (float*)malloc(M*K*sizeof(float));
    float *h_B = (float*)malloc(K*N*sizeof(float));
    float *h_C = (float*)malloc(M*N*sizeof(float));

    // Initialize input matrices
    for (int i = 0; i < M*K; i++) h_A[i] = 1.0f;
    for (int i = 0; i < K*N; i++) h_B[i] = 2.0f;

    // Device matrices
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M*K*sizeof(float));
    cudaMalloc(&d_B, K*N*sizeof(float));
    cudaMalloc(&d_C, M*N*sizeof(float));

    cudaMemcpy(d_A, h_A, M*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K*N*sizeof(float), cudaMemcpyHostToDevice);


    const float alpha = 1.0f;
    const float beta  = 0.0f;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // ---------------- Naive Kernel 1 SGEMM ----------------
    dim3 block(32, 32);
    dim3 grid((M + block.x - 1)/block.x, (N + block.y - 1)/block.y);

    cudaMemset(d_C, 0, M*N*sizeof(float)); // reset C

    cudaEventRecord(start, 0);
    sgemm_naive<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float naiveTime = 0.0f;
    cudaEventElapsedTime(&naiveTime, start, stop);

    printf("Naive Kernel 1 SGEMM Time: %fms\n" , naiveTime);


    // --- Cleanup ---
    // CUDA_CHECK(cuCtxDestroy(partitionedCtx));
    // CUDA_CHECK(cuGreenCtxDestroy(greenContext));
    // CUDA_CHECK(cuDevicePrimaryCtxRelease(device));

    return 0;
}