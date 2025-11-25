#include <stdio.h>
#include <stdlib.h>
#include <cuda.h> // Driver API header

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


int main() {
    CUdevice device;
    CUcontext primaryCtx;
    int smCount = 0;

    // 1. Initialize Driver API and get a primary context
    CUDA_CHECK(cuInit(0));
    CUDA_CHECK(cuDeviceGet(&device, 0)); // Get device 0
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&primaryCtx, device));
    CUDA_CHECK(cuCtxSetCurrent(primaryCtx));

    // 2. Get total SM count on the device
    CUDA_CHECK(cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    
    if (smCount < 2) {
        printf("Not enough SMs to demonstrate partitioning. (Found %d)\n", smCount);
        cuDevicePrimaryCtxRelease(device);
        return 0;
    }

//     int minPartitionSize = 0;
// CUDA_CHECK(cuDeviceGetAttribute(&minPartitionSize, CU_DEVICE_ATTRIBUTE_MIN_SM_PARTITION_SIZE, device));
// printf("Device's minimum SM partition size: %d\n", minPartitionSize);
    
    // We will request a partition of 2 SMs
    unsigned int targetSmCount = 2;
    printf("Total SMs on device: %d\n", smCount);
    printf("Attempting to create a green context with %u SMs...\n\n", targetSmCount);

    // --- Green Context Setup ---

    // CUdevicep smResource;
    CUdevResource partitionResource;
    CUdevResource remainingResource;
    CUdevResourceDesc resourceDesc;
    CUgreenCtx greenCtx;
    CUcontext partitionedCtx;
    unsigned int nbGroups = 1;
    CUdevResource resource;
    CUdevResourceType type = CU_DEV_RESOURCE_TYPE_SM;

    // Step 1: Get the device's total SM resource handle
    printf("Step 1: Getting total SM resource handle...\n");
    CUresult retVal = cuDeviceGetDevResource(device, &resource, type);

    printf("ret val %d\n" , retVal);
    printf("res type %d\n" , resource.type);
    // printf("res type %d\n" , resource.sm.minSmPartitionSize); //Only available in the most latest version



    // Step 2: Partition the SM resource
    // We ask to split 'smResource' into 1 group ('nbGroups'=1)
    // with a minimum size of 'targetSmCount'.
    // The result is 'partitionResource' and the leftovers 'remainingResource'.
    printf("Step 2: Splitting resources to get a partition of %u SMs...\n", targetSmCount);
    CUDA_CHECK(cuDevSmResourceSplitByCount(
        &partitionResource,// Output: The new partition
        &nbGroups,
        &resource,  // Output: The remaining SMs
        &remainingResource,          // Input: Total SMs
        0,       // Minimum SMs for our partition
        targetSmCount               // Flags (0 for default)
    ));

    printf("res partition sm count %d\n" , partitionResource.sm.smCount); //Only available in the most latest version
    printf("remaining partition sm count %d\n" , remainingResource.sm.smCount); //Only available in the most latest version
    // unsigned int resourcesPassed = partitionResource.sm.smCount;

    // Step 3: Generate a resource descriptor from our new partition
    printf("Step 3: Generating resource descriptor...\n");
    CUDA_CHECK(cuDevResourceGenerateDesc(
        &resourceDesc,       // Output: The descriptor
        &partitionResource,  // Input: The resource handle to describe
        1                   // Number of resources in the handle
    ));

    // Step 4: Create the green context from the descriptor
    printf("Step 4: Creating green context...\n");
    CUDA_CHECK(cuGreenCtxCreate(&greenCtx, resourceDesc, device , CU_GREEN_CTX_DEFAULT_STREAM));

    // Step 5: Convert the green context into a usable CUcontext
    printf("Step 5: Converting green context to a standard CUcontext...\n");
    CUDA_CHECK(cuCtxFromGreenCtx(&partitionedCtx, greenCtx));

    printf("\n--- Success! ---\n");
    printf("Created a 'partitionedCtx' backed by a green context.\n");
    printf("Any kernel launched while this context is current will be\n");
    printf("restricted to using only %u SMs.\n", targetSmCount);

    // --- Cleanup ---
    // CUDA_CHECK(cuCtxDestroy(partitionedCtx));
    CUDA_CHECK(cuGreenCtxDestroy(greenCtx));
    CUDA_CHECK(cuDevicePrimaryCtxRelease(device));

    return 0;
}

//--- TODO --- 
//1. cleanup the code
//2. create many green contexts and switch contexts with kernels
//3. create threads in each context