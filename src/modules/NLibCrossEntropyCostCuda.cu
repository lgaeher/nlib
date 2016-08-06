#include "NLibModuleLoader.h"
#include <stdbool.h>

#ifdef USE_CUDNN
#include <cublas_v2.h>
#include <cuda_runtime.h>

/// macro to handle an error while executing a CUDA-operation
#define check_cuda_error(status)                                                                \
{                                                                                               \
    if(status != 0)                                                                             \
    {                                                                                           \
        return;                                                                           \
    }                                                                                           \
}

/// macro to handle an error while executing a cuBLAS-operation
#define check_cublas_error(status)                                                                  \
{                                                                                                   \
    if(status != CUBLAS_STATUS_SUCCESS)                                                             \
    {                                                                                               \
        return;                                                                               \
    }                                                                                               \
}

#define CUBLAS_FUNC_I(a, b) cublas ##b ##a

//Macros and constants to define datatypes used in CUDA layers
#ifdef USE_DOUBLE
#define DATA_TYPE double                        ///< Datatype used in CUDA layers
#define DATA_TYPE_CU CUDNN_DATA_DOUBLE          ///< CUDNN datatype
/** Macro that generates the appropiate function name for a cuBLAS-function. 
    The second parameter for CUBLAS_FUNC_I has to be changed according to the datatype: S if float is used, D if double is used*/
#define CUBLAS_FUNC(a) CUBLAS_FUNC_I(a, D)
#else
#define DATA_TYPE float                         ///< Datatype used in CUDA layers
#define DATA_TYPE_CU CUDNN_DATA_FLOAT           ///< CUDNN datatype
/** Macro that generates the appropiate function name for a cuBLAS-function. 
    The second parameter for CUBLAS_FUNC_I has to be changed according to the datatype: S if float is used, D if double is used*/
#define CUBLAS_FUNC(a) CUBLAS_FUNC_I(a, S)
#endif

/** \brief  Calculates the output error with the CrossEntropy cost.
 * 
 *  \param  cuhandle            cuBLAS-handle which the operation shall use.
 *  \param  activations         Pointer to the output activation vector in device memory.
 *  \param  desired_output      Pointer to the desired output vector in device memory.
 *  \param  weighted_sums       Pointer to the weighted sums vector in device memory.
 *  \param  out                 Pointer to the output vector in device memory. 
 *  \param  acderivative        Pointer to the function calculating the first derivative of the output activation function.
 *  \param  batch_size          Number of elements per batch.
 *  \param  neuron_num          Number of output neurons.
 *  \return void
 */
void nlib_cross_entropy_cost_output_error_cuda(cublasHandle_t cuhandle, DATA_TYPE *activations, DATA_TYPE *desired_output, DATA_TYPE *weighted_sums, DATA_TYPE *out, 
                                               NLibActivationModuleDerivativeCuda acderivative, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    DATA_TYPE alpha = -1.0;
    check_cuda_error(cudaMemcpy(out, activations, batch_size * neuron_num * sizeof(DATA_TYPE), cudaMemcpyDeviceToDevice));
    check_cublas_error(CUBLAS_FUNC(axpy)(cuhandle, batch_size * neuron_num, &alpha, desired_output, 1, out, 1));
}

#ifdef __cplusplus
extern "C" {
#endif
NLibCostModuleMetaDef *nlib_cost_module_get_meta_def()
{
    static NLibCostModuleMetaDef def;
    def.name = "CrossEntropyCuda";
    def.identifier = "CrossEntropy";
    def.uses_cuda = true;
    def.output_error.cuda = &nlib_cross_entropy_cost_output_error_cuda;
    return &def;
}

#ifdef __cplusplus
}
#endif
#endif
