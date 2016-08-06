#ifdef USE_DOUBLE
#define DATA_TYPE double                        ///< Datatype used in CUDA layers
#else
#define DATA_TYPE float                         ///< Datatype used in CUDA layers
#endif

#ifdef USE_CUDNN
#include <cublas_v2.h>
#include <stdbool.h>
#include "NLibModuleLoader.h"

/// macro to handle an error while executing a CUDA-operation
#define check_cuda_error(status, rt)                                                                \
{                                                                                               \
    if(status != 0)                                                                             \
    {                                                                                           \
        return rt;                                                                           \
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

/** \brief  CUDA kernel that calculates the e-function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void exp_kernel(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        out[i] = exp(in[i]);
    }
}

static __global__ void sumstep(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t stride, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < stride && i < n && (i + stride) < n)
    {
        out[i] = in[i] + in[i + stride]; 
    }
}

/** \brief CUDA kernel to compute the derivative of the Softmax function. In-place operation is allowed.
 * 
 *  \param  activation  Pointer to the activation vector in device memory.
 *  \param  out         Pointer to the output vector in device memory. 
 *  \param  n           Total number of elements in both vectors.
 *  \return void
 */ 
static __global__ void fast_softmax_derivative(DATA_TYPE *activation, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        out[i] = activation[i] * (1 - activation[i]);
    }
}

static DATA_TYPE vector_sum_elements(DATA_TYPE *in, uint_fast32_t n)
{
    DATA_TYPE result = 0.0;
    DATA_TYPE *temp;
    check_cuda_error(cudaMalloc((void**) &temp, (n / 2) * sizeof(DATA_TYPE)), 0);
    uint_fast32_t block_num = ((uint_fast32_t) n / 512) + 1; 
    
    for(uint_fast32_t stride = n / 2; stride > 0; stride >>= 1) 
    {
        sumstep <<<block_num, 512>>>(in, temp, stride, n);
    }
    check_cuda_error(cudaMemcpy(&result, temp, sizeof(DATA_TYPE), cudaMemcpyDeviceToHost), 0);
    check_cuda_error(cudaFree(temp), 0);
    return result;
}

/** \brief  Computes the Softmax activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_softmax_activation_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    exp_kernel <<<block_num, 512>>>(in, out, batch_size * neuron_num);
    for(uint_fast32_t i = 0; i < batch_size; i++)
    {
        DATA_TYPE scale = 1 / vector_sum_elements(in + (i * neuron_num), neuron_num);
        check_cublas_error(CUBLAS_FUNC(scal)(cuhandle, neuron_num, &scale, out, 1));
    }
}

/** \brief  Computes the first derivative of the Softmax activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  activations Activation vector, or NULL. This must contain the Softmax function applied to in if different from NULL.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_softmax_activation_derivative_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *activations, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    if(activations)
        fast_softmax_derivative <<<block_num, 512>>>(activations, out, batch_size * neuron_num);
    else 
    {
        nlib_softmax_activation_cuda(cuhandle, in, out, batch_size, neuron_num);
        fast_softmax_derivative <<<block_num, 512>>>(out, out, batch_size * neuron_num);
    }
}

#ifdef __cplusplus
extern "C" {
#endif
    
NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "SoftmaxCuda";
    def.identifier = "Softmax";
    def.uses_cuda = true;
    def.activation.cuda = &nlib_softmax_activation_cuda;
    def.derivative.cuda = &nlib_softmax_activation_derivative_cuda;
    return &def;
}

#ifdef __cplusplus
}
#endif
#endif
