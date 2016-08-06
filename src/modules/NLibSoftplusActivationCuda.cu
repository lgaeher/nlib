#ifdef USE_DOUBLE
#define DATA_TYPE double                        ///< Datatype used in CUDA layers
#else
#define DATA_TYPE float                         ///< Datatype used in CUDA layers
#endif

#ifdef USE_CUDNN
#include <cublas_v2.h>
#include <stdbool.h>
#include "NLibModuleLoader.h"

/** \brief  CUDA-kernel that calculates the Softplus-function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void softplus_activation(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        out[i] = log(1 + exp(in[i]));
    }
}

/** \brief  CUDA-kernel that calculates the first derivative of the Softplus-function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void softplus_activation_derivative(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        out[i] = 1 / (1 + exp(-in[i]));
    }
}

/** \brief  Computes the Softplus activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_softplus_activation_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    softplus_activation <<<block_num, 512>>>(in, out, batch_size * neuron_num);
}

/** \brief  Computes the first derivative of the Softplus activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  activations Activation vector, or NULL.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_softplus_activation_derivative_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *activations, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    softplus_activation_derivative <<<block_num, 512>>>(in, out, batch_size * neuron_num);
}

#ifdef __cplusplus
extern "C" {
#endif
    
NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "SoftplusCuda";
    def.identifier = "Softplus";
    def.uses_cuda = true;
    def.activation.cuda = &nlib_softplus_activation_cuda;
    def.derivative.cuda = &nlib_softplus_activation_derivative_cuda;
    return &def;
}

#ifdef __cplusplus
}
#endif
#endif
