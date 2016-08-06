#ifdef USE_DOUBLE
#define DATA_TYPE double                        ///< Datatype used in CUDA layers
#else
#define DATA_TYPE float                         ///< Datatype used in CUDA layers
#endif

#ifdef USE_CUDNN
#include <cublas_v2.h>
#include <stdbool.h>
#include "NLibModuleLoader.h"

/** \brief  CUDA kernel that calculates the Sigmoid function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void sigmoid_activation(DATA_TYPE *in, DATA_TYPE *out, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        DATA_TYPE xin = exp(in[i]);
        out[i] = xin / (1 + xin);
    }
}

/** \brief  CUDA kernel that calculates the first derivative of the Sigmoid function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void sigmoid_activation_derivative(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        DATA_TYPE xin = exp(in[i]);
        out[i] = xin / ((1 + xin) * (1 + xin));
    }
}

/** \brief CUDA kernel to compute the derivative of the Sigmoid function. In-place operation is allowed.
 * 
 *  \param  activation  Pointer to the activation vector in device memory.
 *  \param  out         Pointer to the output vector in device memory. 
 *  \param  n           Total number of elements in both vectors.
 *  \return void
 */ 
static __global__ void fast_sigmoid_derivative(DATA_TYPE *activation, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        out[i] = activation[i] * (1 - activation[i]);
    }
}

/** \brief  Computes the Sigmoid activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_sigmoid_activation_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    sigmoid_activation <<<block_num, 512>>>(in, out, batch_size * neuron_num);
}

/** \brief  Computes the first derivative of the Sigmoid activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  activations Activation vector, or NULL. This must contain the Sigmoid function applied to in if different from NULL.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_sigmoid_activation_derivative_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *activations, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    if(activations)
        fast_sigmoid_derivative <<<block_num, 512>>>(activations, out, batch_size * neuron_num);
    else sigmoid_activation_derivative <<<block_num, 512>>>(in, out, batch_size * neuron_num);
}

#ifdef __cplusplus
extern "C" {
#endif
    
NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "SigmoidCuda";
    def.identifier = "Sigmoid";
    def.uses_cuda = true;
    def.activation.cuda = &nlib_sigmoid_activation_cuda;
    def.derivative.cuda = &nlib_sigmoid_activation_derivative_cuda;
    return &def;
}

#ifdef __cplusplus
}
#endif
#endif
