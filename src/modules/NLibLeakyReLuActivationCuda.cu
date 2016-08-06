#ifdef USE_DOUBLE
#define DATA_TYPE double                        ///< Datatype used in CUDA layers
#else
#define DATA_TYPE float                         ///< Datatype used in CUDA layers
#endif

#ifdef USE_CUDNN
#include <cublas_v2.h>
#include <stdbool.h>
#include "NLibModuleLoader.h"

#define LEAKY_RELU_MUL 0.01

/** \brief  CUDA-kernel that calculates the leaky ReLu-function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void leaky_relu_activation(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        DATA_TYPE val = in[i];
        out[i] = val >= 0.0 ? val : LEAKY_RELU_MUL * val;
    }
}

/** \brief  CUDA-kernel that calculates the first derivative of the leaky ReLu-function. In-place operation is allowed.
 * 
 *  \param  in  Pointer to the input vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Number of elements in both vectors.
 *  \return void
 */
static __global__ void leaky_relu_activation_derivative(DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        //From a mathematical POV, this is not correct: The ReLu function is not differentiable at x=0.
        //This code handles a value of 0 to be smaller than 0
        out[i] = in[i] > 0.0 ? 1.0 : LEAKY_RELU_MUL;
    }
}

/** \brief  Computes the leaky ReLu activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_leaky_relu_activation_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    leaky_relu_activation <<<block_num, 512>>>(in, out, batch_size * neuron_num);
}

/** \brief  Computes the first derivative of the leaky ReLu activation function using CUDA.
 * 
 *  \param  cuhandle    cuBLAS handle to use.
 *  \param  in          Pointer to the input vector in device memory.
 *  \param  activations Activation vector, or NULL.
 *  \param  out         Pointer to the output vector in device memory.
 *  \param  batch_size  Number of elements per batch.
 *  \param  neuron_num  Number of neurons.
 *  \return void
 */
void nlib_leaky_relu_activation_derivative_cuda(cublasHandle_t cuhandle, DATA_TYPE *in, DATA_TYPE *activations, DATA_TYPE *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    uint_fast32_t block_num = ((uint_fast32_t) (batch_size * neuron_num) / 512) + 1; 
    leaky_relu_activation_derivative <<<block_num, 512>>>(in, out, batch_size * neuron_num);
}

#ifdef __cplusplus
extern "C" {
#endif
    
NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "LeakyReLuCuda";
    def.identifier = "LeakyReLu";
    def.uses_cuda = true;
    def.activation.cuda = &nlib_leaky_relu_activation_cuda;
    def.derivative.cuda = &nlib_leaky_relu_activation_derivative_cuda;
    return &def;
}

#ifdef __cplusplus
}
#endif
#undef LEAKY_RELU_MUL
#endif
