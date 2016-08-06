#include "MathCuda.h"

/** \brief  CUDA-kernel to compute a vector's Hadamard-product with another vector. In-place operation is allowed.
 * 
 *  \param  a   Pointer to the first vector in device memory.
 *  \param  b   Pointer to the second vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Total number of elements of the vectors.
 *  \return void
 */
static __global__ void hadamard_product(DATA_TYPE *a, DATA_TYPE *b, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        out[i] = a[i] * b[i];
    }
} 

#ifdef __cplusplus
extern "C" {
#endif

/** \brief  Function to compute a vector's Hadamard-product with another vector using CUDA. In-place operation is allowed.
 * 
 *  \param  a   Pointer to the first vector in device memory.
 *  \param  b   Pointer to the second vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Total number of elements of the vectors.
 *  \return void
 */
void vector_hadamard_product_cuda(DATA_TYPE *a, DATA_TYPE *b, DATA_TYPE *out, uint_fast32_t n)
{
    uint_fast32_t block_num = ((uint_fast32_t) (n / 512)) + 1; 
    hadamard_product <<<block_num, 512>>>(a, b, out, n);
}

#ifdef __cplusplus
}
#endif
