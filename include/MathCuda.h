/**
 *  \brief  This file provides several mathematical operations using CUDA.
 *  \file   MathCuda.h
 *  \author Lennard Gaeher
 *  \date   03/06/2016
 */

#ifdef USE_CUDNN
#ifndef MATH_CUDA_H_INCLUDED
#define MATH_CUDA_H_INCLUDED

#include <cublas_v2.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif 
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

/** \brief  Function to compute a vector's Hadamard-product with another vector using CUDA. In-place operation is allowed.
 * 
 *  \param  a   Pointer to the first vector in device memory.
 *  \param  b   Pointer to the second vector in device memory.
 *  \param  out Pointer to the output vector in device memory.
 *  \param  n   Total number of elements of the vectors.
 *  \return void
 */
void vector_hadamard_product_cuda(DATA_TYPE *a, DATA_TYPE *b, DATA_TYPE *out, uint_fast32_t n);

#ifdef __cplusplus
}
#endif 
#endif //MATH_CUDA_H_INCLUDED
#endif //USE_CUDNN 
