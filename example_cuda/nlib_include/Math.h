/**
 *  \brief  Provides several mathematical functions operating on the CPU.
 *  \file   Math.h
 *  \author Lennard Gaeher
 *  \date   12/04/2016
 */

#ifndef LIB_MATH_H_INCLUDED
#define LIB_MATH_H_INCLUDED

#include <stdio.h>
#include <glib.h>
#include <gsl/gsl_blas.h>

#ifdef __cplusplus
extern "C" {
#endif 

/** \brief Calculates the sum of all elements of a gsl_vector.
 *
 * \param v         gsl_vector 
 * \return          sum over all elements of the vector
 *
 */
double gsl_vector_sum_elements(gsl_vector *v);

/** \brief Transposes vector b and then calculates the dot-product of vectors a and b, resulting in a matrix.
 *
 *         The resulting operation: out = (alpha * a) * b^T + beta * out
 * 
 * \param alpha     Scaling factor for vector a.
 * \param a         First vector.
 * \param b         Second vector.
 * \param beta      Factor by which out is multiplied before adding the dot-product of a and b^T.
 * \param out       Output matrix which already has been allocated enough memory to hold the result.
                    rows: elements(a); columns: elements(b)
 * \return void
 */
void gsl_vector_dot_product_transpose(double alpha, gsl_vector *a, gsl_vector *b, double beta, gsl_matrix *out);

#ifdef __cplusplus
}
#endif 
#endif // LIB_MATH_H_INCLUDED
