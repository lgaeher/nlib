#include "Math.h"

/** \brief Calculates the sum of all elements of a gsl_vector.
 *
 * \param v         gsl_vector 
 * \return          sum over all elements of the vector
 *
 */
double gsl_vector_sum_elements(gsl_vector *v)
{
    g_return_val_if_fail(v != NULL, 0.0);

    //calculate dot product with one-vector
    double sum = 0.0;
    gsl_vector *one_vec = gsl_vector_calloc(v->size);
    gsl_vector_set_all(one_vec, 1);
    gsl_blas_ddot(v, one_vec, &sum);
    gsl_vector_free(one_vec);

    return sum;
}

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
void gsl_vector_dot_product_transpose(double alpha, gsl_vector *a, gsl_vector *b, double beta, gsl_matrix *out)
{
    g_return_if_fail(a != NULL && b != NULL && out != NULL);

    if(out->size1 != a->size || out->size2 != b->size)
    {
        fprintf(stderr, "Size mismatch in function gsl_vector_dot_product_transpose.\n");
        exit(-1);
    }

    //Allocate matrices: a becomes a row matrix, b a column matrix
    gsl_matrix *A = gsl_matrix_calloc(a->size, 1);
    gsl_matrix *B = gsl_matrix_calloc(1, b->size);
    gsl_matrix_set_col(A, 0, a);
    gsl_matrix_set_row(B, 0, b);

    //Multiply matrices using BLAS
    gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, alpha, A, B, beta, out);
    gsl_matrix_free(A);
    gsl_matrix_free(B);
}
