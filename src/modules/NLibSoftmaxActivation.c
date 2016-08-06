#include "NLibError.h"    
#include "NLibModuleLoader.h"
#include "Util.h"
#include <gsl/gsl_vector.h>
#include <fenv.h>

#ifdef __cplusplus
extern "C" {
#endif

/** \brief Applies the e-function elementwise to a vector.
 *
 * \param in    input vector
 * \param out   output vector
 * \return void
 */
static void exp_vector(gsl_vector *in, gsl_vector *out)
{
    for(uint_fast32_t i = 0; i < in->size; i++)
        gsl_vector_set(out, i, exp(gsl_vector_get(in, i)));
}

/** \brief Applies the Softmax-function elementwise to a vector.
 *
 *  \param in           Input vector. batch_size * neuron_num elements.
 *  \param out          Output vector. batch_size * neuron_num elements.
 *  \param batch_size   Number of elements per batch.
 *  \param neuron_num   Number of neurons of the layer.
 * \return void
 */
static void nlib_activation_softmax_vector(gsl_vector *in, gsl_vector *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(in->size != out->size || in->size != batch_size * neuron_num)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_activation_softmax_vector.");
        nlib_on_error(err); 
        return;
    }
    
    exp_vector(in, out);
    feclearexcept(FE_ALL_EXCEPT);
    for(uint_fast32_t i = 0; i < batch_size; i++)
    {
        gsl_vector_view curr_element = gsl_vector_subvector(out, i * neuron_num, neuron_num);
        double sum = gsl_vector_sum_elements(&curr_element.vector);
        gsl_vector_scale(&curr_element.vector, 1/sum);
    }
    if(fetestexcept(FE_OVERFLOW | FE_UNDERFLOW))
    {
        //TODO: throw error
        return;
    }
}

/** \brief Applies the Softmax-function's first derivative elementwise to a vector.
 *
 *  \param in           Input vector. batch_size * neuron_num elements.
 *  \param activations  The activation vector, or NULL. This must contain the Softmax function applied to in if different from NULL.
 *  \param out          Output vector. batch_size * neuron_num elements.
 *  \param batch_size   Number of elements per batch.
 *  \param neuron_num   Number of neurons of the layer.
 * \return void
 */
static void nlib_activation_softmax_derivative_vector(gsl_vector *in, gsl_vector *activations, gsl_vector *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(in->size != out->size || in->size != batch_size * neuron_num)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_activation_softmax_derivative_vector.");
        nlib_on_error(err); 
        return;
    }

    if(activations)
    {
        gsl_vector_set_all(out, 1.0);
        gsl_vector_sub(out, activations);
        gsl_vector_mul(out, activations);
    }
    else
    {
        //Apply softmax function
        nlib_activation_softmax_vector(in, out, batch_size, neuron_num);
        //Calculate 1- softmax
        gsl_vector *temp = gsl_vector_alloc(batch_size * neuron_num);
        gsl_vector_set_all(temp, 1);
        gsl_vector_sub(temp, out);
        //multiply
        gsl_vector_mul(out, temp);
        gsl_vector_free(temp);
    }
}

NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "SoftmaxNoCuda";
    def.identifier = "Softmax";
    def.uses_cuda = false;
    def.activation.nocuda = &nlib_activation_softmax_vector;
    def.derivative.nocuda = &nlib_activation_softmax_derivative_vector;
    return &def;
}

#ifdef __cplusplus
}
#endif
