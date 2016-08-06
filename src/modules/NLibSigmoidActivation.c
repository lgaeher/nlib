#include "NLibError.h"    
#include "NLibModuleLoader.h"
#include "Util.h"
#include <gsl/gsl_vector.h>

#ifdef __cplusplus
extern "C" {
#endif

/** \brief Calculates the value of the logistic Sigmoid-function.
 *
 * \param in    input value
 * \return      function value of the logistic Sigmoid-function applied to input
 */
static double sigmoid(double in)
{
    double xin = exp(in);
    return xin / (1 + xin);
}

/** \brief Calculates the value of the logistic Sigmoid-function's first derivative.
 *
 * \param in    input value
 * \return      function value of the logistic Sigmoid-function's first derivative applied to input
 */
static double sigmoid_derivative(double in)
{
    double xin = exp(in);
    return xin / ((1 + xin) * (1 + xin));
}

/** \brief Applies the logistic Sigmoid-function's first derivative elementwise to a vector.
 *
 *  \param in           Input vector. batch_size * neuron_num elements.
 *  \param activations  The activation vector, or NULL. This must contain the Sigmoid function applied to in if different from NULL.
 *  \param out          Output vector. batch_size * neuron_num elements.
 *  \param batch_size   Number of elements per batch.
 *  \param neuron_num   Number of neurons of the layer.
 *  \return void
 */
static void nlib_activation_sigmoid_derivative_vector(gsl_vector *in, gsl_vector *activations, gsl_vector *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(in->size != out->size || in->size != batch_size * neuron_num)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_activation_sigmoid_derivative_vector.");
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
        for(uint_fast32_t i = 0; i < batch_size * neuron_num; i++)
            gsl_vector_set(out, i, sigmoid_derivative(gsl_vector_get(in, i)));
    }
}

/** \brief Applies the logistic Sigmoid-function elementwise to a vector.
 *
 *  \param in           Input vector. batch_size * neuron_num elements.
 *  \param out          Output vector. batch_size * neuron_num elements.
 *  \param batch_size   Number of elements per batch.
 *  \param neuron_num   Number of neurons of the layer.
 *  \return void
 */
static void nlib_activation_sigmoid_vector(gsl_vector *in, gsl_vector *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(in->size != out->size || in->size != batch_size * neuron_num)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_activation_sigmoid_vector.");
        nlib_on_error(err); 
        return;
    }

    for(uint_fast32_t i = 0; i < batch_size * neuron_num; i++)
        gsl_vector_set(out, i, sigmoid(gsl_vector_get(in, i)));
}

NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "SigmoidNoCuda";
    def.identifier = "Sigmoid";
    def.uses_cuda = false;
    def.activation.nocuda = &nlib_activation_sigmoid_vector;
    def.derivative.nocuda = &nlib_activation_sigmoid_derivative_vector;
    return &def;
}

#ifdef __cplusplus
}
#endif
