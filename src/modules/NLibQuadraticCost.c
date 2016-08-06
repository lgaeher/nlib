#include "NLibError.h"    
#include "NLibModuleLoader.h"
#include "Util.h"
#include <gsl/gsl_vector.h>

#ifdef __cplusplus
extern "C" {
#endif

/** \brief  Calculates the partial derivative of the Quadratic Cost with respect to the output activations.
 *
 *  \param  activations     gsl_vector containing the output activations.
 *  \param  desired_out     gsl_vector containing the desired output.
 *  \param  out             output vector
 */
static void nlib_quadratic_cost_partial_activations(gsl_vector *activations, gsl_vector *desired_out, gsl_vector *out)
{
    gsl_vector_memcpy(out, activations);
    gsl_vector_sub(out, desired_out);
}

/** \brief  Function that calculates the error in the network's output layer using the Quadratic Cost.
 * 
 *  \param activations      gsl_vector containing the output activations
 *  \param desired_out      gsl_vector containing the desired output
 *  \param weighted_sums    gsl_vector containing the ouput layer's weighted sums
 *  \param out              Already allocated gsl_vector to which the output will be written
 *  \param acderivative     Pointer to the function calculating the activation function's first derivative.
 *  \param batch_size       Number of elements per batch.
 *  \param neuron_num       Number of neurons of the layer.
 *  \return void
 */
static void nlib_quadratic_cost_error(gsl_vector *activations, gsl_vector *desired_output, gsl_vector *weighted_sums, gsl_vector *out, 
                                          NLibActivationModuleDerivativeNoCuda acderivative, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(activations->size != out->size || activations->size != batch_size * neuron_num)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_quadratic_cost_error.");
        nlib_on_error(err); 
        return;
    }

    //Calculate partial derivative of the cost function with respect to the output activations
    nlib_quadratic_cost_partial_activations(activations, desired_output, out);
    
    //Calculate the first derivative of the activation function
    gsl_vector *activation_derivative = gsl_vector_calloc(activations->size);
    acderivative(weighted_sums, activations, activation_derivative, batch_size, neuron_num);
    
    //out = activation_derivative * cost_partial_activations
    gsl_vector_mul(out, activation_derivative);
    gsl_vector_free(activation_derivative);
}

NLibCostModuleMetaDef *nlib_cost_module_get_meta_def()
{
    static NLibCostModuleMetaDef def;
    def.name = "QuadraticNoCuda";
    def.identifier = "Quadratic";
    def.uses_cuda = false;
    def.output_error.nocuda = &nlib_quadratic_cost_error;
    return &def;
}

#ifdef __cplusplus
}
#endif
