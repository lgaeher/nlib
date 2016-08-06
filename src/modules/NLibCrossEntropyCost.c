#include "NLibError.h"    
#include "NLibModuleLoader.h"
#include "Util.h"
#include <gsl/gsl_vector.h>

#ifdef __cplusplus
extern "C" {
#endif

/** \brief  Function that calculates the error in the network's output layer using the CrossEntropy Cost.
 *  
 *          This currently only works with Sigmoid and Softmax output layers.        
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
static void nlib_cross_entropy_cost_error(gsl_vector *activations, gsl_vector *desired_output, gsl_vector *weighted_sums, gsl_vector *out, 
                                          NLibActivationModuleDerivativeNoCuda acderivative, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(activations->size != desired_output->size || activations->size != out->size)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_cross_entropy_cost_error.");
        nlib_on_error(err);
        return;
    }

    //Only works woth Sigmoid and Softmax output layers: activations - desired_output
    gsl_vector_memcpy(out, activations);
    gsl_vector_sub(out, desired_output);
}

NLibCostModuleMetaDef *nlib_cost_module_get_meta_def()
{
    static NLibCostModuleMetaDef def;
    def.name = "CrossEntropyNoCuda";
    def.identifier = "CrossEntropy";
    def.uses_cuda = false;
    def.output_error.nocuda = &nlib_cross_entropy_cost_error;
    return &def;
}

#ifdef __cplusplus
}
#endif
