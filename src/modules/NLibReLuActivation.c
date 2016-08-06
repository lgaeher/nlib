#include "NLibError.h"
#include "NLibModuleLoader.h"
#include "Util.h"
#include <gsl/gsl_vector.h>

#ifdef __cplusplus
extern "C" {
#endif

/** \brief Applies the ReLu-function's first derivative elementwise to a vector.
 *
 *  \param in           Input vector. batch_size * neuron_num elements.
 *  \param activations  The activation vector, or NULL.
 *  \param out          Output vector. batch_size * neuron_num elements.
 *  \param batch_size   Number of elements per batch.
 *  \param neuron_num   Number of neurons of the layer.
 * \return void
 */
static void nlib_activation_relu_derivative_vector(gsl_vector *in, gsl_vector *activations, gsl_vector *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(in->size != out->size)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_activation_relu_derivative_vector.");
        nlib_on_error(err);
        return;
    }

    double val;
    for(uint_fast32_t i = 0; i < batch_size * neuron_num; i++)
    {
        val = gsl_vector_get(in, i);
        gsl_vector_set(out, i, (val >= 0.0 ? 1.0 : 0.0));
    }
}

/** \brief Applies the ReLu-function elementwise to a vector.
 *
 *  \param in           Input vector. batch_size * neuron_num elements.
 *  \param out          Output vector. batch_size * neuron_num elements.
 *  \param batch_size   Number of elements per batch.
 *  \param neuron_num   Number of neurons of the layer.
 * \return void
 */
static void nlib_activation_relu_vector(gsl_vector *in, gsl_vector *out, uint_fast32_t batch_size, uint_fast32_t neuron_num)
{
    if(in->size != out->size)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Vector size mismatch in function nlib_activation_relu_vector.");
        nlib_on_error(err);
        return;
    }

    double val;
    for(uint_fast32_t i = 0; i < batch_size * neuron_num; i++)
    {
        val = gsl_vector_get(in, i);
        gsl_vector_set(out, i, (val >= 0.0 ? val : 0.0));
    }
}

NLibActivationModuleMetaDef *nlib_activation_module_get_meta_def()
{
    static NLibActivationModuleMetaDef def;
    def.name = "ReLuNoCuda";
    def.identifier = "ReLu";
    def.uses_cuda = false;
    def.activation.nocuda = &nlib_activation_relu_vector;
    def.derivative.nocuda = &nlib_activation_relu_derivative_vector;
    return &def;
}

#ifdef __cplusplus
}
#endif
