/**
 *  \brief  Subclass of an NLibLayer. Implements a Convolutional layer on the CPU.
 *  \file   NLibLayerConv.c
 *  \author Lennard Gaeher
 *  \date   23/04/2016
 *
 *  Currently, this layer does not support backpropagation.
 *  The layer is compatible with FullyConnected-, Convolutional- and Pooling-layers in both directions,
 *  but must not be used together with layers using CUDA.
 *  A Convolutional layer can only be used as a hidden layer.
 */

#include "NLibLayer.h"
#include "NLibModuleLoader.h"
#include <fenv.h>

#ifdef __cplusplus
extern "C" {
#endif 

/**
 *  \brief Private data structure containing the specific data of a convolutional layer.
 */
typedef struct _NLibLayerConvSub
{
    gsl_matrix *weights;            ///< Weight matrix (convolution filter)
    gsl_vector *biases;             ///< Bias vector
    gsl_vector *convolutions;       ///< Vector containing weighted sums (convolutions)
    gsl_vector *activations;        ///< activation vector

    //Backpropagation
    gsl_vector *error;                      ///< Vector containing backpropagated error
    gsl_vector *derivative_activations;     ///< Vector containing backpropagated partial derivatives with respect to activations
    gsl_vector *gradient_biases;            ///< Vector containing backpropagated bias gradient
    gsl_matrix *gradient_weights;           ///< Matrix containing backpropagated weight gradient

    size_t activation_id;
    NLibActivationModuleFuncNoCuda activation_func;
    NLibActivationModuleDerivativeNoCuda activation_derivative;

    uint_fast32_t width;                ///< width of each feature map
    uint_fast32_t height;               ///< height of each feature map
    uint_fast32_t stride;               ///< convolution stride
    uint_fast32_t receptive_field;      ///< size of receptive field in x- and y-direction

    NLibRegularizationMethod regularization_method; ///< regularization method
} NLibLayerConvSub;

///Private macro to access the layer's specific private data
#define NLIB_LAYER_DATA(ptr) ((NLibLayerConvSub*)(ptr->child_class))

///Private macro to acceess the layer's common private data
#define PRIVATE_DATA(ptr) ((NLibLayerPrivate*)(ptr->private_data))

/*
 *************************************Getter*************************************
 */

/** \brief  Returns whether the layer supports training via backpropagation. Currently, backpropagation is not implemented on CPU-Convolutional-layers.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported
 */
static bool nlib_layer_conv_can_backpropagate(NLibLayer *self)
{
    return false;
}

/** \brief  Returns an internal pointer to the activation vector.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Internal pointer to the activation vector.
 */
static gsl_vector *nlib_layer_conv_get_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->activations;
}

/** \brief  Returns a newly allocated gsl_vector containing the activations.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Newly allocated gsl_vector containing the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
static gsl_vector *nlib_layer_conv_get_activations_uniform(NLibLayer *self)
{
    gsl_vector *out = gsl_vector_calloc(NLIB_LAYER_DATA(self)->activations->size);
    gsl_vector_memcpy(out, NLIB_LAYER_DATA(self)->activations);
    return out;
}

/** \brief  Returns an internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 *          Currently does nothing useful since backpropagation is unsupported on CPU-Convolutional-layers.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 */
static gsl_vector *nlib_layer_conv_get_derivative_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->derivative_activations;
}

/** \brief  Writes the layer's dimensions to the pointers passed as parameters.
 * 
 *  \param self     Pointer to the NLibLayer.
 *  \param c        Pointer to an uint_fast32_t to which the number of feature maps will be written.
 *  \param h        Pointer to uint_fast32_t to which the height of each feature map in 2D-space will be written.
 *  \param w        Pointer to uint_fast32_t to which the width of each feature map in 2D-space will be written.
 *  \return void
 */
static void nlib_layer_conv_get_tensor_params(NLibLayer *self, uint_fast32_t *c, uint_fast32_t *h, uint_fast32_t *w)
{
    *c = nlib_layer_get_sublayer_count(self);
    *h = NLIB_LAYER_DATA(self)->height;
    *w = NLIB_LAYER_DATA(self)->width;
}

/*
 *************************************Calculating functions*************************************
 */

/** \brief  Internal function to calculate the layer's weighted/convolutions.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_convolve_forward(NLibLayer *self)
{
    //Current implementation is very inefficient
    gsl_vector *previous_activations = (gsl_vector*) self->prev_layer->get_activations(self->prev_layer); //Input vector
    uint_fast32_t pr_c;   //Number of previous layer's feature maps
    uint_fast32_t pr_h;   //Height of each of the previous layer's feature maps
    uint_fast32_t pr_w;   //Width of each of the previous layer's feature maps
    self->prev_layer->get_tensor_params(self->prev_layer, &pr_c, &pr_h, &pr_w);
    
    uint_fast32_t curr_element_offset_in, curr_element_offset_out; 
    unsigned int out_feature_offset;
    uint_fast32_t out_row_offset;
    uint_fast32_t in_feature_offset;
    uint_fast32_t vertical_stride_offset, horizontal_stride_offset;
    uint_fast32_t in_row_offset;
    uint_fast32_t in_idx;

    for(uint_fast32_t element_in_batch = 0; element_in_batch < PRIVATE_DATA(self)->mini_batch_size; element_in_batch++)
    {
        //get vector views for the current element of the batch
        if(__builtin_mul_overflow(element_in_batch, nlib_layer_get_neuron_count(self), &curr_element_offset_out) ||
           __builtin_mul_overflow(element_in_batch, nlib_layer_get_neuron_count(self->prev_layer), &curr_element_offset_in))
        {
            //TODO: throw error
            return;
        }
        gsl_vector_view curr_out = gsl_vector_subvector(NLIB_LAYER_DATA(self)->convolutions, curr_element_offset_out, nlib_layer_get_neuron_count(self));
        gsl_vector_view curr_in = gsl_vector_subvector(previous_activations, curr_element_offset_in, nlib_layer_get_neuron_count(self->prev_layer));
        
        //Calculates the convolutions for each neuron in each feature map
        for(uint_fast32_t s = 0; s < nlib_layer_get_sublayer_count(self); s++)
        {
            //Go through all of the layer's feature maps
            if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->height, NLIB_LAYER_DATA(self)->width, &out_feature_offset) ||
               __builtin_mul_overflow(s, out_feature_offset, &out_feature_offset))
            {
                //TODO: throw error
                return;
            }

            for(uint_fast32_t y = 0; y < NLIB_LAYER_DATA(self)->height; y++)
            {
                //Go through every row of every feature map
                if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->width, y, &out_row_offset) ||
                   __builtin_add_overflow(out_row_offset, out_feature_offset, &out_row_offset))
                {
                    //TODO: throw error
                    return;
                }
                
                if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->stride, y, &vertical_stride_offset))
                {
                    //TODO: throw error
                    return;
                }

                for(uint_fast32_t x = 0; x < NLIB_LAYER_DATA(self)->width; x++)
                {
                    //Go through every neuron in every row
                    //Initialize sum with bias
                    double sum = gsl_vector_get(NLIB_LAYER_DATA(self)->biases, s);
                    
                    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->stride, x, &horizontal_stride_offset))
                    {
                        //TODO: throw error
                        return;
                    }

                    //Calculate the current neuron's weighted sum using its receptive field and its convolution filter
                    for(uint_fast32_t i = 0; i < pr_c; i++)
                    {
                        //To do that, go through every feature map of the previous layer
                        if(__builtin_mul_overflow(i, pr_w, &in_feature_offset) ||
                           __builtin_mul_overflow(pr_h, in_feature_offset, &in_feature_offset))
                        {
                            //TODO: throw error
                            return;
                        }

                        //For every feature map of the previous layer, the neuron calculates the convolution using the appropiate filter
                        for(uint_fast32_t j = 0; j < NLIB_LAYER_DATA(self)->receptive_field; j++)
                        {
                            //Go through every row of every feature map of the previous layer
                            if(__builtin_add_overflow(vertical_stride_offset, j, &in_row_offset) ||
                               __builtin_mul_overflow(in_row_offset, pr_w, &in_row_offset) ||
                               __builtin_add_overflow(in_feature_offset, in_row_offset, &in_row_offset))
                            {
                                //TODO: throw error
                                return;
                            }

                            for(uint_fast32_t k = 0; k < NLIB_LAYER_DATA(self)->receptive_field; k++)
                            {
                                //Go through every neuron in every row
                                if(__builtin_add_overflow(in_row_offset, k, &in_idx) ||
                                   __builtin_add_overflow(in_idx, horizontal_stride_offset, &in_idx))
                                {
                                    //TODO: throw error
                                    return;
                                }
                                feclearexcept(FE_ALL_EXCEPT);
                                double weight = gsl_matrix_get(NLIB_LAYER_DATA(self)->weights,
                                                            s * NLIB_LAYER_DATA(self)->receptive_field + j,
                                                            i * NLIB_LAYER_DATA(self)->receptive_field + k);
                                sum += weight * gsl_vector_get(&curr_in.vector, in_idx);
                                
                                if(fetestexcept(FE_OVERFLOW | FE_UNDERFLOW))
                                {
                                    //TODO: throw error
                                    return;
                                }
                            }

                        }
                    }

                    //Set the weighted sum for the current neuron
                    gsl_vector_set(&curr_out.vector, out_row_offset + x, sum);
                }
            }
        }
    }
    
}

/** \brief  Calculates the layer's activations.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_feedforward(NLibLayer *self)
{
    //Calculate convolutions
    nlib_layer_conv_convolve_forward(self);
    //apply activation function
    NLIB_LAYER_DATA(self)->activation_func(NLIB_LAYER_DATA(self)->convolutions, NLIB_LAYER_DATA(self)->activations, PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
}

/** \brief  Propagates the error backwards through the layer and updates its gradients.
 *
 *          The calculated gradients have to be applied with _apply_gradients(), later.
 *          This function will throw a critical error if called since backpropagation currently is not supported on CPU-Convolutional-layers.
 *
 *  \param  self        Pointer to the NLibLayer.
 *  \param  indices     Array containg mini_batch_size indices of the previously uploaded training data. Can be NULL on non-output layers.
 *  \return void
 */
static void nlib_layer_conv_backpropagate(NLibLayer *self, uint_fast32_t *indices)
{
    char *err = NULL;
    sprintf_alloc(&err, "Critical: Currently, backpropagation is not supported on Convolutional layers without CUDA "
                  "(layer %s).", PRIVATE_DATA(self)->name);
    on_nlib_layer_critical(err);
}

/*
 *************************************I/O*************************************
 */

/** \brief Generates a human-readable string describing the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         A newly allocated string that should be freed with g_free() after usage.
 */
static char *nlib_layer_conv_get_descriptive_string(NLibLayer *self)
{
    char *out = NULL;
    char actv_func_str[100];
    char reg_str[100];

    //Activation function
    g_snprintf(actv_func_str, 100, "%s", nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id));

    //regularization method
    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
        g_snprintf(reg_str, 100, "L2 regularization");
    else g_snprintf(reg_str, 100, "-");

    //generate output string
    sprintf_alloc(&out,
                  "Type: %s\n"
                  "Name: %s\n"
                  "Feature maps: %d\n"
                  "Receptive field: %d * %d\n"
                  "Stride: %d\n"
                  "Activation function: %s\n"
                  "Regularization method: %s\n",
                  "Convolutional", PRIVATE_DATA(self)->name, nlib_layer_get_sublayer_count(self),
                  NLIB_LAYER_DATA(self)->receptive_field, NLIB_LAYER_DATA(self)->receptive_field,
                  NLIB_LAYER_DATA(self)->stride, actv_func_str, reg_str);

    return out;
}


/** \brief  Writes the layer's metadata to an xml-node.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param writer   Pointer to the xmlTextWriter to use. A node for the layer must already have been created.
 *  \return void
 */
static void nlib_layer_conv_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
{
    char temp[500];

    //name
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "name", (const xmlChar*) PRIVATE_DATA(self)->name);

    //layer type
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "layer_type", (const xmlChar*) "Convolutional");

    //Feature-Maps
    g_snprintf(temp, 500, "%d", nlib_layer_get_sublayer_count(self));
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "feature_maps", (const xmlChar*) temp);

    //Stride
    g_snprintf(temp, 500, "%d", NLIB_LAYER_DATA(self)->stride);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "stride", (const xmlChar*) temp);

    //receptive field
    g_snprintf(temp, 500, "%d", NLIB_LAYER_DATA(self)->receptive_field);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "receptive_field", (const xmlChar*) temp);

    //activation function
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "activation", (const xmlChar*) nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id));

    //regularization
    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
        g_snprintf(temp, 500, "l2");
    else if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_NONE)
        g_snprintf(temp, 500, "none");
    else
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: Unknown regularization method (layer %s).\n", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "regularization", (const xmlChar*) temp);
}

/** \brief  Writes the layer's weights and biases to a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the FILE-stream.
 *  \return void
 */
static void nlib_layer_conv_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    //weights
    if(gsl_matrix_fwrite(stream, NLIB_LAYER_DATA(self)->weights))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //biases
    if(gsl_vector_fwrite(stream, NLIB_LAYER_DATA(self)->biases))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }
}

/** \brief  Reads the layer's weights and biases from a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
static void nlib_layer_conv_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    //weights
    if(gsl_matrix_fread(stream, NLIB_LAYER_DATA(self)->weights))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //biases
    if(gsl_vector_fread(stream, NLIB_LAYER_DATA(self)->biases))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }
}


/*
 *************************************Constructor/Destructor*************************************
 */

/** \brief  Prepares the layer for training and allocates needed resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_init_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    
    uint_fast32_t size_derivative_activations, 
                  grad_weights_x, 
                  grad_weights_y;
    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->receptive_field, PRIVATE_DATA(self)->sublayer_count, &grad_weights_x) ||
       __builtin_mul_overflow(NLIB_LAYER_DATA(self)->receptive_field, nlib_layer_get_sublayer_count(self->prev_layer), &grad_weights_y) ||
       __builtin_mul_overflow(PRIVATE_DATA(self)->mini_batch_size, nlib_layer_get_neuron_count(self->prev_layer), &size_derivative_activations))
    {
        //TODO: throw error
        return;
    }
    
    NLIB_LAYER_DATA(self)->error = gsl_vector_calloc(PRIVATE_DATA(self)->mini_batch_size * PRIVATE_DATA(self)->neuron_count);
    NLIB_LAYER_DATA(self)->gradient_biases = gsl_vector_calloc(PRIVATE_DATA(self)->neuron_count);
    NLIB_LAYER_DATA(self)->gradient_weights = gsl_matrix_calloc(grad_weights_x, grad_weights_y);
    if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
        NLIB_LAYER_DATA(self)->derivative_activations = gsl_vector_calloc(size_derivative_activations);
    
    PRIVATE_DATA(self)->training_initialized = true;
}

/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_exit_training(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = false;
    
    if(NLIB_LAYER_DATA(self)->derivative_activations != NULL)
        gsl_vector_free(NLIB_LAYER_DATA(self)->derivative_activations);
    gsl_vector_free(NLIB_LAYER_DATA(self)->error);
    gsl_vector_free(NLIB_LAYER_DATA(self)->gradient_biases);
    gsl_matrix_free(NLIB_LAYER_DATA(self)->gradient_weights);
}

/** \brief  Sets the layer's batch size for propagation.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  A positive number.
 *  \return void
 */
static void nlib_layer_conv_set_batch_size(NLibLayer *self, uint_fast32_t batch_size)
{
    uint_fast32_t size_total;
    if(__builtin_mul_overflow(batch_size, PRIVATE_DATA(self)->neuron_count, &size_total))
    {
        //TODO: throw error
        return;
    }
    PRIVATE_DATA(self)->mini_batch_size = batch_size;
    
    if(NLIB_LAYER_DATA(self)->convolutions)
        gsl_vector_free(NLIB_LAYER_DATA(self)->convolutions);
    if(NLIB_LAYER_DATA(self)->activations)
        gsl_vector_free(NLIB_LAYER_DATA(self)->activations);
    NLIB_LAYER_DATA(self)->activations = gsl_vector_calloc(size_total);
    NLIB_LAYER_DATA(self)->convolutions = gsl_vector_calloc(size_total);
    
    if(PRIVATE_DATA(self)->training_initialized)
    {
        gsl_vector_free(NLIB_LAYER_DATA(self)->error);
        NLIB_LAYER_DATA(self)->error = gsl_vector_calloc(size_total);
        
        if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
        {
            gsl_vector_free(NLIB_LAYER_DATA(self)->derivative_activations);
            if(__builtin_mul_overflow(batch_size, nlib_layer_get_neuron_count(self->prev_layer), &size_total))
            {
                //TODO: throw error
                return;
            }
            NLIB_LAYER_DATA(self)->derivative_activations = gsl_vector_calloc(size_total);
        }
    }
}

/** \brief Frees the memory used by a Convolutional layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_free(NLibLayer *self)
{
    gsl_vector_free(NLIB_LAYER_DATA(self)->biases);
    gsl_vector_free(NLIB_LAYER_DATA(self)->convolutions);
    gsl_vector_free(NLIB_LAYER_DATA(self)->activations);
    gsl_matrix_free(NLIB_LAYER_DATA(self)->weights);
    nlib_layer_conv_exit_training(self);

    g_free(PRIVATE_DATA(self)->name);
    g_free(self->private_data);
    g_free(self->child_class);
    g_free(self);
}

/** \brief  Initializes the layer's weights and biases with random values in range [-1, 1].
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_init_values(NLibLayer *self)
{
    if(self->prev_layer == NULL)
        return;

    for(uint_fast32_t i = 0; i < nlib_layer_get_sublayer_count(self); i++)
    {
        gsl_vector_set(NLIB_LAYER_DATA(self)->biases, i, g_random_double_range(-1.0, 1.0));

        for(uint_fast32_t j = 0; j < NLIB_LAYER_DATA(self)->receptive_field; j++)
        {
            for(uint_fast32_t k = 0; k < NLIB_LAYER_DATA(self)->receptive_field * nlib_layer_get_sublayer_count(self->prev_layer); k++)
                gsl_matrix_set(NLIB_LAYER_DATA(self)->weights, i * NLIB_LAYER_DATA(self)->receptive_field + j, k, g_random_double_range(-1.0, 1.0));
        }
    }
}

/** \brief  Creates a new Convolutional layer running on the CPU.
 *
 *  \param name             String containing the new layer's name.
 *  \param feature_maps     Number of feature maps.
 *  \param receptive_field  Size of each neuron's receptive field.
 *  \param stride           Stride 
 *  \param activation_id    ID of the activation function returned by the ModuleLoader.
 *  \param reg_method       Regularization method (either NLIB_REGULARIZATION_L2 or _NONE).
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \return                 A newly allocated Convolutional layer that should be freed with nlib_layer_free() after usage, or NULL if an error occurred.
 */
NLibLayer *nlib_layer_conv_init(const char *name, uint_fast32_t feature_maps, uint_fast32_t receptive_field, uint_fast32_t stride, 
                                uint_fast32_t activation_id, NLibRegularizationMethod reg_method, NLibLayer *prev_layer)
{
    //Check compatibility with surrounding layers
    if(prev_layer == NULL || (prev_layer != NULL && nlib_layer_get_uses_cuda(prev_layer)))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while constructing layer %s: Surrounding layers do not fit.", name);
        on_nlib_layer_error(err);
        return NULL;
    }

    NLibLayer *self = nlib_layer_init();
    self->child_class = g_new0(NLibLayerConvSub, 1);
    PRIVATE_DATA(self)->position = NLIB_LAYER_POS_OUT;

    //Set attributes
    PRIVATE_DATA(self)->name = g_new0(char, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
    PRIVATE_DATA(self)->type = nlib_module_loader_layer_get_id_by_name("Convolutional");
    nlib_layer_set_prev_layer(self, prev_layer);
    PRIVATE_DATA(self)->sublayer_count = feature_maps;
    PRIVATE_DATA(self)->uses_cuda = false;

    NLIB_LAYER_DATA(self)->activation_id = activation_id;
    NLIB_LAYER_DATA(self)->activation_func = nlib_module_loader_get_activation_func_by_id(activation_id)->nocuda;
    NLIB_LAYER_DATA(self)->activation_derivative = nlib_module_loader_get_activation_derivative_by_id(activation_id)->nocuda;
    if(NLIB_LAYER_DATA(self)->activation_func == NULL || NLIB_LAYER_DATA(self)->activation_derivative == NULL)
    {
        g_free(PRIVATE_DATA(self)->name);
        g_free(self->child_class);
        g_free(self);
        return NULL;
    }
    
    NLIB_LAYER_DATA(self)->stride = stride;
    NLIB_LAYER_DATA(self)->receptive_field = receptive_field;
    NLIB_LAYER_DATA(self)->regularization_method = reg_method;

    //Calculate output size
    uint_fast32_t c, h, w;
    prev_layer->get_tensor_params(prev_layer, &c, &h, &w);
    NLIB_LAYER_DATA(self)->width = 1 + (w - receptive_field) / stride;
    NLIB_LAYER_DATA(self)->height = 1 + (h - receptive_field) / stride;
    
    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->width, NLIB_LAYER_DATA(self)->height, &PRIVATE_DATA(self)->neuron_count) ||
       __builtin_mul_overflow(PRIVATE_DATA(self)->neuron_count, feature_maps, &PRIVATE_DATA(self)->neuron_count))
    {
        //TODO: throw error
        g_free(PRIVATE_DATA(self)->name);
        g_free(self->child_class);
        g_free(self);
        return NULL;
    }

    //Allocate memory
    nlib_layer_conv_set_batch_size(self, 1);
    NLIB_LAYER_DATA(self)->weights = gsl_matrix_calloc(receptive_field * feature_maps, c * receptive_field);
    NLIB_LAYER_DATA(self)->biases = gsl_vector_calloc(feature_maps);

    //Link functions
    self->free = &nlib_layer_conv_free;
    self->init_training = &nlib_layer_conv_init_training;
    self->exit_training = &nlib_layer_conv_exit_training;
    self->set_batch_size = &nlib_layer_conv_set_batch_size;

    self->get_activations = (void*(*)(NLibLayer*)) nlib_layer_conv_get_activations;
    self->get_activations_uniform = &nlib_layer_conv_get_activations_uniform;
    self->get_tensor_params = &nlib_layer_conv_get_tensor_params;
    self->get_derivative_activations = (void*(*)(NLibLayer*)) &nlib_layer_conv_get_derivative_activations;
    self->can_backpropagate = &nlib_layer_conv_can_backpropagate;

    self->feedforward = &nlib_layer_conv_feedforward;
    self->backpropagate = &nlib_layer_conv_backpropagate;

    self->write_xml = &nlib_layer_conv_write_xml;
    self->write_binary_to_stream = &nlib_layer_conv_write_binary_to_stream;
    self->read_binary_from_stream = &nlib_layer_conv_read_binary_from_stream;
    self->get_descriptive_string = &nlib_layer_conv_get_descriptive_string;

    nlib_layer_conv_init_values(self);

    return self;
}

/** \brief Creates a new Convolutional layer running on the CPU according to an xml-node.
 *
 *  \param doc              Pointer to an xml-document.
 *  \param layer_node       Pointer to the xml-node in which the layer is defined.
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \param error            Pointer to a NULL-initialized GError, or NULL.
 *  \return                 A pointer to the newly allocated NLibLayer, or NULL if an error occurred. The layer should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_conv_new_from_xml(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
{
    //Read attributes
    xmlChar *name = xmlGetProp(layer_node, (const xmlChar*) "name");
    xmlChar *feature_maps = xmlGetProp(layer_node, (const xmlChar*) "feature_maps");
    xmlChar *receptive_field = xmlGetProp(layer_node, (const xmlChar*) "receptive_field");
    xmlChar *stride = xmlGetProp(layer_node, (const xmlChar*) "stride");
    xmlChar *activation_func = xmlGetProp(layer_node, (const xmlChar*) "activation");
    xmlChar *regularization = xmlGetProp(layer_node, (const xmlChar*) "regularization");

    NLibLayer *self = NULL;

    if(name && feature_maps && receptive_field && stride && activation_func)
    {
        //Get activation function
        uint_fast32_t activation_id = nlib_module_loader_activation_func_get_id_by_identifier((const char*) activation_func, false);
        if(activation_id == 0)
        {
            if(error != NULL)
            {
                *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while parsing the xml-definition for layer %s: \n"
                                     "Unknown activation function %s.\n", (char*) name, (char*) activation_func);
            }

            goto on_exit;
        }

        //Get regularization method
        NLibRegularizationMethod reg_method = NLIB_REGULARIZATION_NONE;
        if(regularization != NULL)
        {
            if(!xmlStrcmp(regularization, (const xmlChar*) "l2"))
                reg_method = NLIB_REGULARIZATION_L2;
            else if(!xmlStrcmp(regularization, (const xmlChar*) "none"))
                reg_method = NLIB_REGULARIZATION_NONE;
            else
            {
                if(error != NULL)
                {
                    *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while parsing the xml-definition for layer %s: \n"
                                         "Unknown regularization method %s.\n", (char*) name, (char*) regularization);
                }

                goto on_exit;
            }
        }

        //Create layer
        self = nlib_layer_conv_init((char*) name, strtol((char*) feature_maps, NULL, 10),
                                    strtol((char*) receptive_field, NULL, 10),
                                    strtol((char*) stride, NULL, 10), activation_id, reg_method,
                                    prev_layer);

        if(self == NULL)
        {
            if(error != NULL)
            {
                *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while creating layers %s.\n", (char*)name);
            }
        }
    }
    else
    {
        if(error != NULL)
        {
            *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while parsing the xml-definition: \n"
                                 "Not all attributes defined.\n");
        }
    }

    //Free memory
    on_exit:
        if(name != NULL)
            xmlFree(name);
        if(receptive_field != NULL)
            xmlFree(receptive_field);
        if(feature_maps != NULL)
            xmlFree(feature_maps);
        if(activation_func != NULL)
            xmlFree(activation_func);
        if(stride != NULL)
            xmlFree(stride);
        if(regularization)
            xmlFree(regularization);

        return self;
}

NLibLayerModuleMetaDef *nlib_layer_module_get_meta_def()
{
    static NLibLayerModuleMetaDef def;
    def.name = "Convolutional";
    def.identifier = "Convolutional";
    def.supports_in = false;
    def.supports_out = false;
    def.uses_cuda = false;
    def.init = (NLibLayerModuleInitFunc) &nlib_layer_conv_init;
    def.xml_init = &nlib_layer_conv_new_from_xml;
    return &def;
}

#undef NLIB_LAYER_DATA
#undef PRIVATE_DATA

#ifdef __cplusplus
}
#endif 
