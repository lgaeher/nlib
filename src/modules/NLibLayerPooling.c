/**
 *  \brief  Subclass of an NLibLayer. Implements a Pooling layer on the CPU.
 *  \file   NLibLayerPooling.c
 *  \author Lennard Gaeher
 *  \date   21/04/2016
 *
 *  Currently, this layer does not support backpropagation.
 *  The layer is compatible with FullyConnected-, Convolutional- and Pooling-layers in both directions,
 *  but must not be used together with layers using CUDA.
 *  A Pooling layer can only be used as a hidden layer.
 */

#include "NLibLayer.h"
#include "NLibModuleLoader.h"
#include <fenv.h>

#ifdef __cplusplus
extern "C" {
#endif 

/// Enum defining Pooling algorithms
typedef enum
{
    NLIB_LAYER_POOLING_TYPE_AVG = 1,        ///< Pooling: Calculates the average of all activations inside the receptive field
    NLIB_LAYER_POOLING_TYPE_MAX             ///< Pooling: Chooses the biggest activation inside the receptive field
} NLibLayerPoolingType;

/**
 *  \brief Data structure containing the specific data of a Pooling layer.
 */
typedef struct _NLibLayerPoolSub
{
    gsl_vector *activations;      ///< Pointer to the activation vector

    //backpropagation
    gsl_vector *derivative_activations;     ///< vector containing the backpropagated derivative with respect to the incoming activations
    NLibLayerPoolingType pooling_type;      ///< Pooling algorithm 

    uint_fast32_t width;            ///< width of each feature map
    uint_fast32_t height;           ///< height of each feature map
    uint_fast32_t stride;           ///< stride
    uint_fast32_t receptive_field;  ///< receptive field in x- and y-direction
} NLibLayerPoolSub;

///Private macro to access the layers specific private data
#define NLIB_LAYER_DATA(ptr) ((NLibLayerPoolSub*)(ptr->child_class))

///Private macro to access the layers commom private data
#define PRIVATE_DATA(ptr) ((NLibLayerPrivate*)(ptr->private_data))

/*
 *************************************Getter*************************************
 */

/** \brief  Returns whether the layer supports training via backpropagation. Currently, backpropagation is not implemented on CPU-Pooling-layers.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported
 */
static bool nlib_layer_pool_can_backpropagate(NLibLayer *self)
{
    return false;
}

/** \brief  Returns an internal pointer to the activation vector.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Internal pointer to the activation vector.
 */
static gsl_vector *nlib_layer_pool_get_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->activations;
}

/** \brief  Returns a newly allocated gsl_vector containing the activations.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Newly allocated gsl_vector containing the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
static gsl_vector *nlib_layer_pool_get_activations_uniform(NLibLayer *self)
{
    gsl_vector *out = gsl_vector_calloc(NLIB_LAYER_DATA(self)->activations->size);
    gsl_vector_memcpy(out, NLIB_LAYER_DATA(self)->activations);
    return out;
}

/** \brief  Returns an internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 *          Currently does nothing useful since backpropagation is unsupported on CPU-Pooling-layers.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 */
static gsl_vector *nlib_layer_pool_get_derivative_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->derivative_activations;
}

/** \brief  Writes the layer's dimensions to the pointers passed as parameters.
 * 
 *  \param self     Pointer to the NLibLayer.
 *  \param c        Pointer to a uint_fast32_t to which the number of feature maps will be written.
 *  \param h        Pointer to a uint_fast32_t to which the height of each feature map in 2D-space will be written.
 *  \param w        Pointer to a uint_fast32_t to which the width of each feature map in 2D-space will be written.
 *  \return void
 */
static void nlib_layer_pool_get_tensor_params(NLibLayer *self, uint_fast32_t *c, uint_fast32_t *h, uint_fast32_t *w)
{
    *c = PRIVATE_DATA(self)->sublayer_count;
    *h = NLIB_LAYER_DATA(self)->height;
    *w = NLIB_LAYER_DATA(self)->width;
}

/*
 *************************************Berechnende Funktionen*************************************
 */

/** \brief  Internal function to calculate the layer's weighted/convolutions.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_feedforward(NLibLayer *self)
{
    //Current implementation is very inefficient
    gsl_vector *previous_activations = (gsl_vector*) self->prev_layer->get_activations(self->prev_layer); //Input vector
    uint_fast32_t pr_c;     //Number of previous layer's feature maps
    uint_fast32_t pr_h;     //Height of each of the previous layer's feature maps
    uint_fast32_t pr_w;     //Width of each of the previous layer's feature maps
    self->prev_layer->get_tensor_params(self->prev_layer, &pr_c, &pr_h, &pr_w);

    uint_fast32_t curr_element_offset_out, curr_element_offset_in;
    uint_fast32_t out_feature_offset, in_feature_offset;
    uint_fast32_t out_row_offset, in_row_offset;
    uint_fast32_t vertical_stride_offset, horizontal_stride_offset;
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
        gsl_vector_view curr_out = gsl_vector_subvector(NLIB_LAYER_DATA(self)->activations, curr_element_offset_out, nlib_layer_get_neuron_count(self));
        gsl_vector_view curr_in = gsl_vector_subvector(previous_activations, curr_element_offset_in, nlib_layer_get_neuron_count(self->prev_layer));
        
        //Calculates the activation for each neuron in each feature map
        for(uint_fast32_t s = 0; s < nlib_layer_get_sublayer_count(self); s++)
        {
            //Go through all of the layer's feature maps
            if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->height, NLIB_LAYER_DATA(self)->width, &out_feature_offset) ||
               __builtin_mul_overflow(s, out_feature_offset, &out_feature_offset))
            {
                //TODO: throw error
                return;
            }
            
            if(__builtin_mul_overflow(pr_h, pr_w, &in_feature_offset) ||
               __builtin_mul_overflow(s, in_feature_offset, &in_feature_offset))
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
                    //Go through all neurons in every row
                    double activation = 0.0;
                    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->stride, x, &horizontal_stride_offset))
                    {
                        //TODO: throw error
                        return;
                    }

                    //Calculate the activation for the current neuron
                    //The activation is calculated for every neuron in the receptive field in the SAME feature map of the previous layer
                    for(uint_fast32_t i = 0; i < NLIB_LAYER_DATA(self)->receptive_field; i++)
                    {
                        //Go through every row of the previous layer in the same feature map
                        if(__builtin_add_overflow(vertical_stride_offset, i, &in_row_offset) ||
                           __builtin_mul_overflow(in_row_offset, pr_w, &in_row_offset) ||
                           __builtin_add_overflow(in_feature_offset, in_row_offset, &in_row_offset))
                        {
                            //TODO: throw error
                            return;
                        }

                        for(uint_fast32_t j = 0; j < NLIB_LAYER_DATA(self)->receptive_field; j++)
                        {
                            //Go through every neuron in every row
                            if(__builtin_add_overflow(in_row_offset, j, &in_idx) ||
                               __builtin_add_overflow(in_idx, horizontal_stride_offset, &in_idx))
                            {
                                //TODO: throw error
                                return;
                            }
                            
                            if(NLIB_LAYER_DATA(self)->pooling_type == NLIB_LAYER_POOLING_TYPE_MAX)
                            {
                                //MaximumPooling: Check if the current neuron has a higher activation than _activation
                                double val = gsl_vector_get(&curr_in.vector, in_idx);
                                if(val > activation)
                                    activation = val;
                            }
                            else
                            {
                                if(NLIB_LAYER_DATA(self)->pooling_type != NLIB_LAYER_POOLING_TYPE_AVG)
                                {
                                    NLIB_LAYER_DATA(self)->pooling_type = NLIB_LAYER_POOLING_TYPE_AVG;
                                    g_autofree char *warn = NULL;
                                    sprintf_alloc(&warn, "Warning: Unknown pooling algorithm (layer %s). Setting algorithm to average.\n", PRIVATE_DATA(self)->name);
                                    on_nlib_layer_error(warn);
                                }
                                
                                feclearexcept(FE_ALL_EXCEPT);
                                activation += gsl_vector_get(&curr_in.vector, in_idx);
                                if(fetestexcept(FE_OVERFLOW | FE_UNDERFLOW))
                                {
                                    //TODO: throw error
                                    return;
                                }
                            }
                        }
                    }

                    //Average: Divide by number of neurons in recpetive field
                    if(NLIB_LAYER_DATA(self)->pooling_type == NLIB_LAYER_POOLING_TYPE_AVG)
                        activation /= (NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field);

                    //Set activation
                    gsl_vector_set(&curr_out.vector, out_row_offset + x, activation);
                }
            }
        }
    }
}

/** \brief  Propagates the error backwards through the layer and updates its gradients.
 *
 *          The calculated gradients have to be applied with _apply_gradients(), later.
 *          This function will throw a critical error if called since backpropagation currently is not supported on CPU-Pooling-layers.
 *
 *  \param  self        Pointer to the NLibLayer.
 *  \param  indices     Array containg mini_batch_size indices of the previously uploaded training data. Can be NULL on non-output layers.
 *  \return void
 */
static void nlib_layer_pool_backpropagate(NLibLayer *self, uint_fast32_t *indices)
{
    char *err = NULL;
    sprintf_alloc(&err, "Critical: Currently, backpropagation is not supported on Pooling layers without CUDA "
                  "(Layer %s).", PRIVATE_DATA(self)->name);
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
static char *nlib_layer_pool_get_descriptive_string(NLibLayer *self)
{
    char *out = NULL;

    //Pooling algorithm
    g_autofree char *pooling_str = NULL;
    if(NLIB_LAYER_DATA(self)->pooling_type == NLIB_LAYER_POOLING_TYPE_AVG)
        sprintf_alloc(&pooling_str, "Average Pooling");
    else if(NLIB_LAYER_DATA(self)->pooling_type == NLIB_LAYER_POOLING_TYPE_MAX)
        sprintf_alloc(&pooling_str, "Maximum Pooling");
    else sprintf_alloc(&pooling_str, "Average Pooling");

    //generate output string
    sprintf_alloc(&out,
                  "Type: %s\n"
                  "Name: %s\n"
                  "Receptive Field: %d * %d\n"
                  "Stride: %d\n"
                  "Algorithm: %s\n",
                  "Pooling", PRIVATE_DATA(self)->name, NLIB_LAYER_DATA(self)->receptive_field,
                  NLIB_LAYER_DATA(self)->receptive_field, NLIB_LAYER_DATA(self)->stride, pooling_str);

    return out;
}


/** \brief  Writes the layer's metadata to an xml-node.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param writer   Pointer to the xmlTextWriter to use. A node for the layer must already have been created.
 *  \return void
 */
static void nlib_layer_pool_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
{
    char temp[500];

    //Name
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "name", (const xmlChar*) PRIVATE_DATA(self)->name);

    //type
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "layer_type", (const xmlChar*) "Pooling");

    //Stride
    g_snprintf(temp, 500, "%d", NLIB_LAYER_DATA(self)->stride);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "stride", (const xmlChar*) temp);

    //Size of receptive field
    g_snprintf(temp, 500, "%d", NLIB_LAYER_DATA(self)->receptive_field);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "receptive_field", (const xmlChar*) temp);

    //Pooling algorithm
    if(NLIB_LAYER_DATA(self)->pooling_type == NLIB_LAYER_POOLING_TYPE_AVG)
        g_snprintf(temp, 500, "average");
    else if(NLIB_LAYER_DATA(self)->pooling_type == NLIB_LAYER_POOLING_TYPE_MAX)
        g_snprintf(temp, 500, "max");
    else g_snprintf(temp, 500, "average");
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "type", (const xmlChar*) temp);
}

/** \brief  Writes the layer's weights and biases to a binary stream. Does nothing since Pooling-layers do not have weights/biases.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the FILE-stream.
 *  \return void
 */
static void nlib_layer_pool_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    //Dummy-function
}

/** \brief  Reads the layer's weights and biases from a binary stream. Does nothing since Pooling-layers do not have weights/biases.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
static void nlib_layer_pool_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    //Dummy-function
}

/*
 *************************************Constructor/Destructor*************************************
 */

/** \brief  Prepares the layer for training and allocates needed resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_init_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    
    NLIB_LAYER_DATA(self)->derivative_activations = gsl_vector_calloc(nlib_layer_get_neuron_count(self->prev_layer) * PRIVATE_DATA(self)->mini_batch_size);
    PRIVATE_DATA(self)->training_initialized = true;
}

/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_exit_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = false;
    
    gsl_vector_free(NLIB_LAYER_DATA(self)->derivative_activations);
}

/** \brief  Sets the layer's batch size for propagation.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  A positive number.
 *  \return void
 */
static void nlib_layer_pool_set_batch_size(NLibLayer *self, uint_fast32_t batch_size)
{
    PRIVATE_DATA(self)->mini_batch_size = batch_size;
    
    if(NLIB_LAYER_DATA(self)->activations)
        gsl_vector_free(NLIB_LAYER_DATA(self)->activations);
    NLIB_LAYER_DATA(self)->activations = gsl_vector_calloc(PRIVATE_DATA(self)->neuron_count * batch_size);
    
    if(PRIVATE_DATA(self)->training_initialized)
    {
        gsl_vector_free(NLIB_LAYER_DATA(self)->derivative_activations);
        NLIB_LAYER_DATA(self)->derivative_activations = gsl_vector_calloc(nlib_layer_get_neuron_count(self->prev_layer) * batch_size);
    }
}

/** \brief Frees the memory used by a Pooling layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_free(NLibLayer *self)
{
    gsl_vector_free(NLIB_LAYER_DATA(self)->activations);
    nlib_layer_pool_exit_training(self);

    g_free(PRIVATE_DATA(self)->name);
    g_free(self->private_data);
    g_free(self->child_class);
    g_free(self);
}

/** \brief  Creates a new Pooling layer running on the CPU.
 *
 *  \param name             string containing the new layer's name.
 *  \param receptive_field  Size of the receptive field in x- and y-direction.
 *  \param stride           Stride
 *  \param type             Pooling algorithm (either NLIB_LAYER_POOLING_TYPE_AVG or _MAX).
 *  \param prev_layer       Pointer to the previous layer. 
 *  \return                 A pointer to a newly allocated Pooling layer. Should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_pool_init(const char *name, int receptive_field, int stride, NLibLayerPoolingType type,
                                NLibLayer *prev_layer)
{
    //Check for compatibility with surrounding layers
    if(prev_layer == NULL || (prev_layer != NULL && nlib_layer_get_uses_cuda(prev_layer)))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while constructing layer %s: Surrounding layers do not fit.", name);
        on_nlib_layer_error(err);
        return NULL;
    }

    NLibLayer *self = nlib_layer_init();
    self->child_class = g_new0(NLibLayerPoolSub, 1);
    PRIVATE_DATA(self)->position = NLIB_LAYER_POS_OUT;

    //Set attributes
    PRIVATE_DATA(self)->name = g_new0(char, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
    PRIVATE_DATA(self)->type = nlib_module_loader_layer_get_id_by_name("Pooling");
    nlib_layer_set_prev_layer(self, prev_layer);
    PRIVATE_DATA(self)->sublayer_count = nlib_layer_get_sublayer_count(prev_layer);
    PRIVATE_DATA(self)->uses_cuda = false;
    NLIB_LAYER_DATA(self)->stride = stride;
    NLIB_LAYER_DATA(self)->receptive_field = receptive_field;
    NLIB_LAYER_DATA(self)->pooling_type = type;

    //Calculate output dimensions
    uint_fast32_t c, h, w;
    prev_layer->get_tensor_params(prev_layer, &c, &h, &w);
    NLIB_LAYER_DATA(self)->width = 1 + (w - receptive_field) / stride;
    NLIB_LAYER_DATA(self)->height = 1 + (h - receptive_field) / stride;
    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->width, NLIB_LAYER_DATA(self)->height, &PRIVATE_DATA(self)->neuron_count) ||
       __builtin_mul_overflow(PRIVATE_DATA(self)->neuron_count, c, &PRIVATE_DATA(self)->neuron_count))
    {
        //TODO: throw error
        g_free(PRIVATE_DATA(self)->name);
        g_free(self->child_class);
        g_free(self);
        return NULL;
    }

    //Allocate memory
    nlib_layer_pool_set_batch_size(self, 1);

    //Link functions
    self->free = &nlib_layer_pool_free;
    self->init_training = &nlib_layer_pool_init_training;
    self->exit_training = &nlib_layer_pool_exit_training;
    self->set_batch_size = &nlib_layer_pool_set_batch_size;

    self->get_activations = (void*(*)(NLibLayer*)) nlib_layer_pool_get_activations;
    self->get_activations_uniform = &nlib_layer_pool_get_activations_uniform;
    self->get_tensor_params = &nlib_layer_pool_get_tensor_params;
    self->get_derivative_activations = (void*(*)(NLibLayer*)) &nlib_layer_pool_get_derivative_activations;
    self->can_backpropagate = &nlib_layer_pool_can_backpropagate;

    self->feedforward = &nlib_layer_pool_feedforward;
    self->backpropagate = &nlib_layer_pool_backpropagate;

    self->write_xml = &nlib_layer_pool_write_xml;
    self->read_binary_from_stream = &nlib_layer_pool_read_binary_from_stream;
    self->write_binary_to_stream = &nlib_layer_pool_write_binary_to_stream;
    self->get_descriptive_string = &nlib_layer_pool_get_descriptive_string;

    return self;
}

/** \brief Creates a new Pooling layer running on the CPU according to an xml-node.
 *
 *  \param doc              Pointer to an xml-document.
 *  \param layer_node       Pointer to the xml-node in which the layer is defined.
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \param error            Pointer to a NULL-initialized GError, or NULL.
 *  \return                 A pointer to the newly allocated NLibLayer, or NULL if an error occurred. The layer should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_pool_new_from_xml(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
{
    //Get attributes
    xmlChar *name = xmlGetProp(layer_node, (const xmlChar*) "name");
    xmlChar *receptive_field = xmlGetProp(layer_node, (const xmlChar*) "receptive_field");
    xmlChar *stride = xmlGetProp(layer_node, (const xmlChar*) "stride");
    xmlChar *type = xmlGetProp(layer_node, (const xmlChar*) "type");

    NLibLayer *self = NULL;

    if(name && receptive_field && stride)
    {
        //Get pooling type
        NLibLayerPoolingType pooling_type = NLIB_LAYER_POOLING_TYPE_AVG;
        if(type)
        {
            if(!xmlStrcmp(type, (const xmlChar*) "max"))
                pooling_type = NLIB_LAYER_POOLING_TYPE_MAX;
            else if(!xmlStrcmp(type, (const xmlChar*) "average"))
                pooling_type = NLIB_LAYER_POOLING_TYPE_AVG;
            else
            {
                if(error != NULL)
                {
                    *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while parsing the xml-definition for layer %s:\n"
                                         "Unknown pooling algorithm.\n", (char*)name);
                }

                goto on_exit;
            }
        }

        //Create layer
        self = nlib_layer_pool_init((char*) name, strtol((char*) receptive_field, NULL, 10), strtol((char*) stride, NULL, 10), pooling_type, prev_layer);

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
        if(stride != NULL)
            xmlFree(stride);
        if(type!= NULL)
            xmlFree(type);

        return self;
}

NLibLayerModuleMetaDef *nlib_layer_module_get_meta_def()
{
    static NLibLayerModuleMetaDef def;
    def.name = "Pooling";
    def.identifier = "Pooling";
    def.supports_in = false;
    def.supports_out = false;
    def.uses_cuda = false;
    def.init = (NLibLayerModuleInitFunc) &nlib_layer_pool_init;
    def.xml_init = &nlib_layer_pool_new_from_xml;
    return &def;
}

#undef NLIB_LAYER_DATA
#undef PRIVATE_DATA

#ifdef __cplusplus
}
#endif 
