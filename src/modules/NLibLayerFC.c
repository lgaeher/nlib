/**
 *  \brief  Subclass of an NLibLayer. Implements a FullyConnected layer on the CPU.
 *  \file   NLibLayerFC.c
 *  \author Lennard Gaeher
 *  \date   26/04/2016
 *
 *  The layer is compatible with FullyConnected-, Convolutional- and Pooling-layers in both directions,
 *  but must not be used together with layers using CUDA.
 */

#include "NLibLayer.h"
#include "NLibModuleLoader.h"

#ifdef __cplusplus
extern "C" {
#endif 

/**
 *  \brief Data structure containing the specific data of a FullyConnected layer.
 */
typedef struct _NLibLayerFCSub
{
    gsl_matrix *weights;            ///< weight matrix
    gsl_vector *biases;             ///< bias vector
    gsl_vector *weighted_sums;      ///< weighted sum vector
    gsl_vector *activations;        ///< activation vector

    //backpropagation
    gsl_vector *error;                      ///< backpropagated error vector
    gsl_vector *derivative_activations;     ///< vector containing the partial derivative with respect to the previous layer's activations
    gsl_vector *gradient_biases;            ///< bias gradient
    gsl_matrix *gradient_weights;           ///< weight gradient
    
    gsl_vector **io_vectors;         ///< If the layer is used as an input/output layer, this array will contain input/desired output vectors
    uint_fast32_t io_vector_num;             ///< The number of currently used training samples

    uint_fast32_t activation_id;
    NLibActivationModuleFuncNoCuda activation_func;
    NLibActivationModuleDerivativeNoCuda activation_derivative;
    uint_fast32_t cost_id;
    NLibCostModuleOutputErrorNoCuda output_error_func;

    uint_fast32_t width;             ///< width of each feature map
    uint_fast32_t height;            ///< height of each feature map
    NLibRegularizationMethod regularization_method; ///< regularization method
} NLibLayerFCSub;

/// private macro to access the layer's specific private data
#define NLIB_LAYER_DATA(ptr) ((NLibLayerFCSub*)(ptr->child_class))

/// private macro to access the layer's common private data
#define PRIVATE_DATA(ptr) ((NLibLayerPrivate*)(ptr->private_data))

/*
 *************************************Setter*************************************
 */

/** \brief  Sets the layer's activations. Should only be used for input layers.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param in       Pointer to the activation vector.
 *  \return void
 */
static void nlib_layer_fc_set_activations(NLibLayer *self, gsl_vector *in)
{
    //Ensure that vector sizes match
    if(in->size != NLIB_LAYER_DATA(self)->activations->size)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: Different vector sizes of activation vector (layer %s).", PRIVATE_DATA(self)->name);
        on_nlib_layer_critical(err);
        return;
    }

    //Copy activation vector
    gsl_vector_memcpy(NLIB_LAYER_DATA(self)->activations, in);
}

/** \brief  Uploads an array of vectors used for training input or desired output to the layer.
 * 
 *          Can only be used on input/output layers.
 *  \param  self    Pointer to the NLibLayer which has to be an input layer or an output layer.
 *  \param  data    An array of vectors with n elements. The vectors will be copied internally.
 *  \param  n       Number of elements.
 *  \return void
 */
static void nlib_layer_fc_upload_training_io_data(NLibLayer *self, gsl_vector **data, uint_fast32_t n)
{
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_HIDDEN)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Training data can only be uploaded to input/output layers (layer %s).\n",
                      PRIVATE_DATA(self)->name);
        on_nlib_layer_critical(err);
        return;
    }
    
    bool adapt_out_size = false;
    if(data[0]->size != nlib_layer_get_neuron_count(self))
    {
        if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
        {
            char *warn = NULL;
            sprintf_alloc(&warn, "Warning: Incorrect desired output vector size (layer %s).",
                        PRIVATE_DATA(self)->name);
            on_nlib_layer_warn(warn);
            adapt_out_size = true;
        }
        else
        {
            char *err = NULL;
            sprintf_alloc(&err, "Warning: Incorrect input vector size for training (layer %s).",
                        PRIVATE_DATA(self)->name);
            on_nlib_layer_error(err);
            return;
        }
    }
    
    if(NLIB_LAYER_DATA(self)->io_vector_num > 0)
    {
        for(uint_fast32_t i = 0; i < NLIB_LAYER_DATA(self)->io_vector_num; i++)
            gsl_vector_free(NLIB_LAYER_DATA(self)->io_vectors[i]);
        g_free(NLIB_LAYER_DATA(self)->io_vectors);
    }
    
    NLIB_LAYER_DATA(self)->io_vector_num = n;
    NLIB_LAYER_DATA(self)->io_vectors = g_new(gsl_vector*, n);
    for(uint_fast32_t i = 0; i < n; i++)
    {
        NLIB_LAYER_DATA(self)->io_vectors[i] = gsl_vector_calloc(PRIVATE_DATA(self)->neuron_count);
        if(adapt_out_size)
        {
            for(uint_fast32_t j = 0; j < data[i]->size && j < PRIVATE_DATA(self)->neuron_count; j++)
                gsl_vector_set(NLIB_LAYER_DATA(self)->io_vectors[i], j, gsl_vector_get(data[i], j));
        }
        else gsl_vector_memcpy(NLIB_LAYER_DATA(self)->io_vectors[i], data[i]);
    }
}

/** \brief  Inputs a previously uploaded training batch. Can only be used on input layers. 
 *  
 *  \param self     Pointer to the NLibLayer.
 *  \param indices  An array of at least mini_batch_size elements containing the indices of the datasets making up the batch.
 *  \return void
 */
static void nlib_layer_fc_input_training_batch(NLibLayer *self, uint_fast32_t *indices)
{
    if(NLIB_LAYER_DATA(self)->io_vector_num <= 0 || !PRIVATE_DATA(self)->training_initialized)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: No training input data has been uploaded or the layer is not in training mode (layer %s).\n",
                      PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
        return;
    }
    
    //build batch input vector
    for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
    {
        gsl_vector_view curr_out = gsl_vector_subvector(NLIB_LAYER_DATA(self)->activations, 
                                                        i * nlib_layer_get_neuron_count(self), nlib_layer_get_neuron_count(self));
        gsl_vector_memcpy(&curr_out.vector, NLIB_LAYER_DATA(self)->io_vectors[indices[i]]);
    }
}

/*
 *************************************Getter*************************************
 */

/** \brief  Returns whether the layer supports training via backpropagation.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported
 */
static bool nlib_layer_fc_can_backpropagate(NLibLayer *self)
{
    return true;
}

/** \brief  Returns an internal pointer to the activation vector.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Internal pointer to the activation vector.
 */
static gsl_vector *nlib_layer_fc_get_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->activations;
}

/** \brief  Returns a newly allocated gsl_vector containing the activations.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Newly allocated gsl_vector containing the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
static gsl_vector *nlib_layer_fc_get_activations_uniform(NLibLayer *self)
{
    gsl_vector *out = gsl_vector_calloc(NLIB_LAYER_DATA(self)->activations->size);
    gsl_vector_memcpy(out, NLIB_LAYER_DATA(self)->activations);
    return out;
}

/** \brief  Returns an internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 */
static gsl_vector *nlib_layer_fc_get_derivative_activations(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    return NLIB_LAYER_DATA(self)->derivative_activations;
}

/** \brief  Writes the layer's dimensions to the pointers passed as parameters.
 * 
 *  \param self     Pointer to the NLibLayer.
 *  \param c        Pointer to uint_fast32_t to which the number of feature maps will be written.
 *  \param h        Pointer to uint_fast32_t to which the height of each feature map in 2D-space will be written.
 *  \param w        Pointer to uint_fast32_t to which the width of each feature map in 2D-space will be written.
 *  \return void
 */
static void nlib_layer_fc_get_tensor_params(NLibLayer *self, uint_fast32_t *c, uint_fast32_t *h, uint_fast32_t *w)
{
    *c = nlib_layer_get_sublayer_count(self);
    *h = NLIB_LAYER_DATA(self)->height;
    *w = NLIB_LAYER_DATA(self)->width;
}

/*
 *************************************Calculating functions*************************************
 */

/** \brief  Internal function that calculates the layer's weighted sums.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_calculate_weighted_sums(NLibLayer *self)
{
    gsl_vector *prev_activations = (gsl_vector*) self->prev_layer->get_activations(self->prev_layer);
    if(PRIVATE_DATA(self)->mini_batch_size == 1)
    {
        //Initialize vector with biases
        gsl_vector_memcpy(NLIB_LAYER_DATA(self)->weighted_sums, NLIB_LAYER_DATA(self)->biases);
        //Multiply weight matrix with incoming activations and add that to the biases
        gsl_blas_dgemv(CblasNoTrans, 1.0, NLIB_LAYER_DATA(self)->weights, prev_activations, 1.0, NLIB_LAYER_DATA(self)->weighted_sums);
    }
    else
    {
        uint_fast32_t prev_neuron_num = nlib_layer_get_neuron_count(self->prev_layer);
        uint_fast32_t neuron_num = nlib_layer_get_neuron_count(self);
        for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
        {
            //for every input in the mini-batch: calculate weighted sums
            gsl_vector_view curr_out = gsl_vector_subvector(NLIB_LAYER_DATA(self)->weighted_sums, i * neuron_num, neuron_num);
            gsl_vector_view curr_in = gsl_vector_subvector(prev_activations, i * prev_neuron_num, prev_neuron_num);
            
            gsl_vector_memcpy(&curr_out.vector, NLIB_LAYER_DATA(self)->biases);
            gsl_blas_dgemv(CblasNoTrans, 1.0, NLIB_LAYER_DATA(self)->weights, &curr_in.vector, 1.0, &curr_out.vector);
        }
    }
}

/** \brief  Calculate the layer's activations.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_feedforward(NLibLayer *self)
{
    //Calculate weighted sums
    nlib_layer_fc_calculate_weighted_sums(self);
    //Apply activation function
    NLIB_LAYER_DATA(self)->activation_func(NLIB_LAYER_DATA(self)->weighted_sums, NLIB_LAYER_DATA(self)->activations, 
                                           PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
}

/** \brief  Internal functions that propagates the error backwards or calculates the output error
 *          if the layer at hand is the output layer.
 *
 *  \param self             Pointer to the NLibLayer.
 *  \param desired_output   Vector containing the desired output if the layer is the output layer, else NULL is valid, too.
 *  \return void
 */
static void nlib_layer_fc_calculate_error(NLibLayer *self, gsl_vector *desired_out)
{
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT && desired_out != NULL)
    {
        //Calculate output error
        if(!NLIB_LAYER_DATA(self)->cost_id)
        {
            //TODO: throw error 
            return;
        }
        NLIB_LAYER_DATA(self)->output_error_func(NLIB_LAYER_DATA(self)->activations, desired_out, NLIB_LAYER_DATA(self)->weighted_sums, NLIB_LAYER_DATA(self)->error,
                                                 NLIB_LAYER_DATA(self)->activation_derivative, PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
    }
    else if(nlib_layer_get_position(self) == NLIB_LAYER_POS_HIDDEN)
    {
        //Backpropagate error
        NLIB_LAYER_DATA(self)->activation_derivative(NLIB_LAYER_DATA(self)->weighted_sums, NLIB_LAYER_DATA(self)->activations, NLIB_LAYER_DATA(self)->error, 
                                                     PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
        gsl_vector_mul(NLIB_LAYER_DATA(self)->error, (gsl_vector*) self->next_layer->get_derivative_activations(self->next_layer));
    }
}

/** \brief  Applies the gradients calculated via backpropagation to weights and biases.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_apply_gradients(NLibLayer *self)
{
    double scale = PRIVATE_DATA(self)->learning_rate / PRIVATE_DATA(self)->mini_batch_size;

    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
    {
        //If L2 regularization is used: scale the weight matrix
        double weight_scale = (1 - PRIVATE_DATA(self)->learning_rate * PRIVATE_DATA(self)->regularization_param /
                               PRIVATE_DATA(self)->training_size);
        gsl_matrix_scale(NLIB_LAYER_DATA(self)->weights, weight_scale);
    }
    
    //gsl_vector_fprintf(stdout, NLIB_LAYER_DATA(self)->gradient_biases, "%f");

    //Apply weight gradient 
    gsl_matrix_scale(NLIB_LAYER_DATA(self)->gradient_weights, scale);
    gsl_matrix_sub(NLIB_LAYER_DATA(self)->weights, NLIB_LAYER_DATA(self)->gradient_weights);
    
    //Apply bias gradient 
    gsl_blas_daxpy(-scale, NLIB_LAYER_DATA(self)->gradient_biases, NLIB_LAYER_DATA(self)->biases);

    //Scale 'old' gradients by momentum
    gsl_matrix_scale(NLIB_LAYER_DATA(self)->gradient_weights, PRIVATE_DATA(self)->momentum);
    gsl_vector_scale(NLIB_LAYER_DATA(self)->gradient_biases, PRIVATE_DATA(self)->momentum);
}

/** \brief  Propagates the error backwards through the layer and updates the layer's weights.
 *
 *  \param  self        Pointer to the NLibLayer.
 *  \param  indices     Array containg mini_batch_size indices of the previously uploaded training data. Can be NULL on non-output layers.
 *  \return void
 */
static void nlib_layer_fc_backpropagate(NLibLayer *self, uint_fast32_t *indices)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    //Build up desired_output vector
    gsl_vector *batch_output = NULL;
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        batch_output = gsl_vector_alloc(nlib_layer_get_neuron_count(self) * PRIVATE_DATA(self)->mini_batch_size);
        for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
        {
            gsl_vector_view curr_out = gsl_vector_subvector(batch_output, i * nlib_layer_get_neuron_count(self), nlib_layer_get_neuron_count(self));
            gsl_vector_memcpy(&curr_out.vector, NLIB_LAYER_DATA(self)->io_vectors[indices[i]]);
        }
    }
    
    //Backpropagate error
    nlib_layer_fc_calculate_error(self, batch_output);
    gsl_vector *prev_activations = (gsl_vector*) self->prev_layer->get_activations(self->prev_layer);
    uint_fast32_t prev_neuron_num = nlib_layer_get_neuron_count(self->prev_layer);
    for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
    {
        //update gradients for every element of the batch 
        //bias
        gsl_vector_view curr_error = gsl_vector_subvector(NLIB_LAYER_DATA(self)->error, i * PRIVATE_DATA(self)->neuron_count, PRIVATE_DATA(self)->neuron_count);
        gsl_blas_daxpy(1, &curr_error.vector, NLIB_LAYER_DATA(self)->gradient_biases);
        
        //weights
        gsl_vector_view curr_prev_activations = gsl_vector_subvector(prev_activations, i * prev_neuron_num, prev_neuron_num);
        gsl_vector_dot_product_transpose(1, &curr_error.vector, &curr_prev_activations.vector, 1.0, NLIB_LAYER_DATA(self)->gradient_weights);
        
        //Calculate derivative activations if there are other hidden layers before the current layer
        if(nlib_layer_get_position(self->prev_layer) == NLIB_LAYER_POS_HIDDEN)
        {
            gsl_vector_view curr_derivative_activations = gsl_vector_subvector(NLIB_LAYER_DATA(self)->derivative_activations, i * prev_neuron_num, prev_neuron_num);
            gsl_blas_dgemv(CblasTrans, 1, NLIB_LAYER_DATA(self)->weights, &curr_error.vector, 0, &curr_derivative_activations.vector);
        }
    }

    nlib_layer_fc_apply_gradients(self);
    if(batch_output != NULL)
        gsl_vector_free(batch_output);
}

/*
 *************************************I/O*************************************
 */

/** \brief Generates a human-readable string describing the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         A newly allocated string that should be freed with g_free() after usage.
 */
static char *nlib_layer_fc_get_descriptive_string(NLibLayer *self)
{
    char *out = NULL;
    char actv_func_str[100];
    char cost_func_str[100];
    char reg_str[100];

    //activation function
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        g_snprintf(actv_func_str, 100, "%s", nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id));
    }
    else g_snprintf(actv_func_str, 100, "-");

    //cost function
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        g_snprintf(cost_func_str, 100, "%s", nlib_module_loader_cost_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->cost_id));
    }
    else g_snprintf(cost_func_str, 100, "-");

    //regularization method
    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
        g_snprintf(reg_str, 100, "L2 regularization");
    else g_snprintf(reg_str, 100, "-");

    sprintf_alloc(&out,
                  "Typee: %s\n"
                  "Name: %s\n"
                  "Width: %d\n"
                  "Height: %d\n"
                  "Activation function: %s\n"
                  "Cost function: %s\n"
                  "Regularization method: %s\n",
                  "FullyConnected", PRIVATE_DATA(self)->name, NLIB_LAYER_DATA(self)->width,
                  NLIB_LAYER_DATA(self)->height, actv_func_str, cost_func_str, reg_str);

    return out;
}


/** \brief  Writes the layer's metadata to an xml-node.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param writer   Pointer to the xmlTextWriter to use. A node for the layer must already have been created.
 *  \return void
 */
static void nlib_layer_fc_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
{
    char temp[500];

    //name
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "name", (const xmlChar*) PRIVATE_DATA(self)->name);

    //number of neurons
    sprintf(temp, "%u", NLIB_LAYER_DATA(self)->width);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "width", (const xmlChar*) temp);
    sprintf(temp, "%u", NLIB_LAYER_DATA(self)->height);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "height", (const xmlChar*) temp);

    //type
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "layer_type",  (const xmlChar*) "FullyConnected");

    //activation function
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        xmlTextWriterWriteAttribute(writer, (const xmlChar*) "activation", (const xmlChar*) nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id));
    }

    //cost function
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        xmlTextWriterWriteAttribute(writer, (const xmlChar*) "cost", (const xmlChar*) nlib_module_loader_cost_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->cost_id));
    }

    //regularization method
    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
        sprintf(temp, "l2");
    else if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_NONE)
        sprintf(temp, "none");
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
static void nlib_layer_fc_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    //write weights
    if(gsl_matrix_fwrite(stream, NLIB_LAYER_DATA(self)->weights))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //write biases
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
static void nlib_layer_fc_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    //read weights
    if(gsl_matrix_fread(stream, NLIB_LAYER_DATA(self)->weights))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //read biases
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
static void nlib_layer_fc_init_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = true;
    
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        uint_fast32_t prev_neuron_count = nlib_layer_get_neuron_count(self->prev_layer);
        NLIB_LAYER_DATA(self)->error = gsl_vector_calloc(PRIVATE_DATA(self)->mini_batch_size * PRIVATE_DATA(self)->neuron_count);
        NLIB_LAYER_DATA(self)->gradient_biases = gsl_vector_calloc(PRIVATE_DATA(self)->neuron_count);
        NLIB_LAYER_DATA(self)->gradient_weights = gsl_matrix_calloc(PRIVATE_DATA(self)->neuron_count, prev_neuron_count);
        if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
            NLIB_LAYER_DATA(self)->derivative_activations = gsl_vector_calloc(PRIVATE_DATA(self)->mini_batch_size * prev_neuron_count);
    }
}

/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_exit_training(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = false;
    
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        gsl_vector_free(NLIB_LAYER_DATA(self)->error);
        gsl_vector_free(NLIB_LAYER_DATA(self)->gradient_biases);
        gsl_matrix_free(NLIB_LAYER_DATA(self)->gradient_weights);
        if(NLIB_LAYER_DATA(self)->derivative_activations != NULL)
            gsl_vector_free(NLIB_LAYER_DATA(self)->derivative_activations);
    }
}

/** \brief  Sets the layer's batch size for propagation.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  A positive number.
 *  \return void
 */
static void nlib_layer_fc_set_batch_size(NLibLayer *self, uint_fast32_t batch_size)
{
    PRIVATE_DATA(self)->mini_batch_size = batch_size;
    
    if(NLIB_LAYER_DATA(self)->activations)
        gsl_vector_free(NLIB_LAYER_DATA(self)->activations);
    NLIB_LAYER_DATA(self)->activations = gsl_vector_calloc(batch_size * PRIVATE_DATA(self)->neuron_count);
    
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        if(NLIB_LAYER_DATA(self)->weighted_sums)
            gsl_vector_free(NLIB_LAYER_DATA(self)->weighted_sums);
        NLIB_LAYER_DATA(self)->weighted_sums = gsl_vector_calloc(batch_size * PRIVATE_DATA(self)->neuron_count);
        
        if(PRIVATE_DATA(self)->training_initialized)
        {
            gsl_vector_free(NLIB_LAYER_DATA(self)->error);
            NLIB_LAYER_DATA(self)->error = gsl_vector_calloc(batch_size * PRIVATE_DATA(self)->neuron_count);
            
            if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
            {
                gsl_vector_free(NLIB_LAYER_DATA(self)->derivative_activations);
                NLIB_LAYER_DATA(self)->derivative_activations = gsl_vector_calloc(batch_size *  nlib_layer_get_neuron_count(self->prev_layer));
            }
        }
    }
}

/** \brief Frees the memory used by the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_free(NLibLayer *self)
{
    //Free vectors/matrices
    gsl_vector_free(NLIB_LAYER_DATA(self)->activations);
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        gsl_vector_free(NLIB_LAYER_DATA(self)->biases);
        gsl_vector_free(NLIB_LAYER_DATA(self)->weighted_sums);
        gsl_matrix_free(NLIB_LAYER_DATA(self)->weights);
    }
    nlib_layer_fc_exit_training(self);
    
    if(NLIB_LAYER_DATA(self)->io_vector_num > 0)
    {
        for(uint_fast32_t i = 0; i < NLIB_LAYER_DATA(self)->io_vector_num; i++)
            gsl_vector_free(NLIB_LAYER_DATA(self)->io_vectors[i]);
        g_free(NLIB_LAYER_DATA(self)->io_vectors);
    }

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
static void nlib_layer_fc_init_values(NLibLayer *self)
{
    if(self->prev_layer == NULL)
        return;

    for(uint_fast32_t i = 0; i < nlib_layer_get_neuron_count(self); i++)
    {
        gsl_vector_set(NLIB_LAYER_DATA(self)->biases, i, g_random_double_range(-1.0, 1.0));

        for(uint_fast32_t j = 0; j < nlib_layer_get_neuron_count(self->prev_layer); j++)
        {
            gsl_matrix_set(NLIB_LAYER_DATA(self)->weights, i, j, g_random_double_range(-1.0, 1.0));
        }
    }
}

/** \brief  Creates a new FullyConnected layer running on the CPU.
 *
 *  \param name             String containing the layer's name.
 *  \param width            Number of neurons in x-direction.
 *  \param height           Number of neurons in y-direction.
 *  \param activation_id    The activation function's ID returned by the ModuleLoader. Can be 0 for input layers.
 *  \param cost_id          The cost function's ID returned by the ModuleLoader. Can be 0 for non-output layers.
 *  \param reg_method       Regularization method (either NLIB_REGULARIZATION_L2 or _NONE).
 *  \param prev_layer       Pointer to the previous layer in the network.
 *  \return                 A pointer to a newly allocated FullyConnected layer. Must be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_fc_init(const char *name, uint_fast32_t width, uint_fast32_t height, uint_fast32_t activation_id, uint_fast32_t cost_id, NLibRegularizationMethod reg_method, NLibLayer *prev_layer)
{
    //Check compatibility with surrounding layers.
    if(prev_layer != NULL && nlib_layer_get_uses_cuda(prev_layer))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while constructing layer %s: "
                      "Surrounding layers do not fit.", name);
        on_nlib_layer_error(err);
        return NULL;
    }

    NLibLayer *self = nlib_layer_init();
    self->child_class = g_new0(NLibLayerFCSub, 1);

    //Set attributes
    PRIVATE_DATA(self)->name = g_new0(char, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
    PRIVATE_DATA(self)->type = nlib_module_loader_layer_get_id_by_name("FullyConnected");
    nlib_layer_set_prev_layer(self, prev_layer);
    PRIVATE_DATA(self)->neuron_count = width * height;
    PRIVATE_DATA(self)->sublayer_count = 1;
    NLIB_LAYER_DATA(self)->width = width;
    NLIB_LAYER_DATA(self)->height = height;
    NLIB_LAYER_DATA(self)->regularization_method = reg_method;
    PRIVATE_DATA(self)->uses_cuda = false;

    if(prev_layer == NULL)
        PRIVATE_DATA(self)->position = NLIB_LAYER_POS_IN;
    else PRIVATE_DATA(self)->position = NLIB_LAYER_POS_OUT;

    if(PRIVATE_DATA(self)->position != NLIB_LAYER_POS_IN)
    {
        NLIB_LAYER_DATA(self)->activation_id = activation_id;
        NLIB_LAYER_DATA(self)->activation_func = nlib_module_loader_get_activation_func_by_id(activation_id)->nocuda;
        NLIB_LAYER_DATA(self)->activation_derivative = nlib_module_loader_get_activation_derivative_by_id(activation_id)->nocuda;
        
        if(cost_id)
        {
            NLIB_LAYER_DATA(self)->cost_id = cost_id;
            NLIB_LAYER_DATA(self)->output_error_func = nlib_module_loader_get_cost_output_error_by_id(cost_id)->nocuda;
        }
    }

    //Allocate memory
    nlib_layer_fc_set_batch_size(self, 1);
    if(PRIVATE_DATA(self)->position != NLIB_LAYER_POS_IN)
    {
        NLIB_LAYER_DATA(self)->weights = gsl_matrix_calloc(PRIVATE_DATA(self)->neuron_count, nlib_layer_get_neuron_count(prev_layer));
        NLIB_LAYER_DATA(self)->biases = gsl_vector_calloc(PRIVATE_DATA(self)->neuron_count);
    }

    //Link functions
    self->free = &nlib_layer_fc_free;
    self->init_training = &nlib_layer_fc_init_training;
    self->exit_training = &nlib_layer_fc_exit_training;
    self->set_batch_size = &nlib_layer_fc_set_batch_size;

    self->get_activations = (void*(*)(NLibLayer*)) &nlib_layer_fc_get_activations;
    self->set_activations = &nlib_layer_fc_set_activations;
    self->get_activations_uniform = &nlib_layer_fc_get_activations_uniform;
    self->get_derivative_activations = (void*(*)(NLibLayer*)) &nlib_layer_fc_get_derivative_activations;
    self->get_tensor_params = &nlib_layer_fc_get_tensor_params;
    self->can_backpropagate = &nlib_layer_fc_can_backpropagate;
    self->upload_training_io_data = &nlib_layer_fc_upload_training_io_data;
    self->input_training_batch = &nlib_layer_fc_input_training_batch;

    self->feedforward = &nlib_layer_fc_feedforward;
    self->backpropagate = &nlib_layer_fc_backpropagate;

    self->write_xml = &nlib_layer_fc_write_xml;
    self->write_binary_to_stream = &nlib_layer_fc_write_binary_to_stream;
    self->read_binary_from_stream = &nlib_layer_fc_read_binary_from_stream;
    self->get_descriptive_string = &nlib_layer_fc_get_descriptive_string;

    nlib_layer_fc_init_values(self);
    return self;
}

/** \brief Creates a new FullyConnected layer running on the CPU according to an xml-node.
 *
 *  \param doc              Pointer to an xml-document.
 *  \param layer_node       Pointer to the xml-node in which the layer is defined.
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \param error            Pointer to a NULL-initialized GError, or NULL.
 *  \return                 A pointer to the newly allocated NLibLayer, or NULL if an error occurred. 
 *                          The layer should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_fc_new_from_xml(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
{
    //Get attributes
    xmlChar *name = xmlGetProp(layer_node, (const xmlChar*) "name");
    xmlChar *width = xmlGetProp(layer_node, (const xmlChar*) "width");
    xmlChar *height = xmlGetProp(layer_node, (const xmlChar*) "height");
    xmlChar *activation_func = xmlGetProp(layer_node, (const xmlChar*) "activation");
    xmlChar *cost_func = xmlGetProp(layer_node, (const xmlChar*) "cost");
    xmlChar *regularization = xmlGetProp(layer_node, (const xmlChar*) "regularization");

    NLibLayer *self = NULL;

    if(name && width && height && (activation_func || prev_layer == NULL))
    {
        uint_fast32_t activation_id = 0;
        uint_fast32_t cost_id = 0;
        NLibRegularizationMethod reg_method = NLIB_REGULARIZATION_NONE;

        //Only check for activation- and cost-functions and regularization if the layer is not an input layer
        if(prev_layer != NULL)
        {
            //activation function
            activation_id = nlib_module_loader_activation_func_get_id_by_identifier((char*) activation_func, false);
            if(activation_id == 0)
            {
                if(error != NULL)
                {
                    *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while parsing the xml-definition for layer %s: \n"
                                         "Unknown activation function %s.\n", (char*) name, (char*) activation_func);
                }

                goto on_exit;
            }

            //cost function
            if(cost_func != NULL)
            {
                cost_id = nlib_module_loader_cost_func_get_id_by_identifier((char*) cost_func, false);
                if(cost_id == 0)
                {
                    if(error != NULL)
                    {
                        *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while parsing the xml-definition for layer %s: \n"
                                             "Unknown cost function %s.\n", (char*) name, (char*) cost_func);
                    }

                    goto on_exit;
                }
            }

            //regularization method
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
        }

        //Create layer
        self = nlib_layer_fc_init((char*) name, strtol((char*) width, NULL, 10),
                                  strtol((char*) height, NULL, 10), activation_id, cost_id, reg_method, prev_layer);

        if(self == NULL)
        {
            if(error != NULL)
            {
                *error = g_error_new(1, ERR_LAYER_XML_PARSE, "Error: An error occurred while creating layer %s.\n", (char*)name);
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
        if(width != NULL)
            xmlFree(width);
        if(height != NULL)
            xmlFree(height);
        if(activation_func != NULL)
            xmlFree(activation_func);
        if(cost_func != NULL)
            xmlFree(cost_func);
        if(regularization != NULL)
            xmlFree(regularization);

        return self;
}

NLibLayerModuleMetaDef *nlib_layer_module_get_meta_def()
{
    static NLibLayerModuleMetaDef def;
    def.name = "FullyConnected";
    def.identifier = "FullyConnected";
    def.supports_in = true;
    def.supports_out = true;
    def.uses_cuda = false;
    def.init = (NLibLayerModuleInitFunc) &nlib_layer_fc_init;
    def.xml_init = &nlib_layer_fc_new_from_xml;
    return &def;
}

#undef NLIB_LAYER_DATA
#undef PRIVATE_DATA

#ifdef __cplusplus
}
#endif 
