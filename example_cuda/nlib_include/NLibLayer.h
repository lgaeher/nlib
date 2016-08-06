/**
 *  \brief  Abstract layer class that defines a common interface all layers can use.
 *  \file   NLibLayer.h
 *  \author Lennard Gaeher
 *  \date   13/04/2016
 *
 *  The main target of this class is to create a common interface that all layers can use. Thus, the programmer does not need to care about different function calls
 *  for different layers. To achieve this, an NLibLayer has a function table that is set to the correct implementation by the individual layers on initialization. 
 *  One can access these functions directly via the function pointers (which is discouraged), or use the matching nlib_layer-functions, which are declared inline 
 *  to achieve the same performance as with a direct access to the function pointers. 
 *  Every NLibLayer has functions which behaviour is the same for every implementation (public functions) and functions which behaviour is implementation-dependend 
 *  (private function which serve as means of communication between layers). Private functions should not be accessed directly, 
 *  therefore the do not have matching nlib_layer-functions.
 *  
 *  Every layer has functions for Forwardpropagation and Backpropagation as well as functions to easily save and load the layer.
 */

#ifndef NLIB_LAYER_H_INCLUDED
#define NLIB_LAYER_H_INCLUDED

#include "Math.h"
#include <glib.h>
#include <string.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <libxml2/libxml/encoding.h>
#include <libxml2/libxml/xmlwriter.h>
#include "NLibError.h"
#include "Util.h"

#ifdef USE_CUDNN
#include "MathCuda.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif 
    
#define ERR_LAYER_XML_PARSE 10                  ///< Error that can occur while parsing a layer-xml-definition
#define CUBLAS_FUNC_I(a, b) cublas ##b ##a

//Macros and constants to define datatypes used in CUDA layers
#ifdef USE_DOUBLE
#define DATA_TYPE double                        ///< Datatype used in CUDA layers
#define DATA_TYPE_CU CUDNN_DATA_DOUBLE          ///< CUDNN datatype
/** Macro that generates the appropiate function name for a cuBLAS-function. 
    The second parameter for CUBLAS_FUNC_I has to be changed according to the datatype: S if float is used, D if double is used*/
#define CUBLAS_FUNC(a) CUBLAS_FUNC_I(a, D)
#else
#define DATA_TYPE float                         ///< Datatype used in CUDA layers
#define DATA_TYPE_CU CUDNN_DATA_FLOAT           ///< CUDNN datatype
/** Macro that generates the appropiate function name for a cuBLAS-function. 
    The second parameter for CUBLAS_FUNC_I has to be changed according to the datatype: S if float is used, D if double is used*/
#define CUBLAS_FUNC(a) CUBLAS_FUNC_I(a, S)
#endif

/**
 *  \brief Enum for regularization methods. The implementation of each method depends on the concrete layer implementation.
 */
typedef enum
{
    NLIB_REGULARIZATION_L2 = 1,     ///< L2-Regularization
    NLIB_REGULARIZATION_NONE        ///< No regularization
} NLibRegularizationMethod;

/**
 *  \brief Enum for layer positions inside a network.
 */
enum
{
    NLIB_LAYER_POS_IN = 1,      ///< Input layer
    NLIB_LAYER_POS_HIDDEN,      ///< Hidden layer
    NLIB_LAYER_POS_OUT          ///< Output layer
};

/**
 *  \brief Data structure of the abstract NLibLayer-class.
 */
typedef struct _NLibLayer
{
    struct _NLibLayer *prev_layer;          ///< Pointer to the previous layer in the network, or NULL.
    struct _NLibLayer *next_layer;          ///< Pointer to the next layer in the network, or NULL.

    //Function table
    //Public functions
    /** \brief  Frees the memory used by an NLibLayer.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \return void
     */
    void (*free)(struct _NLibLayer*);

    /** \brief  Writes the layer's hyperparamaters to an xml-stream.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \param writer   Pointer to the xmlWriter used for writing the xml-stream.
     *  \return void
     */
    void (*write_xml)(struct _NLibLayer*, xmlTextWriterPtr);

    /** \brief  Writes the layer's weights and biases to a binary stream.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \param stream   Pointer to the FILE-stream.
     *  \return void
     */
    void (*write_binary_to_stream)(struct _NLibLayer*, FILE*);

    /** \brief  Reads the layer's weights and biases from a binary stream.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \param stream   Pointer to the binary stream to read from.
     *  \return void
     */
    void (*read_binary_from_stream)(struct _NLibLayer*, FILE*);

    /** \brief  Calculates the layer's activations.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \return void
     */
    void (*feedforward)(struct _NLibLayer*);

    /** \brief  Sets the layer's activations. Only supported on input layers.
     *
     *  \param self         Pointer to the NLibLayer.
     *  \param activations  gsl_vector containing the activations.
     *  \return void
     */
    void (*set_activations)(struct _NLibLayer*, gsl_vector*);

    /** \brief  Returns the layer's activations as a newly allocated gsl_vector. 
     *
     *  \param  self    Pointer to the NLibLayer.
     *  \return         Newly allocated vector conatining the layer's activations. Should be freed with gsl_vector_free() after usage.
     */
    gsl_vector* (*get_activations_uniform)(struct _NLibLayer*);

    /** \brief Backpropagates the error through the layer and calculates the gradients with respect to the layer's weights and biases.
     *
     *  \param self             Pointer to the NLibLayer.
     *  \param desired_out_idx  Array containg mini_batch_size indices of the previously uploaded training data.
     *  \return void
     */
    void (*backpropagate)(struct _NLibLayer*, unsigned int*);

    /** \brief  Generates a string that describes the layer and is human-readable.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \return         Human-readable string describing the layer. Should be freed with g_free() after usage.
     */
    char* (*get_descriptive_string)(struct _NLibLayer*);

    /** \brief  Returns whether the layer supports training via backpropagation.
     *
     *  \param  self    Pointer to the NLibLayer.
     *  \return         true if backpropagation is supported, false otherwise.
     */
    bool (*can_backpropagate)(struct _NLibLayer*);
    
    /** \brief  Prepares the layer for training and allocates needed resources.
     * 
     *          The layer automatically enters batch-propagation mode and should only be used for batch-propagation until exit_training() is called.
     * 
     *  \param  self    Pointer to the NLibLayer.
     *  \return void
     */
    void (*init_training)(struct _NLibLayer*);
    
    /** \brief  Finishes training and deallocates training resources.
     * 
     *  \param  self    Pointer to the NLibLayer.
     *  \return void
     */
    void (*exit_training)(struct _NLibLayer*);
    
    /** \brief  Sets the batch-propagation size.
     * 
     *  \param  self        Pointer to the NLibLayer.
     *  \param  batch_size  Size of every batch.
     *  \return void
     */
    void (*set_batch_size)(struct _NLibLayer*, unsigned int);
    
    /** \brief  Uploads an array of vectors used for training input or desired output to the layer.
     * 
     *          Can only be used on input/output layers.
     *  \param  self    Pointer to the NLibLayer which has to be an input layer or an output layer.
     *  \param  data    An array of vectors with n elements.
     *  \param  n       Number of elements.
     *  \return void
     */
    void (*upload_training_io_data)(struct _NLibLayer*, gsl_vector**, unsigned int);
    
    /** \brief  Inputs a previously uploaded training batch. Can only be used on input layers. 
     *  
     *  \param self     Pointer to the NLibLayer.
     *  \param indices  An array of at least mini_batch_size elements containing the indices of the datasets making up the batch.
     *  \return void
     */
    void (*input_training_batch)(struct _NLibLayer*, unsigned int*);

    //Private functions used for communication between layers
    /** \brief Returns the partial derivatives with respect to the activations during backpropagation.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \return         Pointer to the vector containing the partial derivative. The exact implementation depends on the layer.
     */
    void* (*get_derivative_activations)(struct _NLibLayer*);

    /** \brief  Returns a pointer to the layer's activations.
     *          In contrast to get_activations_uniform(), the exact implementation depends on the layer.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \return         Pointer to the activation vector. The memory should not be altered in any way.
     */
    void* (*get_activations)(struct _NLibLayer*);

    /** \brief  Writes the layer's dimensions to the pointers passed as parameters.
     *
     *  \param self     Pointer to the NLibLayer.
     *  \param c        Pointer to int to which the number of feature maps will be written.
     *  \param h        Pointer to int to which the height of each feature map in 2D-space will be written.
     *  \param w        Pointer to int to which the width of each feature map in 2D-space will be written.
     *  \return void
     */
    void (*get_tensor_params)(struct _NLibLayer*, int *c, int *h, int *w);

    void *child_class;  ///< Pointer to the child class data
    void *private_data; ///< Pointer to the layer's private data. Should not be accessed directly, use the getter-/setter-functions instead.
} NLibLayer;

/**
 *  \brief Data structure that contains an NLibLayer's private data. Should not be accessed directly.
 */
typedef struct _NLibLayerPrivate
{
    char *name;                             ///< String containing the layer's name.
    unsigned short int type;                ///< Type of the layer.
    unsigned short int position;            ///< Position of the layer in the network.
    unsigned int neuron_count;              ///< Total number of neurons in the layer.
    unsigned int sublayer_count;            ///< Number of feature maps/sublayers
    bool uses_cuda;                         ///< true if CUDA is used

    //Training
    unsigned int training_size;         ///< Size of the whole training set the layer is currently being trained with
    unsigned int mini_batch_size;       ///< Mini-batch-size (Stochastic Gradient Descent)
    double learning_rate;               ///< Learning rate
    double regularization_param;        ///< Regularization constant (i.e. L2)
    double momentum;                    ///< Momentum in range [0.0, 1.0]
    bool training_initialized;          ///< true if resources for training have been allocated
} NLibLayerPrivate;

/// Private macro to access the layer's private data
#define PRIVATE_DATA(ptr) ((NLibLayerPrivate*)(ptr->private_data))

/** \brief  Returns the layer's position in the neural network.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     The layer's position in the network (either NLIB_LAYER_POS_IN, _POS_OUT or _POS_HIDDEN)
 */
inline unsigned short int nlib_layer_get_position(NLibLayer *self)
{
    return PRIVATE_DATA(self)->position;
}

/** \brief  Frees the memory used by an NLibLayer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
inline void nlib_layer_free(NLibLayer *self)
{
    g_return_if_fail(self != NULL);
    self->free(self);
}

/** \brief  Writes the layer's hyperparamaters to an xml-stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param writer   Pointer to the xmlWriter used for writing the xml-stream.
 *  \return void
 */
inline void nlib_layer_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
{
    g_return_if_fail(self != NULL && writer != NULL);
    self->write_xml(self, writer);
}

/** \brief  Writes the layer's weights and biases to a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the FILE-stream.
 *  \return void
 */
inline void nlib_layer_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    g_return_if_fail(self != NULL && stream != NULL);
    self->write_binary_to_stream(self, stream);
}

/** \brief  Reads the layer's weights and biases from a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
inline void nlib_layer_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    g_return_if_fail(self != NULL && stream != NULL);
    self->read_binary_from_stream(self, stream);
}

/** \brief  Calculates the layer's activations. This will automatically exit training/batch-propagation mode.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
inline void nlib_layer_feedforward(NLibLayer *self)
{
    g_return_if_fail(self != NULL);
    self->feedforward(self);
}

/** \brief  Sets the layer's activations. Only supported on input layers.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \param activations  gsl_vector containing the activations. The size should match neuron_count * batch_size.
 *  \return void
 */
inline void nlib_layer_set_activations(NLibLayer *self, gsl_vector *activations)
{
    g_return_if_fail(self != NULL && activations != NULL && nlib_layer_get_position(self) == NLIB_LAYER_POS_IN);
    self->set_activations(self, activations);
}

/** \brief  Returns the layer's activations as a newly allocated gsl_vector. 
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         Newly allocated vector conatining the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
__attribute_warn_unused_result__
inline gsl_vector *nlib_layer_get_activations_uniform(NLibLayer *self)
{
    g_return_val_if_fail(self != NULL, NULL);
    return self->get_activations_uniform(self);
}

/** \brief Backpropagates the error through the layer and calculates the gradients with respect to the layer's weights and biases.
 *
 *  \param self             Pointer to the NLibLayer.
 *  \param desired_out_idx  Array containg mini_batch_size indices of the previously uploaded training data.
 *  \return void
 */
inline void nlib_layer_backpropagate(NLibLayer *self, unsigned int *desired_out_idx)
{
    g_return_if_fail(self != NULL);
    self->backpropagate(self, desired_out_idx);
}

/** \brief  Generates a string that describes the layer and is human-readable.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Human-readable string describing the layer. Should be freed with g_free() after usage.
 */
__attribute_warn_unused_result__
inline char *nlib_layer_get_descriptive_string(NLibLayer *self)
{
    g_return_val_if_fail(self != NULL, NULL);
    return self->get_descriptive_string(self);
}

/** \brief Sets the layer's reference to its next layer. Automatically updates the layer's position in the network.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param next     Pointer to the layer's new next layer.
 *  \return void
 */
inline void nlib_layer_set_next_layer(NLibLayer *self, NLibLayer *next)
{
    g_return_if_fail(self != NULL && next != NULL);
    self->next_layer = next;

    if(PRIVATE_DATA(self)->position == NLIB_LAYER_POS_OUT)
        PRIVATE_DATA(self)->position = NLIB_LAYER_POS_HIDDEN;
}

/** \brief Sets he layer's reference to its previous layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param prev     Pointer to the layer's new previous layer.
 *  \return void
 */
inline void nlib_layer_set_prev_layer(NLibLayer *self, NLibLayer *prev)
{
    g_return_if_fail(self != NULL);
    self->prev_layer = prev;
}

/** \brief  Returns the layer's total number of neurons.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     The layer's number of neurons as an unsigned int.
 */
inline unsigned int nlib_layer_get_neuron_count(NLibLayer *self)
{
    return PRIVATE_DATA(self)->neuron_count;
}

/** \brief  Returns the number of the layer's sublayers/feature maps/name it.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     Number of the layer's feature maps as an unsigned int.
 */
inline unsigned int nlib_layer_get_sublayer_count(NLibLayer *self)
{
    return PRIVATE_DATA(self)->sublayer_count;
}

/** \brief  Returns the type of the layer.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     The layer's type (NLIB_LAYER_FC, NLIB_LAYER_CONV_CU, etc)
 */
inline unsigned short int nlib_layer_get_type(NLibLayer *self)
{
    return PRIVATE_DATA(self)->type;
}

/** \brief  Returns whether the layers is using CUDA to accelerate its computations.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     true if the layer uses CUDA, false otherwise.
 */
inline bool nlib_layer_get_uses_cuda(NLibLayer *self)
{
    return PRIVATE_DATA(self)->uses_cuda;
}

/** \brief  Returns the layer's name.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     A newly allocated string containing the layer's name. Should be freed with g_free() after usage.
 */
__attribute_warn_unused_result__
inline char *nlib_layer_get_name(NLibLayer *self)
{
    g_return_val_if_fail(self != NULL && PRIVATE_DATA(self)->name != NULL, NULL);
    char *name_copy = g_new(char, strlen(PRIVATE_DATA(self)->name) + 1);
    strcpy(name_copy, PRIVATE_DATA(self)->name);
    return name_copy;
}

/** \brief  Returns whether the layer supports training via backpropagation.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported, false otherwise.
 */
inline bool nlib_layer_can_backpropagate(NLibLayer *self)
{
    g_return_val_if_fail(self != NULL, false);

    return self->can_backpropagate(self);
}

/** \brief  Function that will be called if an error occurs in the layer. Calls the default NLib-Error-Handler.
 *
 *  \param message  String that describes the error having been allocated with g_malloc(). Will be automatically freed with g_free() by the error handler.
 *  \return void
 */
inline void on_nlib_layer_error(char *message)
{
    nlib_on_error(message);
}

/** \brief  Function that will be called if a potential error (warning) occurs in the layer. Calls the default NLib-Error-Handler. Warnings can get suppressed.
 *
 *  \param message  String that describes the error having been allocated with g_malloc(). Will be automatically freed with g_free() by the error handler.
 *  \return void
 */
inline void on_nlib_layer_warn(char *message)
{
    #ifndef NLIB_SUPPRESS_WARNINGS
    nlib_on_error(message);
    #endif
}

/** \brief  Function that will be called if a critical error occurs in the layer. Calls the default NLib-Error-Handler an then terminates the process.
 *
 *  \param message  String that describes the error having been allocated with g_malloc(). Will be automatically freed with g_free() by the error handler.
 *  \return void
 */
inline void on_nlib_layer_critical(char *message)
{
    nlib_on_error(message);
    exit(-1);
}

/** \brief  Prepares the layer for training and allocates needed resources.
 * 
 *          The layer automatically enters batch-propagation mode and should only be used for batch-propagation until exit_training() is called.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
inline void nlib_layer_init_training(NLibLayer *self)
{
    g_return_if_fail(self != NULL);
    self->init_training(self);
}
    
/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
inline void nlib_layer_exit_training(NLibLayer *self)
{
    g_return_if_fail(self != NULL);
    self->exit_training(self);
}

/** \brief  Returns whether the layer currently is in training mode.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if training is enabled, false otherwise.
 */
inline bool nlib_layer_is_in_training_mode(NLibLayer *self)
{
    g_return_val_if_fail(self != NULL, false);
    return PRIVATE_DATA(self)->training_initialized;
}

/** \brief  Sets the batch-propagation size.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  Size of every batch.
 *  \return void
 */
inline void nlib_layer_set_batch_size(NLibLayer *self, unsigned int batch_size)
{
    g_return_if_fail(self != NULL && batch_size > 0);
    if(batch_size != PRIVATE_DATA(self)->mini_batch_size)
        self->set_batch_size(self, batch_size);
}

/** \brief  Sets the number of training elements the layer will be trained with during the next training process.
 * 
 *          Normally, this function does not have to be called manually since it is automatically invoked by upload_training_io_data() 
 *          and propagated further to all linked layers. 
 *          This information is needed for L2-regularization.
 *  \param  self            Pointer to the NLibLayer.
 *  \param  training_size   Number of training elements.
 *  \return void
 */
inline void nlib_layer_set_training_size(NLibLayer *self, unsigned int training_size)
{
    g_return_if_fail(self != NULL && training_size > 0);
    PRIVATE_DATA(self)->training_size = training_size;
}

/** \brief  Sets the layer's learning rate.
 *  
 *  \param  self            Pointer to the NLibLayer.
 *  \param  learning_rate   Learning rate for training.
 *  \return void
 */
inline void nlib_layer_set_learning_rate(NLibLayer *self, double learning_rate)
{
    g_return_if_fail(self != NULL && learning_rate >= 0.0);
    PRIVATE_DATA(self)->learning_rate = learning_rate;
}

/** \brief  Sets the layer's momentum.
 *  
 *  \param  self            Pointer to the NLibLayer.
 *  \param  momentum        Momentum for training.
 *  \return void
 */
inline void nlib_layer_set_momentum(NLibLayer *self, double momentum)
{
    g_return_if_fail(self != NULL && momentum >= 0.0);
    PRIVATE_DATA(self)->momentum = momentum;
}

/** \brief  Sets the layer's regularization parameter.
 *  
 *  \param  self                    Pointer to the NLibLayer.
 *  \param  regularization_param    The regularization parameter for the layer (the meaning is specific to the chosen regularization).
 *  \return void
 */
inline void nlib_layer_set_regularization_param(NLibLayer *self, double regularization_param)
{
    g_return_if_fail(self != NULL && regularization_param >= 0.0);
    PRIVATE_DATA(self)->regularization_param = regularization_param;
}
    
/** \brief  Uploads an array of vectors used for training input or desired output to the layer.
 * 
 *          Can only be used on input/output layers.
 *          When used on input layers, this will automatically set the training_size of all linked layers to n.
 *  \param  self    Pointer to the NLibLayer which has to be an input layer or an output layer.
 *  \param  data    An array of vectors with n elements.
 *  \param  n       Number of elements.
 *  \return void
 */
inline void nlib_layer_upload_training_io_data(NLibLayer *self, gsl_vector **data, unsigned int n)
{
    g_return_if_fail(self != NULL && data != NULL && n > 0 && nlib_layer_get_position(self) != NLIB_LAYER_POS_HIDDEN);
    
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_IN)
    {
        NLibLayer *curr = self;
        while(curr)
        {
            nlib_layer_set_training_size(curr, n);
            curr = curr->next_layer;
        }
    }
    self->upload_training_io_data(self, data, n);
}

/** \brief  Inputs a previously uploaded training batch. Can only be used on input layers. 
 *  
 *  \param self     Pointer to the NLibLayer.
 *  \param indices  An array of at least mini_batch_size elements containing the indices of the datasets making up the batch.
 *  \return void
 */
inline void nlib_layer_input_training_batch(NLibLayer *self, unsigned int *indices)
{
    g_return_if_fail(self != NULL && indices != NULL && nlib_layer_get_position(self) == NLIB_LAYER_POS_IN);
    self->input_training_batch(self, indices);
}

/** \brief  Returns a newly allocated instance of the abstract NLibLayer-class.
 *
 *  \return A newly allocated NLibLayer that can be morphed into a concrete implementation.
 */
__attribute_warn_unused_result__
NLibLayer *nlib_layer_init();

#undef PRIVATE_DATA
#ifdef __cplusplus
}
#endif 
#endif // NLIB_LAYER_H_INCLUDED
