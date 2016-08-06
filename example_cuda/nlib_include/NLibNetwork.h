/**
 *  \brief  An NLibNetwork models a FeedForward neural network.
 *  \file   NLibNetwork.h
 *  \author Lennard Gaeher
 *  \date   05/05/2016
 *
 *  A NLibNetwork consists of several NLibLayers whic act completely autonomously. It offers FeedForward operations and can train its individual layers via backpropagation.
 *  All layers have to be subclasses of an NLibLayer.
 *  The NLibLayers contained in the network can have CUDA-support, which then is provided via the network.
 *  One can create an NLibNetwork in several different ways. On the one hand, an empty network as well as the individual layers can be created in C-code and then be added to the network.
 *  On the other hand, a creation via xml-files completely without C-code is possible, too.
 *  An NLibNetwork can also be written to a xml-file which will then contain the network's metadata. 
 *  The weights and biases will be written to a binary file. This file currently is NOT platform-independent and should only be shared among platforms using the same double-format.
 */

#ifndef NETWORK_H_INCLUDED
#define NETWORK_H_INCLUDED

#include "NLibModuleLoader.h"
#include <gsl/gsl_blas.h>
#include <libxml2/libxml/encoding.h>
#include <libxml2/libxml/xmlwriter.h>
#include <glib.h>

#include "NLibLayer.h"
#include "NLibDataset.h"
#include "Util.h"

#ifdef __cplusplus
extern "C" {
#endif 

enum
{
     ERR_NETWORK_XML_PARSE = 10,   ///< error which can occur while parsing a network's xml-file
     ERR_NETWORK_XML_OPEN,         ///< error which can occur while opening a network's xml-file
     ERR_NETWORK_XML_SAVE,         ///< error which can occur while saving a network's xml-file
     ERR_NETWORK_LOAD,             ///< error which can occur while loading a network from a file
     ERR_NETWORK_SAVE              ///< error which can occur while saving a network to a file
};

/**
 *  \brief Data structure of an NLibNetwork.
 */
typedef struct _NLibNetwork
{
    NLibLayer *in_layer;        ///< pointer to the input layer
    NLibLayer *out_layer;       ///< pointer to the output layer

    void *private_data;         ///< pointer to the network's private data, which should not be accessed directly
} NLibNetwork;

/**
 *  \brief Data structure for all private data of an NLibNetwork.
 */
typedef struct _NLibNetworkPrivate
{
    unsigned int layer_count;   ///< number of layers
    unsigned int batch_size;    ///< batch size
    char *name;                 ///< string containing the network's name
    bool use_cuda;              ///< true if the network uses CUDA to accelerate computations, false otherwise
} NLibNetworkPrivate;

/// private macro to access the network's private data
#define PRIVATE_DATA(ptr) ((NLibNetworkPrivate*) (ptr->private_data))

/** \brief Callback function-type for training a network.
 *
 * \param epoch                 current epoch
 * \param accuracy_validation   classification accuracy on test dataset
 * \param accuracy_training     classifiction accuracy on training dataset
 * \param user_data             pointer with user data
 * \return          true if trainin should be continued, false otherwise
 */
typedef bool (*NLibNetworkCallbackFunc)(int epoch, double accuracy_validation, double accuracy_training,
                                        void *user_data);

/** \brief  Enables training mode for all of the network's layers and allocates training resources.
 * 
 *  \param  self    Pointer to the NLibNetwork.
 *  \return void
 */
inline void nlib_network_init_training(NLibNetwork *self)
{
    g_return_if_fail(self != NULL);
    
    NLibLayer *current_layer = self->in_layer;
    while(current_layer != NULL)
    {
        nlib_layer_init_training(current_layer);
        current_layer = current_layer->next_layer;
    }
}

/** \brief  Ends training mode for all of the network's layers and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibNetwork.
 *  \return void
 */
inline void nlib_network_exit_training(NLibNetwork *self)
{
    g_return_if_fail(self != NULL);
    
    NLibLayer *current_layer = self->in_layer;
    while(current_layer != NULL)
    {
        nlib_layer_exit_training(current_layer);
        current_layer = current_layer->next_layer;
    }
}

/** \brief  Sets the batch-propagation size for all of the network's layers.
 * 
 *          This function should not be called too often since it will resize nearly all of the layers' data.
 * 
 *  \param  self    Pointer to the NLibNetwork.
 *  \param  batch_size  Batch size (> 0). All subsequent calls to functions setting the input of the network 
 *                      will expect input vectors with batch_size * in_neuron_number. 
 *  \return void 
 */
inline void nlib_network_set_batch_size(NLibNetwork *self, unsigned int batch_size)
{
    g_return_if_fail(self != NULL && batch_size > 0);
    
    PRIVATE_DATA(self)->batch_size = batch_size;
    NLibLayer *current_layer = self->in_layer;
    while(current_layer != NULL && current_layer != NULL)
    {
        nlib_layer_set_batch_size(current_layer, batch_size);
        current_layer = current_layer->next_layer;
    }
}

/** \brief  Sets the momentum for all of the network's layers.
 * 
 *  \param  self        Pointer to the NLibNetwork.
 *  \param  momentum    Momentum  
 *  \return void 
 */
inline void nlib_network_set_momentum(NLibNetwork *self, double momentum)
{
    g_return_if_fail(self != NULL && momentum >= 0.0);
    NLibLayer *current_layer = self->in_layer;
    while(current_layer != NULL && current_layer != NULL)
    {
        nlib_layer_set_momentum(current_layer, momentum);
        current_layer = current_layer->next_layer;
    }
}

/** \brief  Sets the regularization parameter for all of the network's layers.
 *  
 *  \param  self                    Pointer to the NLibNetwork.
 *  \param  regularization_param    The regularization parameter for the layers (the meaning is specific to the chosen regularization).
 *  \return void
 */
inline void nlib_network_set_regularization_param(NLibNetwork *self, double regularization_param)
{
    g_return_if_fail(self != NULL && regularization_param >= 0.0);
    NLibLayer *current_layer = self->in_layer;
    while(current_layer != NULL)
    {
        nlib_layer_set_regularization_param(current_layer, regularization_param);
        current_layer = current_layer->next_layer;
    }
}

/** \brief  Return whether the network in its current configuration supports training via backpropagation.
 *
 *  \param  self    pointer to the NLibNetwork
 *  \return         true if backpropagation is supported, false otherwise.
 */
inline bool nlib_network_can_backpropagate(NLibNetwork *self)
{
    g_return_val_if_fail(self != NULL, false);

    bool can_backpropagate = true;
    NLibLayer *current_layer = self->in_layer->next_layer;
    while(current_layer != NULL)
    {
        if(!nlib_layer_can_backpropagate(current_layer))
            can_backpropagate = false;
        current_layer = current_layer->next_layer;
    }

    return can_backpropagate;
}

/** \brief  Returns whether the network is using CUDA to accelerate computations.
 *
 *  \param self     pointer to the NLibNetwork
 *  \return         true if CUDA is supported, false otherwise.
 */
inline bool nlib_network_get_use_cuda(NLibNetwork *self)
{
    g_return_val_if_fail(self != NULL, false);

    return PRIVATE_DATA(self)->use_cuda;
}

/** \brief  Returns the network's number of layers.
 *
 *  \param self pointer to the NLibNetwork
 *  \return     the network's number of layers as an unsigned int
 */
inline unsigned int nlib_network_get_layer_count(NLibNetwork *self)
{
    g_return_val_if_fail(self != NULL, 0);

    return PRIVATE_DATA(self)->layer_count;
}

/** \brief  Returns the network's name as a newly allocated string.
 *
 *  \param self     pointer to the NLibNetwork.
 *  \return         newly allocated string containing the network's name. Should be freed with g_free().
 */
inline char *nlib_network_get_name(NLibNetwork *self)
{
    g_return_val_if_fail(self != NULL && PRIVATE_DATA(self)->name != NULL, NULL);

    char *name_copy = g_new(char, strlen(PRIVATE_DATA(self)->name) + 1);
    strcpy(name_copy, PRIVATE_DATA(self)->name);
    return name_copy;
}

/** \brief Sets the network's name.
 *
 *  \param self     pointer to the NLibNetwork.
 *  \param name     String containing the network's name. The string is copied internally, so it can be freed after setting the name.
 *  \return void
 */
inline void nlib_network_set_name(NLibNetwork *self, const char *name)
{
    g_return_if_fail(self != NULL && name != NULL);

    PRIVATE_DATA(self)->name = g_renew(char, PRIVATE_DATA(self)->name, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
}

/** \brief Initializes a new NLibNetwork.
 *
 * \param name          Name of the network. Will be copied internally.
 * \param use_cuda      true, if CUDA shall be used. Only valid if compiled with USE_CUDNN defined.
 * \return              A newly allocated NLIbNetwork that should be freed with nlib_network_free() after usage.
 */
__attribute_warn_unused_result__
NLibNetwork *nlib_network_new(const char *name, bool use_cuda);

/** \brief Creates a new NLibNetwork defined by an xml-file.
 *
 * \param filename      path to the xml-file defining the network
 * \param use_cuda      true if CUDA shall be used
 * \param error         a pointer to a GError initialized with NULL, or NULL
 * \return              a pointer to a newly allocated NLibNetwork which should be freed with nlib_network_free() after usage, or NULL if an error occurred
 *
 */
__attribute_warn_unused_result__
NLibNetwork *nlib_network_new_from_file(const char *filename, bool use_cuda, GError **error);

/** \brief Frees an NLibNetwork, including all layers the network holds a reference to.
 *
 * \param self      pointer to the NLibNetwork
 * \return void
 *
 */
void nlib_network_free(NLibNetwork *self);

/** \brief Appends a new NLibLayer to the network which will act as the output layer from then on.
 *
 * \param self      pointer to the NLibNetwork.
 * \param layer     pointer to the NLibLayer which shall get appended.
 * \return void
 *
 */
void nlib_network_append_layer(NLibNetwork *self, NLibLayer *layer);

/** \brief Forward-propagates an input through the NLibNetwork.
 *
 * \param self      pointer to the NLibNetwork.
 * \param in_data   A pointer to the gsl_vector containing the input data. Dimensions should match the dimensions of the input layer.
 * \return void
 *
 */
void nlib_network_feedforward(NLibNetwork *self, gsl_vector *in_data);

/** \brief Uses stochastic gradient descent to train the network.
 *
 * \param self              pointer to the NLibNetwork
 * \param dataset           pointer to the NLibDataset used for supervised learning
 * \param learning_rate     learning rate
 * \param epochs            number of epochs
 * \param batch_size        mini batch size used to approximate the gradient
 * \return void
 *
 */
void nlib_network_sgd(NLibNetwork *self, NLibDataset *dataset, double learning_rate, unsigned int epochs,
                      unsigned int batch_size);

/** \brief  Validates the classification accuracy of the network with a test dataset.
 *
 * \param self              a pointer to the NLibNetwork
 * \param validation_set    pointer to the NLibDataset containing the test data
 * \return                  classification accuracy of the network in range [0.0, 100.0]
 *
 */
double nlib_network_validate(NLibNetwork *self, NLibDataset *validation_set);

/** \brief  Uses stochastic gradient descent to train the network and validates test accuracy after every epoch (which then is output to stdout).
 *
 * \param self              pointer to the NLibNetwork
 * \param training          pointer to an NLibDataset used for training
 * \param learning_rate     learning rate
 * \param epochs            number of epochs
 * \param batch_size        mini batch size used to approximate the gradient
 * \param validation        pointer to an NLibDataset used for testing the accuracy
 * \param validate_training true if accuracy should be tested on training dataset in addition to the test dataset
 * \return void
 *
 */
void nlib_network_sgd_validation(NLibNetwork *self, NLibDataset *training, double learning_rate,
                                 unsigned int epochs, unsigned int batch_size, NLibDataset *validation,
                                 bool validate_training);

/** \brief  Uses stochastic gradient descent to train the network and validates test accuracy after every epoch. A callback function will be notified with the results.
 *
 * \param self                  pointer to the NLibNetwork
 * \param training              pointer to an NLibDataset used for training
 * \param learning_rate         learning rate
 * \param epochs                number of epochs
 * \param batch_size            mini batch size used to approximate the gradient
 * \param validation            pointer to an NLibDataset used for testing the accuracy
 * \param validate_training     true if accuracy should be tested on training dataset in addition to the test dataset
 * \param callback_func         Pointer to an NLibNetworkCallbackFunc which will be notified after each epoch. If the function returns 'true', training will go on, otherwise training is canceled.
 * \param user_data             pointer to user data which will be passed to the callback function
 * \return void
 */
void nlib_network_sgd_validation_callback(NLibNetwork *self, NLibDataset *training, double learning_rate,
                                          unsigned int epochs, unsigned int batch_size,
                                          NLibDataset *validation, bool validate_training,
                                          NLibNetworkCallbackFunc callback_func, void *user_data);

/** \brief Returns the current classification of the NLibNetwork.
 *
 * \param self      pointer to the NLibNetwork
 * \return          0-based classification which represents the index of the output neuron with the highest activation
 *
 */
unsigned int nlib_network_get_classification(NLibNetwork *self);

/** \brief  Saves an NLibNetwork to a pair of xml- and net-files.
 *
 *  \param self             pointer to the NLibNetwork.
 *  \param filename         path to target files without a file ending, the appropriate file endings will be added automatically 
 *  \param error            pointer to a NULL-initialized GError, or NULL
 *  \return void
 */
void nlib_network_save_to_file(NLibNetwork *self, const char *filename, GError **error);

/** \brief  Creates an NLibNetwork from a pair of xml- and net-files.
 *
 *  \param filename     path to target files without a file ending, the appropriate file endings will be added automatically 
 *  \param use_cuda     true if the network shall use CUDA. Only used if compiled with USE_CUDNN.
 *  \param error        pointer to a NULL-initialized GError, or NULL
 *  \return             a newly created NLibNetwork which should be freed with nlib_network_free() after usage
 */
__attribute_warn_unused_result__
NLibNetwork *nlib_network_load_from_file(const char *filename, bool use_cuda, GError **error);

#undef PRIVATE_DATA
#ifdef __cplusplus
}
#endif 
#endif // NETWORK_H_INCLUDED
