/**
 *  \brief  An NLibNetworkCommittee provides functions to unify the outputs of various networks ("members" of the committee) to achieve a better classification accuracy. 
 *  \file   NLibNetworkCommittee.h
 *  \author Lennard Gaeher
 *  \date   12/05/2016
 *
 *  Currently, there are three different algorithms available:
 *  NUM: The members of the committee vote.
 *  AVG: In addition to NUM, the confidence of the members is taken into consideration.
 *  COMBINE: The member's outputs serve as an input to another so-called "combination network" which then determines the final result.
 */

#ifndef NLIB_NETWORK_COMMITTEE_H_INCLUDED
#define NLIB_NETWORK_COMMITTEE_H_INCLUDED

#include "NLibNetwork.h"
#include "Util.h"
#include <gsl/gsl_blas.h>
#include <gsl/gsl_vector.h>
#include <glib.h>

#ifdef __cplusplus
extern "C" {
#endif 

/// Type-definition for an NLibNetworkCommittee's output algorithms.
typedef unsigned short NLibNetworkCommitteeAlgo;
/**
 *  \brief  An enum defining the various algorithms that can be used by an NLibNetworkCommittee.
 */
enum
{
    NLIB_NETWORK_COMMITTEE_AVG = 1, ///< The output probabilities for the different classes will be averaged across all members.
    NLIB_NETWORK_COMMITTEE_NUM,     ///< The members vote, the different confidence of the networks is ignored. Falls back to AVG if no clear result can be determined.
    NLIB_NETWORK_COMMITTEE_COMBINE  ///< The member's outputs serve as an input to another so-called "combination network" which then determines the final result.
};

/**
 *  \brief  Data structure of an NLibNetworkCommittee.
 */
typedef struct _NLibNetworkCommittee
{
    GList *networks;        ///< A list containing pointers to the networks.
    void *private_data;     ///< Pointer to the committee's private data.
} NLibNetworkCommittee;

/** \brief  Sets the batch size used for all of the committee's networks.
 *  
 *  \param  self        Pointer to the NLibNetworkCommittee.
 *  \param  batch_size  The batch size used for forward/backward propagation.
 *  \return void
 */ 
void nlib_network_committee_set_batch_size(NLibNetworkCommittee *self, unsigned int batch_size);

/** \brief  Enables training mode for all of the committee's networks.
 * 
 *  \param  self    Pointer to the NLibNetworkCommittee.
 *  \return void
 */
void nlib_network_committee_init_training(NLibNetworkCommittee *self);

/** \brief  Disables training mode for all of the committee's networks.
 * 
 *  \param  self    Pointer to the NLibNetworkCommittee.
 *  \return void
 */
void nlib_network_committee_exit_training(NLibNetworkCommittee *self);

/** \brief  Initializes a new NLibNetworkCommittee.
 *
 *  \param algo The algorithm the committee shall use. Either NLIB_NETWORK_COMMITTEE_AVG, _NUM or _COMBINE.
 *  \return     A newly allocated NLibNetworkCommittee which should be freed with nlib_network_committee_free() after usage.
 */
__attribute_warn_unused_result__
NLibNetworkCommittee *nlib_network_committee_new(NLibNetworkCommitteeAlgo algo);

/** \brief  Frees an NLibNetworkCommittee.
 *
 *  \param self               Pointer to the NLibNetworkCommittee.
 *  \param destroy_networks   true if all networks the committee hold a reference to (including the combination network, if existent) shall be freed, too.
 *  \return void
 */
void nlib_network_committee_free(NLibNetworkCommittee *self, bool destroy_networks);

/** \brief  Returns whether the NLibNetworkCommittee supports training via backpropagation in its current configuration.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \return         true if backpropagation is supported, false otherwise.
 */
bool nlib_network_committee_can_backpropagate(NLibNetworkCommittee *self);

/** \brief  Sets the combination network the NLibNetworkCommittee shall use if the COMBINE-algorithm is used.
 *
 *  \param  self              A pointer to the NLibNetworkCommittee.
 *  \param  combination_net   A pointer to the NLibNetwork which shall be used for combination.
 *                            The number of input neurons has to match the sum of all output neurons of the committee's memebers.
 *  \return                   true if the operation was successful, false if an error occurred, for example if the algorithm is not set to COMBINE or 
 *                            if the number of input neurons does not match.
 */
bool nlib_network_committee_set_combination_net(NLibNetworkCommittee *self, NLibNetwork *combination_net);

/** \brief  Returns a pointer to the combination network being used.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \return         A pointer to the combination network being currently used, or NULL if the algorithm is not set to COMBINE or no network is set.
 */
__attribute_warn_unused_result__
NLibNetwork *nlib_network_committee_get_combination_net(NLibNetworkCommittee *self);

/** \brief  Trains the combination network via stochastic gradient descent if the COMBINE algorithm is in use.
 *
 *          After training the combination network, the committee's members should not be changed/trained/etc anymore.
 *
 *  \param  self                A pointer to the NLibNetworkCommittee.
 *  \param  training_dataset    A pointer to the NLibDataset containing the training data.
 *  \param  learrning_rate      learning rate
 *  \param  epochs              The number of epochs the network shall be trained.
 *  \param  batch_size          mini-batch-size for stochastic gradient descent
 *  \return void
 */
void nlib_network_committee_sgd_combination_network(NLibNetworkCommittee *self, NLibDataset *training_dataset,
                                                    double learning_rate, unsigned int epochs, unsigned int batch_size);

/** \brief  Adds a new member to an NLibNetworkCommittee.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param net      A pointer to the NLibNetwork.
 *  \return void
 */
void nlib_network_committee_append_network(NLibNetworkCommittee *self, NLibNetwork *net);

/** \brief  Returns a pointer to the nth network of the NLibNetworkCommittee.
 *
 *  \param self     A pointer to the NLibnetworkCommittee.
 *  \param n        0-based index of the network to return.
 *  \return         A pointer to the nth member of the committee. The network must not be freed or altered in any other unexpected way.
 */
__attribute_warn_unused_result__
NLibNetwork *nlib_network_committee_get_nth(NLibNetworkCommittee *self, unsigned int n);

/** \brief  Sets the NLibNetworkCommittee's output algorithm.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param algo     The algorithm which shall be used. Either NLIB_NETWORK_COMMITTEE_AVG, _NUM or _COMBINE.
 *                  If the COMBINE-algorithm will be used, a combination network will have to be set.
 *  \return void
 */
void nlib_network_committee_set_algorithm(NLibNetworkCommittee *self, NLibNetworkCommitteeAlgo algo);

/** \brief  Forward-propagates an input vector through the NLibNetworkCommittee.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param in_data  A pointer to a gsl_vector containing the input data.
 *  \return void
 */
void nlib_network_committee_feedforward(NLibNetworkCommittee *self, gsl_vector *in_data);

/** \brief     Determines the NLibNetworkCommittee's total output for the last input.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \return         0-based index of the output neuron with the highest activation after applying the selected algorithm; or -1 if a error occurred.
 */
int nlib_network_committee_get_classification(NLibNetworkCommittee *self);

/** \brief  Determines the committee's classification accuracy on an NLibDataset.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \param  data    A pointer to the NLibDataset with which the accuracy will be measured.
 *  \return         Classification accuracy of the committee in range [0.0, 100.0], or 0.0 if an error occurred.
 */
double nlib_network_committee_validate(NLibNetworkCommittee *self, NLibDataset *data);

/** \brief  Returns a newly allocated gsl_vector* containing the committee's output.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \return         A pointer to a newly allocated gsl_vector containing the committee's output. Should be freed with gsl_vector_free() after usage.
 */
__attribute_warn_unused_result__
gsl_vector *nlib_network_committee_get_output_vector(NLibNetworkCommittee *self);

/** \brief  Loads an NLibNetworkCommittee from a file.
 *
 *  File format:
 *  Line 1: algorithm to use (either "average", "num" or "combine")
 *  Line 2: number of networks n
 *  The following n lines have to contain the relative paths to the members of the committee.
 *  If the algorithm is set to "combine", the first network has to be the combination network.
 *  \param  path_to_file    File path to the definition file.
 *  \param  use_cuda        true if the networks shall use CUDA.
 *  \param  error           A pointer to a NULL-initialized GError, or NULL.
 *  \return                 A newly allocated NLibNetworkCommittee which should be freed with nlib_network_committee_free() after usage, or NULL if an error occurred.
 */
__attribute_warn_unused_result__
NLibNetworkCommittee *nlib_network_committee_load_from_file(char *path_to_file, bool use_cuda, GError **error);

/** \brief  Saves all of the committee's members to the file the were loaded from.
 *
 *          Only the networks loaded with nlib_network_committee_load_from_file() will be saved.
 *          If the COMBINE-algorithm is used, the combination network will NOT be saved.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param  error   A pointer to a NULL-initialized GError, or NULL.
 *  \return void
 */
void nlib_network_committee_save_networks(NLibNetworkCommittee *self, GError **error);

/** \brief  Uses gradient descent to train all the committee's networks.
 *
 *          This is a comfort function. You can also train all the networks individually.
 *
 *  \param self             A pointer to the NLibNetworkCommittee.
 *  \param in               An array of gsl_vectors containing at least batch_size elements that will be used for input.
 *  \param desired_out      An array of gsl_vectors containing at least batch_size elements that will be used for desired output.
 *  \param batch_size       Batch size.
 *  \param learning_rate    Learning rate.
 *  \return void
 */
void nlib_network_committee_gradient_descent(NLibNetworkCommittee *self, gsl_vector **in, gsl_vector **desired_out,
                                             unsigned int batch_size, double learning_rate);

/** \brief  Uses stochastic gradient descent to train all members of the committee and validates progress with a test dataset (which will be output to stdout).
 *
 *          This is a comfort function. You can also train all the networks individually.
 *          It cannot be guaranteed that the members will get trained with the same training data in the same order, so learning speeds might differ.
 *
 * \param self              A pointer to the NLibNetworkCommittee.
 * \param training          A pointer to an NLibDataset containing the training data.
 * \param learning_rate     Learning rate
 * \param epochs            Number of epochs
 * \param batch_size        Mini-batch size used for stochastic gradient descent.
 * \param validation        Validation dataset used to test the accuracy after each epoch.
 * \param validate_training true if the accuracy shall be calculated on the training dataset in addition to the test dataset.
 * \return void
 *
 */
void nlib_network_committee_sgd_validation(NLibNetworkCommittee *self, NLibDataset *training, double learning_rate,
                                           unsigned int epochs, unsigned int batch_size,
                                           NLibDataset *validation, bool validate_training);

/** \brief     Uses stochastic gradient descent to train all members of the committee and validates progress with a test dataset. 
 *             After each epoch a callback function will get notified.
 *
 *             This is a comfort function. You can also train all the networks individually.
 *             It cannot be guaranteed that the members will get trained with the same training data in the same order, so learning speeds might differ.
 *
 * \param self              A pointer to the NLIbNetworkCommittee.
 * \param training          A pointer to an NLibDataset containing the training data.
 * \param learning_rate     Learning rate
 * \param epochs            Number of epochs
 * \param batch_size        Mini-batch size used for stochastic gradient descent.
 * \param validation        Validation dataset used to test the accuracy after each epoch.
 * \param validate_training true if the accuracy shall be calculated on the training dataset in addition to the test dataset.
 * \param callback_func     A pointer to an NLibNetworkCallbackFunc that should get notified by the individual networks after each epoch.
 * \param user_data         Pointer to user data that will be passed on to the callback function.
 * \return void
 */
void nlib_network_committee_sgd_validation_callback(NLibNetworkCommittee *self, NLibDataset *training, double learning_rate,
                                                    unsigned int epochs, unsigned int batch_size, NLibDataset *validation,
                                                    bool validate_training, NLibNetworkCallbackFunc callback_func,
                                                    void *user_data);

/** \brief  Uses stochastic gradient descent to train the committee's networks.
 *
 *          This is a comfort function. You can also train all the networks individually.
 *          It cannot be guaranteed that the members will get trained with the same training data in the same order, so learning speeds might differ.
 *
 * \param self              A pointer to the NLIbNetworkCommittee.
 * \param training          A pointer to an NLibDataset containing the training data.
 * \param learning_rate     Learning rate
 * \param epochs            Number of epochs
 * \param batch_size        Mini-batch size used for stochastic gradient descent.
 *  \return  void
 *
 */
void nlib_network_committee_sgd(NLibNetworkCommittee *self, NLibDataset *dataset, double learning_rate,
                                unsigned int epochs, unsigned int batch_size);

#ifdef __cplusplus
}
#endif 
#endif // NLIB_NETWORK_COMMITTEE_H_INCLUDED
