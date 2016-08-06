#include "NLibNetworkCommittee.h"

/**
 *  \brief  Data structure containing an NLibNetworkCommittee's private data.
 */
typedef struct _NLibNetworkCommitteePrivate
{
    NLibNetworkCommitteeAlgo algorithm;     ///< Algorithm the committee shall use
    NLibNetwork *combination_net;           ///< Pointer to the combination network if the COMBINE-algorithm is used
    GList *net_paths;                       ///< List containing the file paths the individual networks (except the combination network) were loaded from
    
    uint_fast32_t batch_size;
} NLibNetworkCommitteePrivate;

/// Private macro to access the committee's private data
#define PRIVATE_DATA(self) ((NLibNetworkCommitteePrivate*) (self->private_data))

/** \brief  Sets the batch size used for all of the committee's networks.
 *  
 *  \param  self        Pointer to the NLibNetworkCommittee.
 *  \param  batch_size  The batch size used for forward/backward propagation.
 *  \return void
 */ 
void nlib_network_committee_set_batch_size(NLibNetworkCommittee *self, uint_fast32_t batch_size)
{
    PRIVATE_DATA(self)->batch_size = batch_size;
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        nlib_network_set_batch_size((NLibNetwork*) current_node->data, batch_size);
        current_node = current_node->next;
    }
    
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_COMBINE && PRIVATE_DATA(self)->combination_net)
        nlib_network_set_batch_size(PRIVATE_DATA(self)->combination_net, batch_size);
}

/** \brief  Enables training mode for all of the committee's networks.
 * 
 *  \param  self    Pointer to the NLibNetworkCommittee.
 *  \return void
 */
void nlib_network_committee_init_training(NLibNetworkCommittee *self)
{
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        nlib_network_init_training((NLibNetwork*) current_node->data);
        current_node = current_node->next;
    }
    
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_COMBINE && PRIVATE_DATA(self)->combination_net)
        nlib_network_init_training(PRIVATE_DATA(self)->combination_net);
}

/** \brief  Disables training mode for all of the committee's networks.
 * 
 *  \param  self    Pointer to the NLibNetworkCommittee.
 *  \return void
 */
void nlib_network_committee_exit_training(NLibNetworkCommittee *self)
{
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        nlib_network_exit_training((NLibNetwork*) current_node->data);
        current_node = current_node->next;
    }
    
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_COMBINE && PRIVATE_DATA(self)->combination_net)
        nlib_network_exit_training(PRIVATE_DATA(self)->combination_net);
}

/** \brief  Initializes a new NLibNetworkCommittee.
 *
 *  \param algo The algorithm the committee shall use. Either NLIB_NETWORK_COMMITTEE_AVG, _NUM or _COMBINE.
 *  \return     A newly allocated NLibNetworkCommittee which should be freed with nlib_network_committee_free() after usage.
 */
NLibNetworkCommittee *nlib_network_committee_new(NLibNetworkCommitteeAlgo algo)
{
    NLibNetworkCommittee *self = g_new0(NLibNetworkCommittee, 1);
    self->private_data = g_new0(NLibNetworkCommitteePrivate, 1);
    PRIVATE_DATA(self)->algorithm = algo;
    return self;
}

/** \brief  Frees an NLibNetworkCommittee.
 *
 *  \param self               Pointer to the NLibNetworkCommittee.
 *  \param destroy_networks   true if all networks the committee hold a reference to (including the combination network, if existent) shall be freed, too.
 *  \return void
 */
void nlib_network_committee_free(NLibNetworkCommittee *self, bool destroy_networks)
{
    g_return_if_fail(self != NULL);

    if(destroy_networks)
        g_list_free_full(self->networks, (GDestroyNotify) &nlib_network_free);
    else g_list_free(self->networks);

    if(PRIVATE_DATA(self)->combination_net != NULL)
        nlib_network_free(PRIVATE_DATA(self)->combination_net);

    g_list_free_full(PRIVATE_DATA(self)->net_paths, (GDestroyNotify) &g_free);
    g_free(self->private_data);
    g_free(self);
}

/** \brief  Returns whether the NLibNetworkCommittee supports training via backpropagation in its current configuration.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \return         true if backpropagation is supported, false otherwise.
 */
extern inline bool nlib_network_committee_can_backpropagate(NLibNetworkCommittee *self)
{
    bool can_backpropagate = true;
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        if(!nlib_network_can_backpropagate((NLibNetwork*) current_node->data))
            can_backpropagate = false;

        current_node = current_node->next;
    }

    return can_backpropagate;
}

/** \brief  Sets the combination network the NLibNetworkCommittee shall use if the COMBINE-algorithm is used.
 *
 *  \param  self              A pointer to the NLibNetworkCommittee.
 *  \param  combination_net   A pointer to the NLibNetwork which shall be used for combination.
 *                            The number of input neurons has to match the sum of all output neurons of the committee's memebers.
 *  \return                   true if the operation was successful, false if an error occurred, for example if the algorithm is not set to COMBINE or 
 *                            if the number of input neurons does not match.
 */
bool nlib_network_committee_set_combination_net(NLibNetworkCommittee *self, NLibNetwork *combination_net)
{
    if(self->networks != NULL)
    {
        //Assert that the number of input neurons matches the sum of all output neurons of the committee's members
        uint_fast32_t combination_net_input_count = 0;
        GList *current_node = self->networks;
        while(current_node != NULL)
        {
            if(__builtin_add_overflow(combination_net_input_count, nlib_layer_get_neuron_count(((NLibNetwork*) current_node->data)->out_layer), &combination_net_input_count))
            {
                //TODO: throw error
                return false;
            }
            current_node = current_node->next;
        }

        if(nlib_layer_get_neuron_count(combination_net->in_layer) != combination_net_input_count)
            return false;
    }

    PRIVATE_DATA(self)->combination_net = combination_net;
    return true;
}

/** \brief  Returns a pointer to the combination network being used.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \return         A pointer to the combination network being currently used, or NULL if the algorithm is not set to COMBINE or no network is set.
 */
NLibNetwork *nlib_network_committee_get_combination_net(NLibNetworkCommittee *self)
{
    return PRIVATE_DATA(self)->combination_net;
}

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
void nlib_network_committee_sgd_combination_network(NLibNetworkCommittee *self, NLibDataset *training_dataset, double learning_rate, uint_fast32_t epochs, uint_fast32_t batch_size)
{
    uint_fast32_t batch_size_back = PRIVATE_DATA(self)->batch_size;
    nlib_network_committee_set_batch_size(self, 1);
    
    uint_fast32_t combination_net_input_size = nlib_layer_get_neuron_count((PRIVATE_DATA(self)->combination_net->in_layer));
    NLibDataset *combined_train_set = nlib_dataset_new(nlib_dataset_get_label_number(training_dataset), 1, combination_net_input_size);

    //Build actual training dataset containing the output of the committee's members
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(training_dataset); i++)
    {
        gsl_vector *combination_in = gsl_vector_calloc(combination_net_input_size);

        uint_fast32_t current_index = 0;
        GList *current_node = self->networks;
        while(current_node != NULL)
        {
            nlib_network_feedforward((NLibNetwork*) current_node->data, training_dataset->input[i]);

            gsl_vector *activations = nlib_layer_get_activations_uniform(((NLibNetwork*) current_node->data)->out_layer);
            for(uint_fast32_t j = 0; j < activations->size; j++, current_index++)
                gsl_vector_set(combination_in, current_index, gsl_vector_get(activations, j));

            gsl_vector_free(activations);
            current_node = current_node->next;
        }

        nlib_dataset_append(combined_train_set, combination_in, training_dataset->desired_output[i]);
        gsl_vector_free(combination_in);
    }

    //Use the newly-built dataset to train the combination network
    nlib_network_sgd(PRIVATE_DATA(self)->combination_net, combined_train_set, learning_rate, epochs, batch_size);
    nlib_dataset_free(combined_train_set);
    nlib_network_committee_set_batch_size(self, batch_size_back);
}

/** \brief  Adds a new member to an NLibNetworkCommittee.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param net      A pointer to the NLibNetwork.
 *  \return void
 */
void nlib_network_committee_append_network(NLibNetworkCommittee *self, NLibNetwork *net)
{
    if(self->networks != NULL)
    {
        if(nlib_layer_get_neuron_count(((NLibNetwork*)self->networks->data)->out_layer) != nlib_layer_get_neuron_count(net->out_layer))
            return;
    }

    //Append the network to the list of networks; the file path is NULL since the network was not loaded from a file directly
    self->networks = g_list_append(self->networks, net);
    PRIVATE_DATA(self)->net_paths = g_list_append(PRIVATE_DATA(self)->net_paths, NULL);
}

/** \brief  Returns a pointer to the nth network of the NLibNetworkCommittee.
 *
 *  \param self     A pointer to the NLibnetworkCommittee.
 *  \param n        0-based index of the network to return.
 *  \return         A pointer to the nth member of the committee. The network must not be freed or altered in any other unexpected way.
 */
NLibNetwork *nlib_network_committee_get_nth(NLibNetworkCommittee *self, uint_fast32_t n)
{
    return (NLibNetwork*) g_list_nth_data(self->networks, n);
}

/** \brief  Sets the NLibNetworkCommittee's output algorithm.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param algo     The algorithm which shall be used. Either NLIB_NETWORK_COMMITTEE_AVG, _NUM or _COMBINE.
 *                  If the COMBINE-algorithm will be used, a combination network will have to be set.
 *  \return void
 */
void nlib_network_committee_set_algorithm(NLibNetworkCommittee *self, NLibNetworkCommitteeAlgo algo)
{
    PRIVATE_DATA(self)->combination_net = NULL;
    PRIVATE_DATA(self)->algorithm = algo;
}

/** \brief  Forward-propagates an input vector through the NLibNetworkCommittee.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param in_data  A pointer to a gsl_vector containing the input data.
 *  \return void
 */
void nlib_network_committee_feedforward(NLibNetworkCommittee *self, gsl_vector *in_data)
{
    uint_fast32_t combination_net_input_size = 0;
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        if(__builtin_add_overflow(combination_net_input_size, nlib_layer_get_neuron_count(((NLibNetwork*) current_node->data)->out_layer), &combination_net_input_size))
        {
            //TODO: throw error
            return;
        }
        nlib_network_feedforward((NLibNetwork*) current_node->data, in_data);
        current_node = current_node->next;
    }
    if(__builtin_mul_overflow(combination_net_input_size, PRIVATE_DATA(self)->batch_size, &combination_net_input_size))
    {
        //TODO: throw error
        return;
    }

    //If COMBINE-algorithm is being used: propagate the member's outputs through the combination network
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_COMBINE && PRIVATE_DATA(self)->combination_net != NULL)
    {
        gsl_vector *combination_in = gsl_vector_calloc(combination_net_input_size);

        //Build up input vector for the combination network
        uint_fast32_t current_index = 0;
        current_node = self->networks;
        while(current_node != NULL)
        {
            gsl_vector *activations = nlib_layer_get_activations_uniform(((NLibNetwork*) current_node->data)->out_layer);
            for(uint_fast32_t i = 0; i < activations->size; i++, current_index++)
                gsl_vector_set(combination_in, current_index, gsl_vector_get(activations, i));

            gsl_vector_free(activations);
            current_node = current_node->next;
        }

        //Propagate input vector through the combination network
        nlib_network_feedforward(PRIVATE_DATA(self)->combination_net, combination_in);
        gsl_vector_free(combination_in);
    }
}

/** \brief          Determines the NLibNetworkCommittee's total output for the last input. This obviously only works with a batch_size of 1.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \return         0-based index of the output neuron with the highest activation after applying the selected algorithm; or -1 if a error occurred.
 */
int_fast64_t nlib_network_committee_get_classification(NLibNetworkCommittee *self)
{
    if(PRIVATE_DATA(self)->batch_size != 1)
    {
        char *err = NULL;
        sprintf_alloc(&err, "An error occurred in function nlib_network_get_classification(): Classification can only be acquired if batch_size is set to 1.\n");
        nlib_on_error(err);
        return -1;
    }

    bool is_unsure = false; //true if no clear result could be determined
    //NUM-algorithm 
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_NUM)
    {
        GList *current_node = self->networks;

        //Determine the vote of the networks
        gsl_vector *votes = gsl_vector_calloc(nlib_layer_get_neuron_count(((NLibNetwork*)self->networks->data)->out_layer));
        while(current_node != NULL)
        {
            uint_fast32_t index = nlib_network_get_classification((NLibNetwork*) current_node->data);
            gsl_vector_set(votes, index, gsl_vector_get(votes, index) + 1);
            current_node = current_node->next;
        }

        //Especially with only a few members, it can occur that there is no clear result
        //In this case, fall back to the AVG-algorithm
        uint_fast32_t largest_vote = 0;
        uint_fast32_t largest_vote_count = 0;
        for(uint_fast32_t i = 0; i < votes->size; i++)
        {
            if(gsl_vector_get(votes, i) > largest_vote)
                largest_vote = gsl_vector_get(votes, i);
        }
        for(uint_fast32_t i = 0; i < votes->size; i++)
        {
            if(gsl_vector_get(votes, i) == largest_vote)
                largest_vote_count++;
        }
        if(largest_vote_count > 1)
            is_unsure = true;

        if(is_unsure)
            gsl_vector_free(votes);
        else
        {
            uint_fast32_t result = gsl_blas_idamax(votes);
            gsl_vector_free(votes);
            return result;
        }
    }

    //AVERAGE-algorithm
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_AVG || is_unsure)
    {
        GList *current_node = self->networks;

        //Calculate sum of all output vectors
        gsl_vector *sum = gsl_vector_calloc(nlib_layer_get_neuron_count(((NLibNetwork*)self->networks->data)->out_layer));
        while(current_node != NULL)
        {
            NLibLayer *out_layer = ((NLibNetwork*) self->networks->data)->out_layer;
            gsl_vector *activations = nlib_layer_get_activations_uniform(out_layer);
            gsl_vector_add(sum, activations);
            gsl_vector_free(activations);
            current_node = current_node->next;
        }

        uint_fast32_t result = gsl_blas_idamax(sum);
        gsl_vector_free(sum);
        return result;
    }

    //COMBINE-algorithm 
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_COMBINE && PRIVATE_DATA(self)->combination_net != NULL)
    {
        gsl_vector *out = nlib_layer_get_activations_uniform(((NLibNetwork*)PRIVATE_DATA(self)->combination_net)->out_layer);
        uint_fast32_t result = gsl_blas_idamax(out);
        gsl_vector_free(out);
        return result;
    }

    return -1;
}

/** \brief  Determines the committee's classification accuracy on an NLibDataset.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \param  data    A pointer to the NLibDataset with which the accuracy will be measured.
 *  \return         Classification accuracy of the committee in range [0.0, 100.0], or 0.0 if an error occurred.
 */
double nlib_network_committee_validate(NLibNetworkCommittee *self, NLibDataset *data)
{
    //Propagate inputs and compare with desired outputs
    uint_fast32_t correctly_classified = 0;
    uint_fast32_t in_num = nlib_layer_get_neuron_count(((NLibNetwork*)self->networks->data)->in_layer);
    uint_fast32_t out_num = nlib_layer_get_neuron_count(((NLibNetwork*)self->networks->data)->out_layer);
    uint_fast32_t in_size_total;
    if(__builtin_mul_overflow(in_num, PRIVATE_DATA(self)->batch_size, &in_size_total))
    {
        //TODO: throw error
        return 0.0;
    }
    
    gsl_vector *input = gsl_vector_alloc(in_num);
    gsl_vector_view curr_view; 
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(data) - PRIVATE_DATA(self)->batch_size; i += PRIVATE_DATA(self)->batch_size)
    {
        for(uint_fast32_t j = 0; j < PRIVATE_DATA(self)->batch_size; j++)
        {
            curr_view = gsl_vector_subvector(input, j * in_num, in_num);
            gsl_vector_memcpy(&curr_view.vector, data->input[i + j]);
        }
        nlib_network_committee_feedforward(self, input);
        
        gsl_vector *out = nlib_network_committee_get_output_vector(self);
        for(uint_fast32_t j = 0; j < PRIVATE_DATA(self)->batch_size; j++)
        {
            curr_view = gsl_vector_subvector(out, j * out_num, out_num);
            if(gsl_blas_idamax(data->desired_output[i + j]) == gsl_blas_idamax(&curr_view.vector))
                correctly_classified++;
        }
        gsl_vector_free(out);
    }

    return ((double) correctly_classified / nlib_dataset_get_element_number(data)) * 100;
}

/** \brief  Returns a newly allocated gsl_vector* containing the committee's output.
 *
 *  \param  self    A pointer to the NLibNetworkCommittee.
 *  \return         A pointer to a newly allocated gsl_vector containing the committee's output. Should be freed with gsl_vector_free() after usage.
 */
gsl_vector *nlib_network_committee_get_output_vector(NLibNetworkCommittee *self)
{
    bool is_unsure = false; //true if no clear result could be determined
    uint_fast32_t out_num = nlib_layer_get_neuron_count(((NLibNetwork*) self->networks->data)->out_layer);
    uint_fast32_t out_size_total;
    if(__builtin_mul_overflow(out_num, PRIVATE_DATA(self)->batch_size, &out_size_total))
    {
        //TODO: throw error
        return NULL;
    }
    
    //NUM-algorithm 
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_NUM)
    {
        GList *current_node = self->networks;

        //Determine the vote of the networks
        gsl_vector *votes = gsl_vector_calloc(out_size_total);
        while(current_node != NULL)
        {
            gsl_vector *curr_out = nlib_layer_get_activations_uniform(((NLibNetwork*) current_node->data)->out_layer);
            for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->batch_size; i++)
            {
                gsl_vector_view curr_out_view = gsl_vector_subvector(curr_out, i * out_num, out_num);
                uint_fast32_t vote_index = gsl_blas_idamax(&curr_out_view.vector);
                gsl_vector_set(votes, i * out_num + vote_index, gsl_vector_get(votes, i * out_num + vote_index) + 1);
            }
            gsl_vector_free(curr_out);
            current_node = current_node->next;
        }

        //Especially with only a few members, it can occur that there is no clear result
        //In this case, fall back to the AVG-algorithm
        for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->batch_size && !is_unsure; i++)
        {
            uint_fast32_t largest_vote = 0;
            uint_fast32_t largest_vote_count = 0;
            for(uint_fast32_t j = 0; j < out_num; j++)
            {
                if(gsl_vector_get(votes, i * out_num + j) > largest_vote)
                    largest_vote = gsl_vector_get(votes, i * out_num + j);
            }
            for(uint_fast32_t j = 0; j < out_num; j++)
            {
                if(gsl_vector_get(votes, i * out_num + j) == largest_vote)
                    largest_vote_count++;
            }
            if(largest_vote_count > 1)
                is_unsure = true;
        }
        
        if(is_unsure)
            gsl_vector_free(votes);
        else
        {
            gsl_vector_scale(votes, 1.0 / g_list_length(self->networks));
            return votes;
        }
    }

    //AVERAGE-algorithm 
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_AVG || is_unsure)
    {
        GList *current_node = self->networks;

        //Calculate sum of all of the member's output vectors
        gsl_vector *sum = gsl_vector_calloc(out_size_total);
        while(current_node != NULL)
        {
            gsl_vector *activations = nlib_layer_get_activations_uniform(((NLibNetwork*) self->networks->data)->out_layer);
            gsl_vector_add(sum, activations);
            gsl_vector_free(activations);
            current_node = current_node->next;
        }

        //Divide all elements by number of members, so you get the average classification
        gsl_vector_scale(sum, 1.0 / g_list_length(self->networks));
        return sum;
    }

    //COMBINE-algorithm
    if(PRIVATE_DATA(self)->algorithm == NLIB_NETWORK_COMMITTEE_COMBINE && PRIVATE_DATA(self)->combination_net != NULL)
    {
        return nlib_layer_get_activations_uniform(((NLibNetwork*)PRIVATE_DATA(self)->combination_net)->out_layer);
    }

    return NULL;
}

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
 *  \return                 A newly allocated NLibNetworkCommittee which should be freed with nlib_network_committee_free() after usage, 
 *                          or NULL if an error occurred.
 */
NLibNetworkCommittee *nlib_network_committee_load_from_file(char *path_to_file, bool use_cuda, GError **error)
{
    g_autofree char *file_contents = NULL;
    size_t length = 0;
    if(!g_file_get_contents(path_to_file, &file_contents, &length, error))
        return NULL;

    NLibNetworkCommitteeAlgo algo = NLIB_NETWORK_COMMITTEE_AVG;
    uint_fast32_t network_count = 0;
    char *current_end_ptr = NULL;
    char *current_start_ptr = NULL;
    g_autofree char *temp = NULL;
    bool next_net_is_combination_net = false;
    NLibNetworkCommittee *self;
    
    //Read the input string until the first newline-character, this substring will contain the algorithm 
    current_start_ptr = file_contents;
    current_end_ptr = strchr(file_contents, '\n');
    if(current_end_ptr == NULL)
        goto on_error_build;

    temp = g_new(char, current_end_ptr - current_start_ptr + 1);
    strncpy(temp, current_start_ptr, current_end_ptr - current_start_ptr);
    temp[current_end_ptr - current_start_ptr] = '\0';
    if(strcmp(temp, "average") == 0)
        algo = NLIB_NETWORK_COMMITTEE_AVG;
    else if(strcmp(temp, "num") == 0)
        algo = NLIB_NETWORK_COMMITTEE_NUM;
    else if(strcmp(temp, "combine") == 0)
        algo = NLIB_NETWORK_COMMITTEE_COMBINE;
    else
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(50, 50, "An error occurred while loading an NLibNetworkCommittee (%s): Unknown algorithm %s.", path_to_file, temp);
        }
        return NULL;
    }
    g_free(g_steal_pointer(&temp));

    //Read the number of networks
    current_start_ptr = current_end_ptr + 1;
    if(current_start_ptr > file_contents + length)
    {
        goto on_error_build;
    }

    current_end_ptr = strchr(current_start_ptr, '\n');
    if(current_end_ptr == NULL)
    {
        goto on_error_build;
    }

    temp = g_new(char, current_end_ptr - current_start_ptr + 1);
    strncpy(temp, current_start_ptr, current_end_ptr - current_start_ptr);
    temp[current_end_ptr - current_start_ptr] = '\0';
    network_count = strtol(temp, NULL, 10);
    g_free(g_steal_pointer(&temp));

    self = nlib_network_committee_new(algo);
    if(algo == NLIB_NETWORK_COMMITTEE_COMBINE)
        next_net_is_combination_net = true;

    for(uint_fast32_t i = 0; i < network_count; i++)
    {
        //Read paths to networks
        current_start_ptr = current_end_ptr + 1;
        if(current_start_ptr > file_contents + length)
        {
            nlib_network_committee_free(self, true);
            goto on_error_build;
        }

        current_end_ptr = strchr(current_start_ptr, '\n');
        if(current_end_ptr == NULL)
        {
            nlib_network_committee_free(self, true);
            goto on_error_build;
        }

        temp = g_new(char, current_end_ptr - current_start_ptr + 1);
        strncpy(temp, current_start_ptr, current_end_ptr - current_start_ptr);
        temp[current_end_ptr - current_start_ptr] = '\0';

        NLibNetwork *new_network = nlib_network_load_from_file(temp, use_cuda, error);
        if(new_network == NULL)
        {
            nlib_network_committee_free(self, true);
            return NULL;
        }
        else
        {
            if(self->networks != NULL)
            {
                if(nlib_layer_get_neuron_count(((NLibNetwork*)self->networks->data)->out_layer) !=
                   nlib_layer_get_neuron_count(new_network->out_layer))
                {
                    if(error != NULL && *error == NULL)
                    {
                        *error = g_error_new(50, 51, "An error occurred while loading an NLibNetworkCommittee (%s): Incompatible networks.\n", path_to_file);
                    }
                    nlib_network_committee_free(self, true);
                    return NULL;
                }
            }

            if(next_net_is_combination_net)
            {
                //network will be used as combination network
                nlib_network_committee_set_combination_net(self, new_network);
                next_net_is_combination_net = false;
            }
            else
            {
                //append network
                self->networks = g_list_append(self->networks, new_network);
                PRIVATE_DATA(self)->net_paths = g_list_append(PRIVATE_DATA(self)->net_paths, g_steal_pointer(&temp));
            }
        }
    }

    return self;

    on_error_build:
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(50, 52, "An error occurred while loading an NLibNetworkCommittee (%s): Unexpected file structure.", path_to_file);
        }
        return NULL;
}

/** \brief  Saves all of the committee's members to the file the were loaded from.
 *
 *          Only the networks loaded with nlib_network_committee_load_from_file() will be saved.
 *          If the COMBINE-algorithm is used, the combination network will NOT be saved.
 *
 *  \param self     A pointer to the NLibNetworkCommittee.
 *  \param  error   A pointer to a NULL-initialized GError, or NULL.
 *  \return void
 */
void nlib_network_committee_save_networks(NLibNetworkCommittee *self, GError **error)
{
    //Save all networks
    uint_fast32_t network_num = g_list_length(self->networks);
    for(uint_fast32_t i = 0; i < network_num; i++)
    {
        NLibNetwork *net = (NLibNetwork*) g_list_nth_data(self->networks, i);
        char *path = (char*) g_list_nth_data(PRIVATE_DATA(self)->net_paths, i);
        if(path != NULL)
            nlib_network_save_to_file(net, path, error);
    }
}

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
void nlib_network_committee_sgd_validation(NLibNetworkCommittee *self, NLibDataset *training, double learning_rate, uint_fast32_t epochs, uint_fast32_t batch_size,
                                           NLibDataset *validation, bool validate_training)
{
    nlib_network_committee_set_batch_size(self, batch_size);
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        nlib_network_sgd_validation((NLibNetwork*) current_node->data, training, learning_rate, epochs, batch_size, validation, validate_training);
        current_node = current_node->next;
    }
}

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
                                                    uint_fast32_t epochs, uint_fast32_t batch_size, NLibDataset *validation,
                                                    bool validate_training, NLibNetworkCallbackFunc callback_func, void *user_data)
{
    nlib_network_committee_set_batch_size(self, batch_size);
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        nlib_network_sgd_validation_callback((NLibNetwork*) current_node->data, training, learning_rate, epochs, batch_size,
                                             validation, validate_training, callback_func, user_data);
        current_node = current_node->next;
    }
}

/** \brief  Uses stochastic gradient descent to train the committee's networks.
 *
 *          This is a comfort function. You can also train all the networks individually.
 *             It cannot be guaranteed that the members will get trained with the same training data in the same order, so learning speeds might differ.
 *
 * \param self              A pointer to the NLIbNetworkCommittee.
 * \param training          A pointer to an NLibDataset containing the training data.
 * \param learning_rate     Learning rate
 * \param epochs            Number of epochs
 * \param batch_size        Mini-batch size used for stochastic gradient descent.
 *  \return  void
 *
 */
void nlib_network_committee_sgd(NLibNetworkCommittee *self, NLibDataset *dataset, double learning_rate, uint_fast32_t epochs, uint_fast32_t batch_size)
{
    nlib_network_committee_set_batch_size(self, batch_size);
    GList *current_node = self->networks;
    while(current_node != NULL)
    {
        nlib_network_sgd((NLibNetwork*) current_node->data, dataset, learning_rate, epochs, batch_size);
        current_node = current_node->next;
    }
}

#undef PRIVATE_DATA
