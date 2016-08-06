#include "NLibNetwork.h"

/// private macro to access the network's private data
#define PRIVATE_DATA(ptr) ((NLibNetworkPrivate*) (ptr->private_data))

/** \brief  Enables training mode for all of the network's layers and allocates training resources.
 * 
 *  \param  self    Pointer to the NLibNetwork.
 *  \return void
 */
extern inline void nlib_network_init_training(NLibNetwork *self);

/** \brief  Ends training mode for all of the network's layers and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibNetwork.
 *  \return void
 */
extern inline void nlib_network_exit_training(NLibNetwork *self);

/** \brief  Sets the batch-propagation size for all of the network's layers.
 * 
 *          This function should not be called too often since it will resize nearly all of the layers' data.
 * 
 *  \param  self        Pointer to the NLibNetwork.
 *  \param  batch_size  Batch size (> 0). All subsequent calls to functions setting the input of the network 
 *                      will expect input vectors with batch_size * in_neuron_number. 
 *  \return void 
 */
extern inline void nlib_network_set_batch_size(NLibNetwork *self, uint_fast32_t batch_size);

/** \brief  Sets the momentum for all of the network's layers.
 * 
 *  \param  self        Pointer to the NLibNetwork.
 *  \param  momentum    Momentum  
 *  \return void 
 */
extern inline void nlib_network_set_momentum(NLibNetwork *self, double momentum);

/** \brief  Sets the regularization parameter for all of the network's layers.
 *  
 *  \param  self                    Pointer to the NLibNetwork.
 *  \param  regularization_param    The regularization parameter for the layers (the meaning is specific to the chosen regularization).
 *  \return void
 */
extern inline void nlib_network_set_regularization_param(NLibNetwork *self, double regularization_param);

/** \brief  Return whether the network in its current configuration supports training via backpropagation.
 *
 *  \param  self    pointer to the NLibNetwork
 *  \return         true if backpropagation is supported, false otherwise.
 */
extern inline bool nlib_network_can_backpropagate(NLibNetwork *self);

/** \brief  Returns whether the network is using CUDA to accelerate computations.
 *
 *  \param self     pointer to the NLibNetwork
 *  \return         true if CUDA is supported, false otherwise.
 */
extern inline bool nlib_network_get_use_cuda(NLibNetwork *self);

/** \brief  Returns the network's number of layers.
 *
 *  \param self pointer to the NLibNetwork
 *  \return     the network's number of layers as an uint_fast32_t
 */
extern inline uint_fast32_t nlib_network_get_layer_count(NLibNetwork *self);

/** \brief  Returns the network's name as a newly allocated string.
 *
 *  \param self     pointer to the NLibNetwork.
 *  \return         An internal string containing the network's name.
 */
extern inline const char *nlib_network_get_name(NLibNetwork *self);

/** \brief Sets the network's name.
 *
 *  \param self     pointer to the NLibNetwork.
 *  \param name     String containing the network's name. The string is copied internally, so it can be freed after setting the name.
 *  \return void
 */
extern inline void nlib_network_set_name(NLibNetwork *self, const char *name);

/** \brief  Sets the learning_rate for all of the network's layers.
 *  
 *  \param  self             Pointer to the NLibNetwork.
 *  \param  learning_rate    Learning rate
 *  \return void
 */
static inline void nlib_network_set_learning_rate(NLibNetwork *self, double learning_rate)
{
    NLibLayer *current_layer = self->in_layer->next_layer;
    while(current_layer != NULL)
    {
        nlib_layer_set_learning_rate(current_layer, learning_rate);
        current_layer = current_layer->next_layer;
    }
}

/** \brief Initializes a new NLibNetwork.
 *
 * \param name          Name of the network. Will be copied internally.
 * \param use_cuda      true, if CUDA shall be used. Only valid if compiled with USE_CUDNN defined.
 * \return              A newly allocated NLIbNetwork that should be freed with nlib_network_free() after usage.
 */
NLibNetwork *nlib_network_new(const char *name, bool use_cuda)
{
    NLibNetwork *self = g_new0(NLibNetwork, 1);
    self->private_data = g_new0(NLibNetworkPrivate, 1);
    PRIVATE_DATA(self)->use_cuda = use_cuda;
    PRIVATE_DATA(self)->batch_size = 1;

    if(name != NULL)
        nlib_network_set_name(self, name);
    else sprintf_alloc(&PRIVATE_DATA(self)->name, "New network");

    return self;
}

/** \brief Internal function. Creates a new NLibLayer with the help of a xml-node defining the layer.
 *
 * \param net           pointer to the NLibNetwork.
 * \param doc           a pointer to the already parsed xmlDoc
 * \param layer_node    a pointer to the xmlNode defining the layer
 * \param prev_layer    a pointer to the previous layer
 * \param error         a pointer to a GError initialized with NULL, or NULL
 * \return              a newly allocated NLibLayer on success, NULL otherwise
 */
static NLibLayer *nlib_network_xml_parse_layer(NLibNetwork *net, xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
{
    xmlChar *layer_type = xmlGetProp(layer_node, (const xmlChar*) "layer_type");
    NLibLayer *rt = NULL;

    if(layer_type != NULL)
    {
        //type of layer
        NLibLayerModuleXmlInitFunc constructor = nlib_module_loader_layer_get_xml_init_by_identifier((const char*) layer_type, PRIVATE_DATA(net)->use_cuda);
        if(constructor)
        {
            rt = constructor(doc, layer_node, prev_layer, error);
            if(rt == NULL)
            {
                if(error != NULL && *error == NULL)
                {
                    *error = g_error_new(30, ERR_NETWORK_XML_PARSE, "An error occurred while creating a layer of type %s\n", (const char*) layer_type);
                }
                xmlFree(layer_type);
                return NULL;
            }
        }
        else
        {
            if(error != NULL && *error == NULL)
            {
                *error = g_error_new(30, ERR_NETWORK_XML_PARSE, "Layer module %s unknown or not loaded.\n", (const char*) layer_type);
            }
            xmlFree(layer_type);
            return NULL;
        }
    }
    else
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_PARSE, "An error occured while parsing a network-definition-file: Undefined layer type.\n");
        }
        return NULL;
    }

    xmlFree(layer_type);
    return rt;
}

/** \brief Creates a new NLibNetwork defined by an xml-file.
 *
 * \param filename      path to the xml-file defining the network
 * \param use_cuda      true if CUDA shall be used
 * \param error         a pointer to a GError initialized with NULL, or NULL
 * \return              a pointer to a newly allocated NLibNetwork which should be freed with nlib_network_free() after usage, or NULL if an error occurred
 */
NLibNetwork *nlib_network_new_from_file(const char *filename, bool use_cuda, GError **error)
{
    if(filename == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_OPEN, "An error occurred while opening a network-definition-file (%s): Undefined path to file.\n", filename);
        }

        return NULL;
    }

    //open xml-file
    xmlDocPtr document = xmlParseFile(filename);
    xmlNodePtr curr;

    if(document == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_OPEN, "An error occurred while opening a network-definition-file (%s): The file could not be opened.\n", filename);
        }
        return NULL;
    }

    //get xml root element
    curr = xmlDocGetRootElement(document);
    if(curr == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_PARSE, "An error occurred while parsing a network-definition-file (%s): No matching root element found.\n", filename);
        }
        xmlFree(document);
        return NULL;
    }

    //assert that an NLibNetwork-definition is defined inside the xml-file
    if(xmlStrcmp(curr->name, (const xmlChar*) "NLibNetwork"))
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_PARSE, "An error occurred while parsing a network-definition-file (%s): Incompatible root element.\n", filename);
        }
        xmlFree(document);
        return NULL;
    }

    //initialize network
    NLibNetwork *self = NULL;
    xmlChar *name = xmlGetProp(curr, (const xmlChar*) "name");

    if(name != NULL)
        self = nlib_network_new((char*) name, use_cuda);
    xmlFree(name);

    if(self == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_PARSE, "An error occurred while parsing a network-definition-file (%s): Unnamed network.\n", filename);
        }
        xmlFree(document);
        return NULL;
    }

    //create layers 
    curr = curr->xmlChildrenNode;
    while(curr != NULL)
    {
        if(!xmlStrcmp(curr->name, (const xmlChar*) "layer"))
        {
            NLibLayer *new_layer = nlib_network_xml_parse_layer(self, document, curr, self->out_layer, error);
            if(new_layer != NULL)
                nlib_network_append_layer(self, new_layer);
            else
            {
                xmlFree(document);
                nlib_network_free(self);
                return NULL;
            }
        }

        curr = curr->next;
    }

    xmlFree(document);
    return self;
}

/** \brief Frees an NLibNetwork, including all layers the network holds a reference to.
 *
 * \param self      pointer to the NLibNetwork
 * \return void
 */
void nlib_network_free(NLibNetwork *self)
{
    g_return_if_fail(self != NULL);

    //free all layers
    if(self->in_layer != NULL)
    {
        NLibLayer *current_layer = self->in_layer->next_layer;
        if(current_layer == NULL)
            nlib_layer_free(self->in_layer);
        else
        {
            while(current_layer != NULL && current_layer != self->out_layer)
            {
                nlib_layer_free(current_layer->prev_layer);
                current_layer = current_layer->next_layer;
            }
            nlib_layer_free(current_layer);
        }
    }

    g_free(PRIVATE_DATA(self)->name);
    g_free(self->private_data);
    g_free(self);
}

/** \brief Appends a new NLibLayer to the network which will act as the output layer from then on.
 *
 * \param self      pointer to the NLibNetwork.
 * \param layer     pointer to the NLibLayer which shall get appended.
 * \return void
 */
void nlib_network_append_layer(NLibNetwork *self, NLibLayer *layer)
{
    if(self->out_layer)
    {
        nlib_layer_set_next_layer(self->out_layer, layer);
        self->out_layer = layer;
    }
    else
    {
        self->in_layer = layer;
        self->out_layer = layer;
    }
    PRIVATE_DATA(self)->layer_count++;
}

/** \brief Forward-propagates an input through the NLibNetwork.
 *
 * \param self      pointer to the NLibNetwork.
 * \param in_data   A pointer to the gsl_vector containing the input data. Dimensions should match the dimensions of the input layer.
 * \return void
 */
void nlib_network_feedforward(NLibNetwork *self, gsl_vector *in_data)
{
    //propagate the input through the network
    nlib_layer_set_activations(self->in_layer, in_data);
    NLibLayer *current_layer = self->in_layer->next_layer;
    while(current_layer != NULL)
    {
        nlib_layer_feedforward(current_layer);
        current_layer = current_layer->next_layer;
    }
}

/** \brief  Trains an NLibNetwork using gradient descent. The learning rate must already have been set and training must have been initialized.
 *
 *  \param self             Pointer to the NLibNetwork.
 *  \param dataset          Pointer to an NLibDataset containing the training data.
 *  \param indices          An array containing batch_size indices of the training data to use.
 *  \param batch_size       batch size
 *  \return void
 */
static void nlib_network_gradient_descent(NLibNetwork *self, NLibDataset *dataset, uint_fast32_t *indices, uint_fast32_t batch_size)
{
    //feedforward
    nlib_layer_input_training_batch(self->in_layer, indices);
    NLibLayer *current_layer = self->in_layer->next_layer;
    while(current_layer != NULL)
    {
        nlib_layer_feedforward(current_layer);
        current_layer = current_layer->next_layer;
    }

    current_layer = self->out_layer;
    while(current_layer != self->in_layer)
    {
        nlib_layer_backpropagate(current_layer, indices);
        current_layer = current_layer->prev_layer;
    }
}

/** \brief Uses stochastic gradient descent to train the network. 
 * 
 *          This will implicitly set the network's batch propagation size and switch to training mode.
 *          After training, the network will stay in training mode. If the memory for training resources is needed for something else, 
 *          training mode can be quit manually using nlib_network_exit_training().
 *
 * \param self              pointer to the NLibNetwork
 * \param dataset           pointer to the NLibDataset used for supervised learning
 * \param learning_rate     learning rate
 * \param epochs            number of epochs
 * \param batch_size        mini batch size used to approximate the gradient
 * \return void
 */
void nlib_network_sgd(NLibNetwork *self, NLibDataset *dataset, double learning_rate, uint_fast32_t epochs, uint_fast32_t batch_size)
{
    nlib_network_set_batch_size(self, batch_size);
    nlib_network_set_learning_rate(self, learning_rate);
    nlib_network_init_training(self);
    nlib_layer_upload_training_io_data(self->in_layer, dataset->input, nlib_dataset_get_element_number(dataset));
    nlib_layer_upload_training_io_data(self->out_layer, dataset->desired_output, nlib_dataset_get_element_number(dataset));
    
    uint_fast32_t *indices = g_new(uint_fast32_t, nlib_dataset_get_element_number(dataset));
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(dataset); i++)
        indices[i] = i;
    
    for(uint_fast32_t i = 0; i < epochs; i++)
    {
        //shuffle dataset
        shuffle_array(indices, nlib_dataset_get_element_number(dataset), sizeof(uint_fast32_t));

        //apply gradient descent to mini batches
        for(uint_fast32_t j = 0; j < nlib_dataset_get_element_number(dataset) - batch_size; j += batch_size)
            nlib_network_gradient_descent(self, dataset, &indices[j], batch_size);
    }
    g_free(indices);
}

/** \brief  Validates the classification accuracy of the network with a test dataset.
 *
 * \param self              a pointer to the NLibNetwork
 * \param validation_set    pointer to the NLibDataset containing the test data
 * \return                  classification accuracy of the network in range [0.0, 100.0]
 */
double nlib_network_validate(NLibNetwork *self, NLibDataset *validation_set)
{
    //TODO: handle uneven input numbers
    
    //Propagate inputs and compare with desired outputs
    uint_fast32_t correctly_classified = 0;
    gsl_vector *input = gsl_vector_alloc(nlib_layer_get_neuron_count(self->in_layer) * PRIVATE_DATA(self)->batch_size);
    gsl_vector_view curr_view; 
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(validation_set) - PRIVATE_DATA(self)->batch_size; i += PRIVATE_DATA(self)->batch_size)
    {
        for(uint_fast32_t j = 0; j < PRIVATE_DATA(self)->batch_size; j++)
        {
            curr_view = gsl_vector_subvector(input, j * nlib_layer_get_neuron_count(self->in_layer), nlib_layer_get_neuron_count(self->in_layer));
            gsl_vector_memcpy(&curr_view.vector, validation_set->input[i + j]);
        }
        nlib_network_feedforward(self, input);
        
        gsl_vector *out = nlib_layer_get_activations_uniform(self->out_layer);
        for(uint_fast32_t j = 0; j < PRIVATE_DATA(self)->batch_size; j++)
        {
            curr_view = gsl_vector_subvector(out, j * nlib_layer_get_neuron_count(self->out_layer), nlib_layer_get_neuron_count(self->out_layer));
            if(gsl_blas_idamax(validation_set->desired_output[i + j]) == gsl_blas_idamax(&curr_view.vector))
                correctly_classified++;
        }
        gsl_vector_free(out);
    }

    gsl_vector_free(input);
    //return accuracy in range [0.0, 100.0]
    return ((double) correctly_classified / nlib_dataset_get_element_number(validation_set)) * 100;
}

/** \brief  Uses stochastic gradient descent to train the network and validates test accuracy after every epoch (which then is output to stdout).
 * 
 *          This will implicitly set the network's batch propagation size and switch to training mode.
 *          After training, the network will stay in training mode. If the memory for training resources is needed for something else, 
 *          training mode can be quit manually using nlib_network_exit_training().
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
void nlib_network_sgd_validation(NLibNetwork *self, NLibDataset *training, double learning_rate, uint_fast32_t epochs, uint_fast32_t batch_size, 
                                 NLibDataset *validation, bool validate_training)
{
    nlib_network_set_batch_size(self, batch_size);
    nlib_network_set_learning_rate(self, learning_rate);
    nlib_network_init_training(self);
    nlib_layer_upload_training_io_data(self->in_layer, training->input, nlib_dataset_get_element_number(training));
    nlib_layer_upload_training_io_data(self->out_layer, training->desired_output, nlib_dataset_get_element_number(training));
    
    uint_fast32_t *indices = g_new(uint_fast32_t, nlib_dataset_get_element_number(training));
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(training); i++)
        indices[i] = i;
    
    for(uint_fast32_t i = 0; i < epochs; i++)
    {
        //shuffle dataset
        shuffle_array(indices, nlib_dataset_get_element_number(training), sizeof(uint_fast32_t));

        //apply gradient descent to mini batches
        for(uint_fast32_t j = 0; j < nlib_dataset_get_element_number(training) - batch_size; j += batch_size)
            nlib_network_gradient_descent(self, training, &indices[j], batch_size);
        
        //calculate accuracies and output them to stdout
        if(validate_training && validation != NULL)
        {
            double accuracy_validation = nlib_network_validate(self, validation);
            double accuracy_training = nlib_network_validate(self, training);
            printf("%f%% / %f%% were classified correctly on test-/training-dataset in epoch %u.\n", accuracy_validation, accuracy_training, i + 1);
        }
        else if(validation != NULL)
        {
            double accuracy_validation = nlib_network_validate(self, validation);
            printf("%f%% were classified correctly on test-dataset in epoch %u.\n", accuracy_validation, i + 1);
        }
    }
    g_free(indices);
}

/** \brief  Uses stochastic gradient descent to train the network and validates test accuracy after every epoch. 
 *          A callback function will be notified with the results.
 * 
 *          This will implicitly set the network's batch propagation size and switch to training mode.
 *          After training, the network will stay in training mode. If the memory for training resources is needed for something else, 
 *          training mode can be quit manually using nlib_network_exit_training().
 *
 * \param self                  pointer to the NLibNetwork
 * \param training              pointer to an NLibDataset used for training
 * \param learning_rate         learning rate
 * \param epochs                number of epochs
 * \param batch_size            mini batch size used to approximate the gradient
 * \param validation            pointer to an NLibDataset used for testing the accuracy
 * \param validate_training     true if accuracy should be tested on training dataset in addition to the test dataset
 * \param callback_func         Pointer to an NLibNetworkCallbackFunc which will be notified after each epoch. If the function returns 'true', 
 *                              training will go on, otherwise training is canceled.
 * \param user_data             pointer to user data which will be passed to the callback function
 * \return void
 */
void nlib_network_sgd_validation_callback(NLibNetwork *self, NLibDataset *training, double learning_rate, uint_fast32_t epochs, uint_fast32_t batch_size,
                                          NLibDataset *validation, bool validate_training, NLibNetworkCallbackFunc callback_func, void *user_data)
{
    nlib_network_set_batch_size(self, batch_size);
    nlib_network_set_learning_rate(self, learning_rate);
    nlib_network_init_training(self);
    nlib_layer_upload_training_io_data(self->in_layer, training->input, nlib_dataset_get_element_number(training));
    nlib_layer_upload_training_io_data(self->out_layer, training->desired_output, nlib_dataset_get_element_number(training));
    
    uint_fast32_t *indices = g_new(uint_fast32_t, nlib_dataset_get_element_number(training));
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(training); i++)
        indices[i] = i;
    
    for(uint_fast32_t i = 0; i < epochs; i++)
    {
        //shuffle dataset
        shuffle_array(indices, nlib_dataset_get_element_number(training), sizeof(uint_fast32_t));

        //apply gradient descent to mini batches
        for(uint_fast32_t j = 0; j < nlib_dataset_get_element_number(training) - batch_size; j += batch_size)
            nlib_network_gradient_descent(self, training, &indices[j], batch_size);
        
        //calculate accuracies
        double accuracy_validation = -1.0;
        double accuracy_training = -1.0;
        if(validation != NULL)
            accuracy_validation = nlib_network_validate(self, validation);
        if(validate_training)
            accuracy_training = nlib_network_validate(self, training);

        //notify callback function
        if(!callback_func(i + 1, accuracy_validation, accuracy_training, user_data))
            break;
    }
    g_free(indices);
}

/** \brief Returns the current classification of the NLibNetwork. This only works with batch_size set to 1.
 *
 * \param self      pointer to the NLibNetwork
 * \return          0-based classification which represents the index of the output neuron with the highest activation
 *
 */
uint_fast32_t nlib_network_get_classification(NLibNetwork *self)
{
    if(PRIVATE_DATA(self)->batch_size != 1)
    {
        char *err = NULL;
        sprintf_alloc(&err, "An error occurred in function nlib_network_get_classification():\n"
                            "Classification can only be acquired if batch_size is set to 1.\n");
        nlib_on_error(err);
        return 0;
    }
    
    gsl_vector *activations = nlib_layer_get_activations_uniform(self->out_layer);
    uint_fast32_t classification = gsl_blas_idamax(activations);
    gsl_vector_free(activations);
    return classification;
}

/** \brief Writes the metadata of an NLibNetwork to an xml-file.
 *
 * \param self          pointer to the NLibNetwork
 * \param filename      path to the xml-file which the network definition shall be written to
 * \param error         pointer to a GError initialized with NULL, or NULL
 * \return void
 *
 */
static void nlib_network_write_definition_file(NLibNetwork *self, const char *filename, GError **error)
{
    if(filename == NULL || self == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_XML_SAVE,
                                 "An error occurred while writing a network-definition-file (%s):\n"
                                 "Unknown file path or invalid network.\n", filename);
        }
        return;
    }

    //create document and xmlWriter
    xmlDocPtr doc = xmlNewDoc((const xmlChar*) "1.0");
    xmlTextWriterPtr writer = xmlNewTextWriterDoc(&doc, false);

    //begin NLibNetwork-element
    xmlTextWriterStartDocument(writer, "1.0", NULL, NULL);
    xmlTextWriterStartElement(writer, (const xmlChar*) "NLibNetwork");
    //write name
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "name", (const xmlChar*) PRIVATE_DATA(self)->name);

    //write layer-definitions
    NLibLayer *curr_layer = self->in_layer;
    while(curr_layer)
    {
        xmlTextWriterStartElement(writer, (const xmlChar*) "layer");
        nlib_layer_write_xml(curr_layer, writer);
        xmlTextWriterEndElement(writer);
        curr_layer = curr_layer->next_layer;
    }

    //end document and save to file
    xmlTextWriterEndElement(writer);
    xmlTextWriterEndDocument(writer);
    xmlSaveFormatFile(filename, doc, true);
    xmlFree(doc);
    xmlFree(writer);
}

/** \brief  Saves an NLibNetwork to a pair of xml- and net-files.
 *
 *  \param self             pointer to the NLibNetwork.
 *  \param filename         path to target files without a file ending, the appropriate file endings will be added automatically 
 *  \param error            pointer to a NULL-initialized GError, or NULL
 *  \return void
 */
void nlib_network_save_to_file(NLibNetwork *self, const char *filename, GError **error)
{
    if(filename == NULL || self == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_SAVE, "An error occurred while writing a network: Unknown file path or invalid network.\n");
        }
        return;
    }

    //generate file names for net- and xml-file
    g_autofree char *filename_def = g_new(char, strlen(filename) + 5);
    g_autofree char *filename_data = g_new(char, strlen(filename) + 5);
    strcpy(filename_def, filename);
    strcat(filename_def, ".xml");
    strcpy(filename_data, filename);
    strcat(filename_data, ".net");

    //write definition file
    nlib_network_write_definition_file(self, filename_def, error);

    //write weights/biases 
    FILE *file_data = fopen(filename_data, "wb");
    if(file_data == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_SAVE, "An error occurred while writing a network: File cannot be opened with write-access.\n");
        }
        return;
    }

    //ignore first layer since it has no trained parameters
    NLibLayer *curr_layer = self->in_layer->next_layer;
    while(curr_layer)
    {
        nlib_layer_write_binary_to_stream(curr_layer, file_data);
        curr_layer = curr_layer->next_layer;
    }

    fclose(file_data);
}

/** \brief  Creates an NLibNetwork from a pair of xml- and net-files.
 *
 *  \param filename     path to target files without a file ending, the appropriate file endings will be added automatically 
 *  \param use_cuda     true if the network shall use CUDA. Only used if compiled with USE_CUDNN.
 *  \param error        pointer to a NULL-initialized GError, or NULL
 *  \return             a newly created NLibNetwork which should be freed with nlib_network_free() after usage
 */
NLibNetwork *nlib_network_load_from_file(const char *filename, bool use_cuda, GError **error)
{
    if(filename == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_LOAD, "An error occurred while loading a network: Invalid file path parameter.\n");
        }
        return NULL;
    }

    //generate file names for net- and xml-file
    g_autofree char *filename_def = g_new(char, strlen(filename) + 5);
    g_autofree char *filename_data = g_new(char, strlen(filename) + 5);
    strcpy(filename_def, filename);
    strcat(filename_def, ".xml");
    strcpy(filename_data, filename);
    strcat(filename_data, ".net");

    //create network from definition-file
    NLibNetwork *self = nlib_network_new_from_file(filename_def, use_cuda, error);

    //read weights and biases
    FILE *file_data = fopen(filename_data, "rb");
    if(file_data == NULL)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(30, ERR_NETWORK_LOAD, "An error occurred while loading a network: File cannot be opened with read-access.\n");
        }
        return NULL;
    }

    //ignore first layer since it has no trained parameters
    NLibLayer *curr_layer = self->in_layer->next_layer;
    while(curr_layer)
    {
        nlib_layer_read_binary_from_stream(curr_layer, file_data);
        curr_layer = curr_layer->next_layer;
    }

    fclose(file_data);
    return self;
}

#undef PRIVATE_DATA
