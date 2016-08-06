#include "NLibLayer.h"

/** \brief  Frees the memory used by an NLibLayer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
extern inline void nlib_layer_free(NLibLayer *self);

/** \brief  Writes the layer's hyperparamaters to an xml-stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param writer   Pointer to the xmlWriter used for writing the xml-stream.
 *  \return void
 */
extern inline void nlib_layer_write_xml(NLibLayer *self, xmlTextWriterPtr writer);

/** \brief  Writes the layer's weights and biases to a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the FILE-stream.
 *  \return void
 */
extern inline void nlib_layer_write_binary_to_stream(NLibLayer *self, FILE *stream);

/** \brief  Reads the layer's weights and biases from a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
extern inline void nlib_layer_read_binary_from_stream(NLibLayer *self, FILE *stream);

/** \brief  Calculates the layer's activations.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
extern inline void nlib_layer_feedforward(NLibLayer *self);

/** \brief  Sets the layer's activations. Currently only supported for FullyConnected layers.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \param activations  gsl_vector containing the activations.
 *  \return void
 */
extern inline void nlib_layer_set_activations(NLibLayer *self, gsl_vector *activations);

/** \brief  Returns the layer's activations as a newly allocated gsl_vector. 
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         Newly allocated vector conatining the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
__attribute_warn_unused_result__
extern inline gsl_vector *nlib_layer_get_activations_uniform(NLibLayer *self);

/** \brief Backpropagates the error through the layer and calculates the gradients with respect to the layer's weights and biases.
 *
 *  \param self             Pointer to the NLibLayer.
 *  \param desired_out_idx  Array containg mini_batch_size indices of the previously uploaded training data.
 *  \return void
 */
extern inline void nlib_layer_backpropagate(NLibLayer *self, uint_fast32_t *desired_out_idx);

/** \brief  Generates a string that describes the layer and is human-readable.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Human-readable string describing the layer. Should be freed with g_free() after usage.
 */
__attribute_warn_unused_result__
extern inline char *nlib_layer_get_descriptive_string(NLibLayer *self);

/** \brief Sets the layer's reference to its next layer. Automatically updates the layer's position in the network.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param next     Pointer to the layer's new next layer.
 *  \return void
 */
extern inline void nlib_layer_set_next_layer(NLibLayer *self, NLibLayer *next);

/** \brief Sets he layer's reference to its previous layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param prev     Pointer to the layer's new previous layer.
 *  \return void
 */
extern inline void nlib_layer_set_prev_layer(NLibLayer *self, NLibLayer *prev);

/** \brief  Returns the layer's total number of neurons.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     The layer's number of neurons as an unsigned int.
 */
extern inline uint_fast32_t nlib_layer_get_neuron_count(NLibLayer *self);

/** \brief  Returns the number of the layer's sublayers/feature maps/name it.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     Number of the layer's feature maps as an unsigned int.
 */
extern inline uint_fast32_t nlib_layer_get_sublayer_count(NLibLayer *self);

/** \brief  Returns the type of the layer.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     The layer's type (NLIB_LAYER_FC, NLIB_LAYER_CONV_CU, etc)
 */
extern inline uint_fast32_t nlib_layer_get_type(NLibLayer *self);

/** \brief  Returns the layer's position in the neural network.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     The layer's position in the network (either NLIB_LAYER_POS_IN, _POS_OUT or _POS_HIDDEN)
 */
extern inline NLibLayerPosition nlib_layer_get_position(NLibLayer *self);

/** \brief  Returns whether the layers is using CUDA to accelerate its computations.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     true if the layer uses CUDA, false otherwise.
 */
extern inline bool nlib_layer_get_uses_cuda(NLibLayer *self);

/** \brief  Returns the layer's name.
 *
 *  \param self Pointer to the NLibLayer.
 *  \return     An internal string containing the layer's name.
 */
__attribute_warn_unused_result__
extern inline const char *nlib_layer_get_name(NLibLayer *self);

/** \brief  Returns whether the layer supports training via backpropagation.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported, false otherwise.
 */
extern inline bool nlib_layer_can_backpropagate(NLibLayer *self);

/** \brief  Function that will be called if an error occurs in the layer. Calls the default NLib-Error-Handler.
 *
 *  \param message  String that describes the error having been allocated with g_malloc(). Will be automatically freed with g_free() by the error handler.
 *  \return void
 */
extern inline void on_nlib_layer_error(char *message);

/** \brief  Function that will be called if a potential error (warning) occurs in the layer. Calls the default NLib-Error-Handler. Warnings can get suppressed.
 *
 *  \param message  String that describes the error having been allocated with g_malloc(). Will be automatically freed with g_free() by the error handler.
 *  \return void
 */
extern inline void on_nlib_layer_warn(char *message);

/** \brief  Function that will be called if a critical error occurs in the layer. Calls the default NLib-Error-Handler an then terminates the process.
 *
 *  \param message  String that describes the error having been allocated with g_malloc(). Will be automatically freed with g_free() by the error handler.
 *  \return void
 */
extern inline void on_nlib_layer_critical(char *message);

/** \brief  Prepares the layer for training and allocates needed resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
extern inline void nlib_layer_init_training(NLibLayer *self);
    
/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
extern inline void nlib_layer_exit_training(NLibLayer *self);

/** \brief  Returns whether the layer currently is in training mode.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if training is enabled, false otherwise.
 */
extern inline bool nlib_layer_is_in_training_mode(NLibLayer *self);

/** \brief  Sets the batch-propagation size.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  Size of every batch.
 *  \return void
 */
extern inline void nlib_layer_set_batch_size(NLibLayer *self, uint_fast32_t batch_size);

/** \brief  Sets the number of training elements the layer will be trained with during the next training process.
 * 
 *          Normally, this function does not have to be called manually since it is automatically invoked by upload_training_io_data() 
 *          and propagated further to all linked layers. 
 *          This information is needed for L2-regularization.
 *  \param  self            Pointer to the NLibLayer.
 *  \param  training_size   Number of training elements.
 *  \return void
 */
extern inline void nlib_layer_set_training_size(NLibLayer *self, uint_fast32_t training_size);

/** \brief  Sets the layer's learning rate.
 *  
 *  \param  self            Pointer to the NLibLayer.
 *  \param  learning_rate   Learning rate for training.
 *  \return void
 */
extern inline void nlib_layer_set_learning_rate(NLibLayer *self, double learning_rate);

/** \brief  Sets the layer's momentum.
 *  
 *  \param  self            Pointer to the NLibLayer.
 *  \param  momentum        Momentum for training.
 *  \return void
 */
extern inline void nlib_layer_set_momentum(NLibLayer *self, double momentum);

/** \brief  Sets the layer's regularization parameter.
 *  
 *  \param  self                    Pointer to the NLibLayer.
 *  \param  regularization_param    The regularization parameter for the layer (the meaning is specific to the chosen regularization).
 *  \return void
 */
extern inline void nlib_layer_set_regularization_param(NLibLayer *self, double regularization_param);

/** \brief  Uploads an array of vectors used for training input or desired output to the layer.
 * 
 *          Can only be used on input/output layers. 
 *          When used on input layers, this will automatically set the training_size of all linked layers to n.
 *  \param  self    Pointer to the NLibLayer which has to be an input layer or an output layer.
 *  \param  data    An array of vectors with n elements.
 *  \param  n       Number of elements.
 *  \return void
 */
extern inline void nlib_layer_upload_training_io_data(NLibLayer *self, gsl_vector **data, uint_fast32_t n);

/** \brief  Inputs a previously uploaded training batch. Can only be used on input layers. 
 *  
 *  \param self     Pointer to the NLibLayer.
 *  \param indices  An array of at least mini_batch_size elements containing the indices of the datasets making up the batch.
 *  \return void
 */
extern inline void nlib_layer_input_training_batch(NLibLayer *self, uint_fast32_t *indices);

/** \brief  Returns a newly allocated instance of the abstract NLibLayer-class.
 *
 *  \return A newly allocated NLibLayer that can be morphed into a concrete implementation.
 */
NLibLayer *nlib_layer_init()
{
    NLibLayer *self = g_new0(NLibLayer, 1);
    self->private_data = g_new0(NLibLayerPrivate, 1);

    return self;
}
