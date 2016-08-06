/**
 *  \brief  Subclass of an NLibLayer. Implements a FullyConnected layer on the GPU.
 *  \file   NLibLayerFCCu.c
 *  \author Lennard Gaeher
 *  \date   23/04/2016
 *
 *  The layer is compatible with FullyConnected-, Convolutional- and Pooling-layers in both directions,
 *  but must not be used together with layers not using CUDA.
 */

#include "NLibModuleLoader.h"
#include "NLibLayer.h"

#ifdef USE_CUDNN
#include <cudnn.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifdef __cplusplus
extern "C" {
#endif 

/**
 *  \brief Data structure containing the specific data of a FullyConnected CUDA layer.
 */
typedef struct _NLibLayerFCCuSub
{
    cudnnHandle_t cudnn_handle;         ///< cuDNN-handle
    cublasHandle_t cublas_handle;       ///< cuBLAS-handle
    DATA_TYPE *weights_device;          ///< pointer to weight matrix in device memory
    DATA_TYPE *biases_device;           ///< pointer to bias vector in device memory

    cudnnTensorDescriptor_t tensor_desc_dst;    ///< cuDNN-tensor descriptor for the layer's output
    cudnnActivationDescriptor_t actv_desc;      ///< cuDNN-activation descriptor

    DATA_TYPE *activations_device;          ///< pointer to activation vector in device memory
    DATA_TYPE *activations_host;            ///< pointer to activation vector in host memory
    DATA_TYPE *weighted_sums_device;        ///< pointer to weighted sums vector in device memory

    //backpropagation
    DATA_TYPE *error_device;                ///< pointer to the backpropagated error vector in device memory
    DATA_TYPE *gradient_weights_device;     ///< pointer to the weight gradient matrix in device memory
    DATA_TYPE *gradient_biases_device;      ///< pointer to the bias gradient vector in device memory
    DATA_TYPE *derivative_activations_device;   ///< pointer to the backpropagted vector containing the partial derivative with respect to the input activations

    DATA_TYPE *io_vectors_device;           ///< If the layer is used as an input/output layer, this array will contain input/desired output vectors sequentially
    uint_fast32_t io_vector_num;             ///< The number of currently used training samples
    
    uint_fast32_t activation_id;
    NLibActivationModuleFuncCuda activation_func;
    NLibActivationModuleDerivativeCuda activation_derivative;
    bool override_activation_func;
    bool uses_softmax;
    
    uint_fast32_t cost_id;
    NLibCostModuleOutputErrorCuda output_error_func;

    uint_fast32_t width;     ///< width of each feature map
    uint_fast32_t height;    ///< height of each feature map
    NLibRegularizationMethod regularization_method; ///< regularization method
} NLibLayerFCCuSub;

/// Private macro to access the layer's specific private data
#define NLIB_LAYER_DATA(ptr) ((NLibLayerFCCuSub*)(ptr->child_class))

/// Private macro to access the layer's common private data
#define PRIVATE_DATA(ptr) ((NLibLayerPrivate*)(ptr->private_data))

/// macro to handle an error while executing a cuDNN-operation
#define check_cudnn_error(status)                                                               \
{                                                                                               \
    if(status != CUDNN_STATUS_SUCCESS)                                                          \
    {                                                                                           \
        char *err = NULL;                                                                       \
        sprintf_alloc(&err, "An error occurred while executing a cuDNN-operation: %s\n",        \
                cudnnGetErrorString(status));                                                   \
        on_nlib_layer_error(err);                                                               \
    }                                                                                           \
}

/// macro to handle an error while executing a CUDA-operation
#define check_cuda_error(status)                                                                \
{                                                                                               \
    if(status != 0)                                                                             \
    {                                                                                           \
        char *err = NULL;                                                                       \
        sprintf_alloc(&err, "An error occurred while executing a CUDA-operation: %s\n",         \
                cudaGetErrorString(status));                                                    \
        on_nlib_layer_error(err);                                                               \
    }                                                                                           \
}

/// macro to handle an error while executing a cuBLAS-operation
#define check_cublas_error(status)                                                                  \
{                                                                                                   \
    if(status != CUBLAS_STATUS_SUCCESS)                                                             \
    {                                                                                               \
        char *err = NULL;                                                                           \
        sprintf_alloc(&err, "An error occurred while executing a cuBLAS-operation: %d\n", status);  \
        on_nlib_layer_error(err);                                                                   \
    }                                                                                               \
}

/** \brief  Copies the weight matrix and bias vector into device memory.
 *
 *  \param self                 Pointer to the NLibLayer.
 *  \param weights_host         Pointer to the weight matrix in host memory.
 *  \param biases_host          Pointer to the bias vector in host memory.
 *  \return void
 */
static void nlib_layer_fc_cu_copy_to_device(NLibLayer *self, DATA_TYPE *weights_host, DATA_TYPE *biases_host)
{
    //calculate memory size
    uint_fast32_t mem_weights = nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer);
    uint_fast32_t mem_biases = nlib_layer_get_neuron_count(self);

    //copy weights and biases to device
    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->weights_device, weights_host, mem_weights * sizeof(DATA_TYPE), cudaMemcpyHostToDevice));
    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->biases_device, biases_host, mem_biases * sizeof(DATA_TYPE), cudaMemcpyHostToDevice));
}

/** \brief  Copies the weight matrix and bias vector from device memory into host memory.
 *
 *  \param self             Pointer to the NLibLayer.
 *  \param weights_host     Pointer to target host memory for the weight matrix. The memory must already have been allocated.
 *  \param biases_host      Pointer to target host memory for the bias vector. The memory must already have been allocated.
 *  \return void
 */
static void nlib_layer_fc_cu_copy_from_device(NLibLayer *self, DATA_TYPE *weights_host, DATA_TYPE *biases_host)
{
    //calculate memory size
    uint_fast32_t mem_weights = nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer);
    uint_fast32_t mem_biases = nlib_layer_get_neuron_count(self);

    //copy weights and biases to host
    check_cuda_error(cudaMemcpy(weights_host, NLIB_LAYER_DATA(self)->weights_device, mem_weights * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));
    check_cuda_error(cudaMemcpy(biases_host, NLIB_LAYER_DATA(self)->biases_device, mem_biases * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));
}

/*
 *************************************Setter*************************************
 */
/** \brief  Sets the layer's activations. Should only be used for input layers.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param in       Pointer to the activation vector.
 *  \return void
 */
static void nlib_layer_fc_cu_set_activations(NLibLayer *self, gsl_vector *v)
{
    //Ensure that vector sizes match
    if(nlib_layer_get_neuron_count(self) * PRIVATE_DATA(self)->mini_batch_size != v->size)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Different vector sizes of activation vector (layer %s).\n",
                      PRIVATE_DATA(self)->name);
        on_nlib_layer_critical(err);
        return;
    }

    //Copy activations to device
    for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self); i++)
        NLIB_LAYER_DATA(self)->activations_host[i] = gsl_vector_get(v, i);

    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->activations_device, NLIB_LAYER_DATA(self)->activations_host,
                                PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self) * sizeof(DATA_TYPE), 
                                cudaMemcpyHostToDevice));
}

/** \brief  Uploads an array of vectors used for training input or desired output to the layer.
 * 
 *          Can only be used on input/output layers.
 *  \param  self    Pointer to the NLibLayer which has to be an input layer or an output layer.
 *  \param  data    An array of vectors with n elements. The vectors will be copied internally.
 *  \param  n       Number of elements.
 *  \return void
 */
static void nlib_layer_fc_cu_upload_training_io_data(NLibLayer *self, gsl_vector **data, uint_fast32_t n)
{
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_HIDDEN)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: Training data can only be uploaded to input/output layers (layer %s).\n",
                      PRIVATE_DATA(self)->name);
        on_nlib_layer_critical(err);
        return;
    }
    
    if(NLIB_LAYER_DATA(self)->io_vector_num > 0)
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->io_vectors_device));
    
    bool adapt_out_size = false;
    if(data[0]->size != nlib_layer_get_neuron_count(self) && nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        char *warn = NULL;
        sprintf_alloc(&warn, "Warning: Incorrect desired output vector size (layer %s).",
                      PRIVATE_DATA(self)->name);
        on_nlib_layer_warn(warn);
        adapt_out_size = true;
        
    }
    
    DATA_TYPE *data_host = g_new0(DATA_TYPE, n * nlib_layer_get_neuron_count(self)); 
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->io_vectors_device, n * nlib_layer_get_neuron_count(self) * sizeof(DATA_TYPE)));
    NLIB_LAYER_DATA(self)->io_vector_num = n;
    
    for(uint_fast32_t i = 0; i < n; i++)
    {
        for(uint_fast32_t j = 0; j < nlib_layer_get_neuron_count(self) && j < data[i]->size; j++)
            data_host[i * nlib_layer_get_neuron_count(self) + j] = gsl_vector_get(data[i], j);
    }
    
    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->io_vectors_device, data_host, 
                                n * nlib_layer_get_neuron_count(self) * sizeof(DATA_TYPE), cudaMemcpyHostToDevice));
    g_free(data_host);
}

/** \brief  Inputs a previously uploaded training batch. Can only be used on input layers. 
 *  
 *  \param self     Pointer to the NLibLayer.
 *  \param indices  An array of at least mini_batch_size elements containing the indices of the datasets making up the batch.
 *  \return void
 */
static void nlib_layer_fc_cu_input_training_batch(NLibLayer *self, uint_fast32_t *indices)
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
        DATA_TYPE *curr_in = NLIB_LAYER_DATA(self)->io_vectors_device + indices[i] * nlib_layer_get_neuron_count(self);
        DATA_TYPE *curr_out = NLIB_LAYER_DATA(self)->activations_device + i * nlib_layer_get_neuron_count(self);
        check_cuda_error(cudaMemcpy(curr_out, curr_in, nlib_layer_get_neuron_count(self) * sizeof(DATA_TYPE), cudaMemcpyDeviceToDevice));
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
static bool nlib_layer_fc_cu_can_backpropagate(NLibLayer *self)
{
    return true;
}

/** \brief  Returns an internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 */
static DATA_TYPE *nlib_layer_fc_cu_get_derivative_activations(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    return NLIB_LAYER_DATA(self)->derivative_activations_device;
}

/** \brief  Writes the layer's dimensions to the pointers passed as parameters.
 * 
 *  \param self     Pointer to the NLibLayer.
 *  \param c        Pointer to uint_fast32_t to which the number of feature maps will be written.
 *  \param h        Pointer to uint_fast32_t to which the height of each feature map in 2D-space will be written.
 *  \param w        Pointer to uint_fast32_t to which the width of each feature map in 2D-space will be written.
 *  \return void
 */
static void nlib_layer_fc_cu_get_tensor_params(NLibLayer *self, uint_fast32_t *c, uint_fast32_t *h, uint_fast32_t *w)
{
    *c = nlib_layer_get_sublayer_count(self);
    *h = NLIB_LAYER_DATA(self)->height;
    *w = NLIB_LAYER_DATA(self)->width;
}

/** \brief  Returns an internal pointer to the activation vector.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Internal pointer to the activation vector.
 */
static DATA_TYPE *nlib_layer_fc_cu_get_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->activations_device;
}

/** \brief  Returns a newly allocated gsl_vector containing the activations.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Newly allocated gsl_vector containing the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
static gsl_vector *nlib_layer_fc_cu_get_activations_uniform(NLibLayer *self)
{
    //Copy activations to host memory
    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->activations_host,
                                NLIB_LAYER_DATA(self)->activations_device,
                                PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self) * sizeof(DATA_TYPE), 
                                cudaMemcpyDeviceToHost));

    gsl_vector *rt = gsl_vector_calloc(PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self));
    for(int i = 0; i < PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self); i++)
    {
        gsl_vector_set(rt, i, (double) NLIB_LAYER_DATA(self)->activations_host[i]);
    }

    return rt;
}

/*
 *************************************Berechnende Funktionen*************************************
 */

/** \brief  Internal function that propagates the error backwards or calculates the output error
 *          if the layer at hand is the output layer.
 *
 *  \param self             Pointer to the NLibLayer.
 *  \param desired_output   Vector containing the desired output if the layer is the output layer, else NULL is valid, too.
 *  \return void
 */
static void nlib_layer_fc_cu_calculate_error(NLibLayer *self, DATA_TYPE *desired_output)
{
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        //self is output layer
        if(!NLIB_LAYER_DATA(self)->cost_id)
        {
            //TODO: throw error
            return;
        }
        NLIB_LAYER_DATA(self)->output_error_func(NLIB_LAYER_DATA(self)->cublas_handle, NLIB_LAYER_DATA(self)->activations_device, desired_output, 
                                                 NLIB_LAYER_DATA(self)->weighted_sums_device, NLIB_LAYER_DATA(self)->error_device,
                                                 NLIB_LAYER_DATA(self)->activation_derivative, PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
    }
    else if(nlib_layer_get_position(self) == NLIB_LAYER_POS_HIDDEN)
    {
        //self is a hidden layer
        if(NLIB_LAYER_DATA(self)->override_activation_func)
        {
            DATA_TYPE alpha = 1.0;
            DATA_TYPE beta = 0.0;

            //Propagate error backwards through the layer
            check_cudnn_error(cudnnActivationBackward(NLIB_LAYER_DATA(self)->cudnn_handle, NLIB_LAYER_DATA(self)->actv_desc, &alpha,
                                                      NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->activations_device,
                                                      NLIB_LAYER_DATA(self)->tensor_desc_dst, self->next_layer->get_derivative_activations(self->next_layer),
                                                      NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->weighted_sums_device,
                                                      &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->error_device));
        }
        else
        {
            NLIB_LAYER_DATA(self)->activation_derivative(NLIB_LAYER_DATA(self)->cublas_handle, NLIB_LAYER_DATA(self)->weighted_sums_device, 
                                                         NLIB_LAYER_DATA(self)->activations_device, NLIB_LAYER_DATA(self)->error_device, 
                                                         PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
            
            vector_hadamard_product_cuda(NLIB_LAYER_DATA(self)->error_device, (DATA_TYPE*) self->next_layer->get_derivative_activations(self->next_layer), 
                                         NLIB_LAYER_DATA(self)->error_device, PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self));
        }
    }
}

/** \brief  Applies the gradients calculated via backpropagation to weights and biases.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_cu_apply_gradients(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    DATA_TYPE alpha = -PRIVATE_DATA(self)->learning_rate / PRIVATE_DATA(self)->mini_batch_size;

    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
    {
        //If L2 regularization is used: scale the weight matrix
        DATA_TYPE weight_scale = (1 - PRIVATE_DATA(self)->learning_rate * PRIVATE_DATA(self)->regularization_param /
                                  PRIVATE_DATA(self)->training_size);
        check_cublas_error(CUBLAS_FUNC(scal)(NLIB_LAYER_DATA(self)->cublas_handle,
                                             nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer),
                                             &weight_scale,
                                             NLIB_LAYER_DATA(self)->weights_device, 1));
    }

    //Apply weight gradient 
    check_cublas_error(CUBLAS_FUNC(axpy)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer),
                                         &alpha,
                                         NLIB_LAYER_DATA(self)->gradient_weights_device, 1,
                                         NLIB_LAYER_DATA(self)->weights_device, 1));
    //Apply bias gradient 
    check_cublas_error(CUBLAS_FUNC(axpy)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         nlib_layer_get_neuron_count(self), &alpha,
                                         NLIB_LAYER_DATA(self)->gradient_biases_device, 1,
                                         NLIB_LAYER_DATA(self)->biases_device, 1));

    //Scale 'old' gradients by momentum
    DATA_TYPE momentum = PRIVATE_DATA(self)->momentum;
    check_cublas_error(CUBLAS_FUNC(scal)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer),
                                         &momentum,
                                         NLIB_LAYER_DATA(self)->gradient_weights_device, 1));
    check_cublas_error(CUBLAS_FUNC(scal)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         nlib_layer_get_neuron_count(self), &momentum,
                                         NLIB_LAYER_DATA(self)->gradient_biases_device, 1));
}

/** \brief  Propagates the error backwards through the layer and updates its gradients.
 *
 *          The calculated gradients have to be applied with _apply_gradients(), later.
 *
 *  \param  self        Pointer to the NLibLayer.
 *  \param  indices     Array containg mini_batch_size indices of the previously uploaded training data. Can be NULL on non-output layers.
 *  \return void
 */
static void nlib_layer_fc_cu_backpropagate(NLibLayer *self, uint_fast32_t *indices)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    //Build up desired_output vector
    DATA_TYPE *batch_output = NULL;
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        check_cuda_error(cudaMalloc((void**) &batch_output, nlib_layer_get_neuron_count(self) * PRIVATE_DATA(self)->mini_batch_size * sizeof(DATA_TYPE)));
        for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
        {
            DATA_TYPE *curr_in = NLIB_LAYER_DATA(self)->io_vectors_device + indices[i] * nlib_layer_get_neuron_count(self);
            DATA_TYPE *curr_out = batch_output + i * nlib_layer_get_neuron_count(self);
            check_cuda_error(cudaMemcpy(curr_out, curr_in, nlib_layer_get_neuron_count(self) * sizeof(DATA_TYPE), cudaMemcpyDeviceToDevice));
        }
    }
    nlib_layer_fc_cu_calculate_error(self, batch_output);

    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta = 1.0;
    DATA_TYPE *prev_activations = (DATA_TYPE*) self->prev_layer->get_activations(self->prev_layer);
    uint_fast32_t prev_neuron_num = nlib_layer_get_neuron_count(self->prev_layer);
    uint_fast32_t neuron_num = nlib_layer_get_neuron_count(self);
    
    for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
    {
        //update gradients for every element of the batch 
        //Calculate the bias gradient
        DATA_TYPE *curr_error = NLIB_LAYER_DATA(self)->error_device + i * neuron_num;
        check_cublas_error(CUBLAS_FUNC(axpy)(NLIB_LAYER_DATA(self)->cublas_handle,
                                             neuron_num, &alpha, curr_error, 1,
                                             NLIB_LAYER_DATA(self)->gradient_biases_device, 1));
        
        //weights
        check_cublas_error(CUBLAS_FUNC(gemm)(NLIB_LAYER_DATA(self)->cublas_handle,
                                             CUBLAS_OP_N, CUBLAS_OP_T, prev_neuron_num, neuron_num, 1, &alpha,
                                             prev_activations + i * prev_neuron_num, prev_neuron_num, 
                                             curr_error, neuron_num, &beta, 
                                             NLIB_LAYER_DATA(self)->gradient_weights_device, prev_neuron_num));
        
        //Calculate derivative activations if there are other hidden layers before the current layer
        if(nlib_layer_get_position(self->prev_layer) == NLIB_LAYER_POS_HIDDEN)
        {
            //Calculate derivative activations if there are other hidden layers before the current layer
            beta = 0.0;
            check_cublas_error(CUBLAS_FUNC(gemm)(NLIB_LAYER_DATA(self)->cublas_handle,
                                                 CUBLAS_OP_N, CUBLAS_OP_N, prev_neuron_num, 1, neuron_num, &alpha,
                                                 NLIB_LAYER_DATA(self)->weights_device, prev_neuron_num, curr_error, neuron_num, &beta,
                                                 NLIB_LAYER_DATA(self)->derivative_activations_device + i * prev_neuron_num, prev_neuron_num));
        }
    }
    
    nlib_layer_fc_cu_apply_gradients(self);
    if(batch_output != NULL)
        check_cuda_error(cudaFree(batch_output));
}

/** \brief  Internal function that calculates the layer's weighted sums.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_cu_calculate_weighted_sums(NLibLayer *self)
{
    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta = 1.0;
    DATA_TYPE *prev_activations = (DATA_TYPE*) self->prev_layer->get_activations(self->prev_layer);
    uint_fast32_t prev_neuron_num = nlib_layer_get_neuron_count(self->prev_layer);
    uint_fast32_t neuron_num = nlib_layer_get_neuron_count(self);
    
    if(PRIVATE_DATA(self)->mini_batch_size == 1)
    {
        //Initialize vector with biases
        check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->weighted_sums_device, NLIB_LAYER_DATA(self)->biases_device,
                                    neuron_num * sizeof(DATA_TYPE), cudaMemcpyDeviceToDevice));

        //Multiply weight matrix with incoming activations and add that to the biases
        check_cublas_error(CUBLAS_FUNC(gemv)(NLIB_LAYER_DATA(self)->cublas_handle,
                                             CUBLAS_OP_T, prev_neuron_num, neuron_num, &alpha, NLIB_LAYER_DATA(self)->weights_device,
                                             prev_neuron_num, prev_activations, 1, &beta, NLIB_LAYER_DATA(self)->weighted_sums_device, 1));
    }
    else
    {
        for(uint_fast32_t i = 0; i < PRIVATE_DATA(self)->mini_batch_size; i++)
        {
            //for every input in the mini-batch: calculate weighted sums
            DATA_TYPE *curr_out = NLIB_LAYER_DATA(self)->weighted_sums_device + i * neuron_num;
            
            check_cuda_error(cudaMemcpy(curr_out, NLIB_LAYER_DATA(self)->biases_device, neuron_num * sizeof(DATA_TYPE), cudaMemcpyDeviceToDevice));
            check_cublas_error(CUBLAS_FUNC(gemv)(NLIB_LAYER_DATA(self)->cublas_handle,
                                                 CUBLAS_OP_T, prev_neuron_num, neuron_num, &alpha, NLIB_LAYER_DATA(self)->weights_device,
                                                 prev_neuron_num, prev_activations + i * prev_neuron_num, 1, &beta, curr_out, 1));
        }
    }
}

/** \brief  Calculate the layer's activations.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_cu_feedforward(NLibLayer *self)
{
    //Calculate weighted sums
    nlib_layer_fc_cu_calculate_weighted_sums(self);

    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta  = 0.0;

    //Apply activation function
    if(NLIB_LAYER_DATA(self)->uses_softmax && NLIB_LAYER_DATA(self)->override_activation_func)
    {
        //Softmax
        check_cudnn_error(cudnnSoftmaxForward(NLIB_LAYER_DATA(self)->cudnn_handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL,
                                              &alpha, NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->weighted_sums_device,
                                              &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->activations_device));
    }
    else if(NLIB_LAYER_DATA(self)->override_activation_func)
    {
        //activation function is defined by the activation descriptor 
        check_cudnn_error(cudnnActivationForward(NLIB_LAYER_DATA(self)->cudnn_handle, NLIB_LAYER_DATA(self)->actv_desc,
                                                 &alpha, NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->weighted_sums_device,
                                                 &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->activations_device));
    }
    else
    {
        NLIB_LAYER_DATA(self)->activation_func(NLIB_LAYER_DATA(self)->cublas_handle, NLIB_LAYER_DATA(self)->weighted_sums_device, 
                                               NLIB_LAYER_DATA(self)->activations_device, PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
    }
}

/*
 *************************************I/O*************************************
 */

/** \brief Generates a human-readable string describing the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         A newly allocated string that should be freed with g_free() after usage.
 */
static char *nlib_layer_fc_cu_get_descriptive_string(NLibLayer *self)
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
static void nlib_layer_fc_cu_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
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
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "layer_type", (const xmlChar*) "FullyConnected");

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

    //regularization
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
static void nlib_layer_fc_cu_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    if(self->prev_layer != NULL)
    {
        //calculate memory size
        uint_fast32_t mem_weights = nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer);
        uint_fast32_t mem_biases = nlib_layer_get_neuron_count(self);

        //copy to host memory
        DATA_TYPE *weights_host = g_new0(DATA_TYPE, mem_weights);
        DATA_TYPE *biases_host = g_new0(DATA_TYPE, mem_biases);
        nlib_layer_fc_cu_copy_from_device(self, weights_host, biases_host);

        //convert datatype to double
        double *weights_host_d = g_new0(double, mem_weights);
        double *biases_host_d = g_new0(double, mem_biases);
        for(uint_fast32_t i = 0; i < mem_weights; i++)
            weights_host_d[i] = (double) weights_host[i];
        for(uint_fast32_t i = 0; i < mem_biases; i++)
            biases_host_d[i] = (double) biases_host[i];

        //write weights
        if(!fwrite(weights_host_d, mem_weights, sizeof(double), stream))
        {
            char *err = NULL;
            sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
            on_nlib_layer_error(err);
        }

        //write biases
        if(!fwrite(biases_host_d, mem_biases, sizeof(double), stream))
        {
            char *err = NULL;
            sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
            on_nlib_layer_error(err);
        }

        g_free(weights_host);
        g_free(biases_host);
        g_free(weights_host_d);
        g_free(biases_host_d);
    }
}

/** \brief  Reads the layer's weights and biases from a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
static void nlib_layer_fc_cu_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    if(self->prev_layer != NULL)
    {
        //calculate memory size
        uint_fast32_t mem_weights = nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer);
        uint_fast32_t mem_biases = nlib_layer_get_neuron_count(self);

        //allocate memory
        double *weights_host_d = g_new0(double, mem_weights);
        double *biases_host_d = g_new0(double, mem_biases);

        //read weights
        if(!fread(weights_host_d, mem_weights, sizeof(double), stream))
        {
            char *err = NULL;
            sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
            on_nlib_layer_error(err);
        }

        //read biases
        if(!fread(biases_host_d, mem_biases, sizeof(double), stream))
        {
            char *err = NULL;
            sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
            on_nlib_layer_error(err);
        }

        //convert doubles to target datatype
        DATA_TYPE *weights_host = g_new0(DATA_TYPE, mem_weights);
        DATA_TYPE *biases_host = g_new0(DATA_TYPE, mem_biases);
        for(uint_fast32_t i = 0; i < mem_weights; i++)
            weights_host[i] = (DATA_TYPE) weights_host_d[i];
        for(uint_fast32_t i = 0; i < mem_biases; i++)
            biases_host[i] = (DATA_TYPE) biases_host_d[i];

        //copy to device
        nlib_layer_fc_cu_copy_to_device(self, weights_host, biases_host);
        g_free(weights_host);
        g_free(biases_host);
        g_free(weights_host_d);
        g_free(biases_host_d);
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
static void nlib_layer_fc_cu_init_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = true;

    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        uint_fast32_t mem_weights = nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer);
        uint_fast32_t mem_biases = nlib_layer_get_neuron_count(self);
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->error_device, 
                                    PRIVATE_DATA(self)->mini_batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->gradient_weights_device, mem_weights * sizeof(DATA_TYPE)));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->gradient_biases_device, mem_biases * sizeof(DATA_TYPE)));
        check_cuda_error(cudaMemset(NLIB_LAYER_DATA(self)->gradient_weights_device, 0, mem_weights * sizeof(DATA_TYPE)));
        check_cuda_error(cudaMemset(NLIB_LAYER_DATA(self)->gradient_biases_device, 0, mem_biases * sizeof(DATA_TYPE)));

        if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
        {
            check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->derivative_activations_device,
                             PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self->prev_layer) * sizeof(DATA_TYPE)));
        }
    }
}

/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_cu_exit_training(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = false;
    
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        if(NLIB_LAYER_DATA(self)->derivative_activations_device != NULL)
            check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->derivative_activations_device));
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->error_device));
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->gradient_weights_device));
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->gradient_biases_device));
    }
}

/** \brief  Sets the layer's batch size for propagation.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  A positive number.
 *  \return void
 */
static void nlib_layer_fc_cu_set_batch_size(NLibLayer *self, uint_fast32_t batch_size)
{
    PRIVATE_DATA(self)->mini_batch_size = batch_size;
    
    //reallocate memory for batch-propagation
    if(NLIB_LAYER_DATA(self)->activations_device)
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->activations_device));
    if(NLIB_LAYER_DATA(self)->activations_host)
        check_cuda_error(cudaFreeHost(NLIB_LAYER_DATA(self)->activations_host));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->activations_device,
                     batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMallocHost((void**) &NLIB_LAYER_DATA(self)->activations_host,
                     batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        if(NLIB_LAYER_DATA(self)->weighted_sums_device)
            check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->weighted_sums_device));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->weighted_sums_device,
                         batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
        
        //set tensor descriptor appropriately
        if(NLIB_LAYER_DATA(self)->tensor_desc_dst)
            check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
        check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_dst));
        check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                     CUDNN_TENSOR_NCHW, DATA_TYPE_CU, batch_size, 
                                                     NLIB_LAYER_DATA(self)->width * NLIB_LAYER_DATA(self)->height, 1, 1));
    }
}

/** \brief Frees the memory used by the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_fc_cu_free(NLibLayer *self)
{
    check_cuda_error(cudaFreeHost(NLIB_LAYER_DATA(self)->activations_host));

    //Free device memory
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->activations_device));
    if(nlib_layer_get_position(self) != NLIB_LAYER_POS_IN)
    {
        check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
        check_cudnn_error(cudnnDestroyActivationDescriptor(NLIB_LAYER_DATA(self)->actv_desc));
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->weights_device));
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->biases_device));
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->weighted_sums_device));
        nlib_layer_fc_cu_exit_training(self);
    }
    
    if(NLIB_LAYER_DATA(self)->io_vector_num > 0)
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->io_vectors_device));

    cudnnDestroy(NLIB_LAYER_DATA(self)->cudnn_handle);
    cublasDestroy(NLIB_LAYER_DATA(self)->cublas_handle);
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
static void nlib_layer_fc_cu_init_values(NLibLayer *self)
{
    if(self->prev_layer == NULL)
        return;

    //Generate random numbers on CPU
    DATA_TYPE *weights_host = g_new0(DATA_TYPE, nlib_layer_get_neuron_count(self) *
                                     nlib_layer_get_neuron_count(self->prev_layer));
    DATA_TYPE *biases_host = g_new0(DATA_TYPE, nlib_layer_get_neuron_count(self));

    for(uint_fast32_t i = 0; i < nlib_layer_get_neuron_count(self); i++)
    {
        biases_host[i] = (DATA_TYPE) g_random_double_range(-1.0, 1.0);

        for(uint_fast32_t j = 0; j < nlib_layer_get_neuron_count(self->prev_layer); j++)
        {
            uint_fast32_t idx = i * nlib_layer_get_neuron_count(self->prev_layer) + j;
            weights_host[idx] = (DATA_TYPE) g_random_double_range(-1.0, 1.0);
        }
    }

    //copy to device
    nlib_layer_fc_cu_copy_to_device(self, weights_host, biases_host);
    g_free(weights_host);
    g_free(biases_host);
}

/** \brief  Creates a new FullyConnected layer running on the GPU.
 *
 *  \param name             String containing the layer's name.
 *  \param width            Number of neurons in x-direction.
 *  \param height           Number of neurons in y-direction.
 *  \param activation_id    The activation function's ID returned by the ModuleLoader. Can be 0 for input layers.
 *  \param cost             The cost function's ID returned by the ModuleLoader. Can be 0 for non-output layers.
 *  \param reg_method       Regularization method (either NLIB_REGULARIZATION_L2 or _NONE).
 *  \param prev_layer       Pointer to the previous layer in the network.
 *  \return                 A pointer to a newly allocated FullyConnected layer. Must be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_fc_cu_init(const char *name, uint_fast32_t width, uint_fast32_t height, uint_fast32_t activation_id, uint_fast32_t cost_id, 
                                 NLibRegularizationMethod reg_method, NLibLayer *prev_layer)
{
    //Check compatibility with surrounding layers
    if(prev_layer != NULL && !nlib_layer_get_uses_cuda(prev_layer))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while constructing layer %s: "
                      "Surrounding layers do not fit.", name);
        on_nlib_layer_error(err);
        return NULL;
    }

    NLibLayer *self = nlib_layer_init();
    self->child_class = g_new0(NLibLayerFCCuSub, 1);

    //Set attributes
    PRIVATE_DATA(self)->name = g_new0(char, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
    PRIVATE_DATA(self)->type = nlib_module_loader_layer_get_id_by_name("FullyConnectedCuda");
    nlib_layer_set_prev_layer(self, prev_layer);
    PRIVATE_DATA(self)->neuron_count = width * height;
    PRIVATE_DATA(self)->sublayer_count = 1;
    NLIB_LAYER_DATA(self)->width = width;
    NLIB_LAYER_DATA(self)->height = height;
    NLIB_LAYER_DATA(self)->regularization_method = reg_method;
    PRIVATE_DATA(self)->uses_cuda = true;
    cudnnCreate(&NLIB_LAYER_DATA(self)->cudnn_handle);
    cublasCreate(&NLIB_LAYER_DATA(self)->cublas_handle);
    
    if(prev_layer == NULL)
        PRIVATE_DATA(self)->position = NLIB_LAYER_POS_IN;
    else PRIVATE_DATA(self)->position = NLIB_LAYER_POS_OUT;
    
    if(PRIVATE_DATA(self)->position != NLIB_LAYER_POS_IN)
    {
        NLIB_LAYER_DATA(self)->activation_id = activation_id;
        NLIB_LAYER_DATA(self)->activation_func = nlib_module_loader_get_activation_func_by_id(activation_id)->cuda;
        NLIB_LAYER_DATA(self)->activation_derivative = nlib_module_loader_get_activation_derivative_by_id(activation_id)->cuda;
        
        if(cost_id)
        {
            NLIB_LAYER_DATA(self)->cost_id = cost_id;
            NLIB_LAYER_DATA(self)->output_error_func = nlib_module_loader_get_cost_output_error_by_id(cost_id)->cuda;
        }
    }

    //Allocate memory
    nlib_layer_fc_cu_set_batch_size(self, 1);
    if(prev_layer != NULL)
    {
        //calculate memory size for weights and biases
        uint_fast32_t mem_weights = nlib_layer_get_neuron_count(self) * nlib_layer_get_neuron_count(self->prev_layer);
        uint_fast32_t mem_biases = nlib_layer_get_neuron_count(self);

        //Allocate memory for weights and biases
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->weights_device, mem_weights * sizeof(DATA_TYPE)));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->biases_device, mem_biases * sizeof(DATA_TYPE)));
        
        //cuDNN activation descriptor
        check_cudnn_error(cudnnCreateActivationDescriptor(&NLIB_LAYER_DATA(self)->actv_desc));
        cudnnActivationMode_t mode;
        const char *activation_identifier = nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id);
        if(!strcmp(activation_identifier, "Sigmoid"))
        {
            mode = CUDNN_ACTIVATION_SIGMOID;
            NLIB_LAYER_DATA(self)->override_activation_func = true;
        }
        else if(!strcmp(activation_identifier, "ReLu"))
        {
            mode = CUDNN_ACTIVATION_RELU;
            NLIB_LAYER_DATA(self)->override_activation_func = true;
        }
        else mode = CUDNN_ACTIVATION_SIGMOID;
        if(!strcmp(activation_identifier, "Softmax"))
        {
            NLIB_LAYER_DATA(self)->override_activation_func = true;
            NLIB_LAYER_DATA(self)->uses_softmax = true;
        }
        
        check_cudnn_error(cudnnSetActivationDescriptor(NLIB_LAYER_DATA(self)->actv_desc, mode, CUDNN_PROPAGATE_NAN, 0));
    }

    //Link functions
    self->free = &nlib_layer_fc_cu_free;
    self->init_training = &nlib_layer_fc_cu_init_training;
    self->exit_training = &nlib_layer_fc_cu_exit_training;
    self->set_batch_size = &nlib_layer_fc_cu_set_batch_size;
    
    self->get_activations = (void*(*)(NLibLayer*)) nlib_layer_fc_cu_get_activations;
    self->get_activations_uniform = &nlib_layer_fc_cu_get_activations_uniform;
    self->get_derivative_activations = (void*(*)(NLibLayer*)) &nlib_layer_fc_cu_get_derivative_activations;
    self->get_tensor_params = &nlib_layer_fc_cu_get_tensor_params;
    self->can_backpropagate = &nlib_layer_fc_cu_can_backpropagate;

    self->feedforward = &nlib_layer_fc_cu_feedforward;
    self->backpropagate = &nlib_layer_fc_cu_backpropagate;

    self->set_activations = &nlib_layer_fc_cu_set_activations;
    self->upload_training_io_data = &nlib_layer_fc_cu_upload_training_io_data;
    self->input_training_batch = &nlib_layer_fc_cu_input_training_batch;

    self->write_xml = &nlib_layer_fc_cu_write_xml;
    self->write_binary_to_stream = &nlib_layer_fc_cu_write_binary_to_stream;
    self->read_binary_from_stream = &nlib_layer_fc_cu_read_binary_from_stream;
    self->get_descriptive_string = &nlib_layer_fc_cu_get_descriptive_string;

    nlib_layer_fc_cu_init_values(self);

    return self;
}

/** \brief Creates a new FullyConnected layer running on the GPU according to an xml-node.
 *
 *  \param doc              Pointer to an xml-document.
 *  \param layer_node       Pointer to the xml-node in which the layer is defined.
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \param error            Pointer to a NULL-initialized GError, or NULL.
 *  \return                 A pointer to the newly allocated NLibLayer, or NULL if an error occurred. 
 *                          The layer should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_fc_cu_new_from_xml(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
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
            activation_id = nlib_module_loader_activation_func_get_id_by_identifier((char*) activation_func, true);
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
                cost_id = nlib_module_loader_cost_func_get_id_by_identifier((char*) cost_func, true);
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
        self = nlib_layer_fc_cu_init((char*) name, strtol((char*) width, NULL, 10), strtol((char*) height, NULL, 10),
                                     activation_id, cost_id, reg_method, prev_layer);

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
        if(activation_func != NULL)
            xmlFree(activation_func);
        if(cost_func != NULL)
            xmlFree(cost_func);
        if(width != NULL)
            xmlFree(width);
        if(height != NULL)
            xmlFree(height);
        if(regularization != NULL)
            xmlFree(regularization);

        return self;
}

NLibLayerModuleMetaDef *nlib_layer_module_get_meta_def()
{
    static NLibLayerModuleMetaDef def;
    def.name = "FullyConnectedCuda";
    def.identifier = "FullyConnected";
    def.supports_in = true;
    def.supports_out = true;
    def.uses_cuda = true;
    def.init = (NLibLayerModuleInitFunc) &nlib_layer_fc_cu_init;
    def.xml_init = &nlib_layer_fc_cu_new_from_xml;
    return &def;
}

#undef NLIB_LAYER_DATA

#ifdef __cplusplus
}
#endif 

#endif // USE_CUDNN
