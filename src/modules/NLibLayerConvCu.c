/**
 *  \brief  Subclass of an NLibLayer. Implements a Convolutional layer on the GPU.
 *  \file   NLibLayerConvCu.c
 *  \author Lennard Gaeher
 *  \date   24/04/2016
 *
 *  The layer is compatible with FullyConnected-, Convolutional- and Pooling-layers in both directions,
 *  but must not be used together with layers not using CUDA.
 *  A Convolutional layer can only be used as a hidden layer.
 */

#include "NLibLayer.h"
#include "NLibModuleLoader.h"

#ifdef USE_CUDNN
#include <cudnn.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifdef __cplusplus
extern "C" {
#endif 

/**
 *  \brief Private data structure containing the specific data of a convolutional CUDA layer.
 */
typedef struct _NLibLayerConvCuSub
{
    cudnnHandle_t cudnn_handle;         ///< cuDNN-handle
    cublasHandle_t cublas_handle;       ///< cuBLAS-handle
    DATA_TYPE *weights_device;          ///< Pointer to the weight matrix in device memory
    DATA_TYPE *biases_device;           ///< Pointer to the bias vector in device memory

    cudnnTensorDescriptor_t tensor_desc_src;        ///< cuDNN tensor descriptor for the layer's input
    cudnnTensorDescriptor_t tensor_desc_dst;        ///< cuDNN tensor descriptor for the layer's output
    cudnnTensorDescriptor_t tensor_desc_bias;       ///< cuDNN tensor descriptor for the layer's bias
    cudnnFilterDescriptor_t filter_desc;            ///< cuDNN descriptor for the layer's convolution filter
    cudnnConvolutionDescriptor_t conv_desc;         ///< cuDNN descriptor for the convolution
    cudnnActivationDescriptor_t actv_desc;          ///< cuDNN descriptor for the layer's activation function
    cudnnConvolutionFwdAlgo_t conv_fwd_algo;        ///< cuDNN algorithm for forward-convolution
    cudnnConvolutionBwdFilterAlgo_t conv_bwd_filter_algo;   ///< cuDNN algorithm for backward-convolution of the layer's convolution filter
    cudnnConvolutionBwdDataAlgo_t conv_bwd_data_algo;       ///< cuDNN algorithm for backward-convolution of the layer's activations
    void *workspace;                                ///< Pointer to cuDNN's temporary workspace in device memory
    size_t workspace_size;                          ///< Size of the workspace in bytes

    DATA_TYPE *activations_device;      ///< Pointer to the activation vector in device memory
    DATA_TYPE *convolutions_device;     ///< Pointer to the weighted sums/convolution vector in device memory
    DATA_TYPE *activations_host;        ///< Pointer to the activation vector in host memory

    //Memory needed for backpropagation
    DATA_TYPE *error_device;                ///< Pointer to a vector containing the bakpropagated error in device memory
    DATA_TYPE *gradient_weights_device;     ///< Pointer to a matrix containing the backpropagated weight gradient in device memory
    DATA_TYPE *gradient_biases_device;      ///< Pointer to a vector containing the backpropagated bias gradient in device memory
    DATA_TYPE *derivative_activations_device;   ///< Pointer to a vector containing the backpropagated derivative with respect to the activations

    uint_fast32_t width;                ///< Width of each feature map
    uint_fast32_t height;               ///< Height of each feature map
    uint_fast32_t stride;               ///< Stride (convolution)
    uint_fast32_t receptive_field;      ///< size of receptive field in x- and y-direction

    uint_fast32_t activation_id;
    NLibActivationModuleFuncCuda activation_func;
    NLibActivationModuleDerivativeCuda activation_derivative;
    bool override_activation_func;
    
    NLibRegularizationMethod regularization_method;
} NLibLayerConvCuSub;

/// private macro to access the layer's specific private data
#define NLIB_LAYER_DATA(ptr) ((NLibLayerConvCuSub*)(ptr->child_class))

/// private macro to access the layer's common private data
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
static void nlib_layer_conv_cu_copy_to_device(NLibLayer *self, DATA_TYPE *weights_host, DATA_TYPE *biases_host)
{
    //Calculate memory size
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                         nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);

    //Copy weights and biases to device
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
static void nlib_layer_conv_cu_copy_from_device(NLibLayer *self, DATA_TYPE *weights_host, DATA_TYPE *biases_host)
{
    //Calculate memory size
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                         nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);

    //Copy weights and biases to host
    check_cuda_error(cudaMemcpy(weights_host, NLIB_LAYER_DATA(self)->weights_device, mem_weights * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));
    check_cuda_error(cudaMemcpy(biases_host, NLIB_LAYER_DATA(self)->biases_device, mem_biases * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));
}

/*
 *************************************Getter*************************************
 */

/** \brief  Returns whether the layer supports training via backpropagation.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported
 */
static bool nlib_layer_conv_cu_can_backpropagate(NLibLayer *self)
{
    return true;
}

/** \brief  Writes the layer's dimensions to the pointers passed as parameters.
 * 
 *  \param self     Pointer to the NLibLayer.
 *  \param c        Pointer to a uint_fast32_t to which the number of feature maps will be written.
 *  \param h        Pointer to a uint_fast32_t to which the height of each feature map in 2D-space will be written.
 *  \param w        Pointer to a uint_fast32_t to which the width of each feature map in 2D-space will be written.
 *  \return void
 */
static void nlib_layer_conv_cu_get_tensor_params(NLibLayer *self, uint_fast32_t *c, uint_fast32_t *h, uint_fast32_t *w)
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
static DATA_TYPE *nlib_layer_conv_cu_get_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->activations_device;
}

/** \brief  Returns a newly allocated gsl_vector containing the activations.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Newly allocated gsl_vector containing the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
static gsl_vector *nlib_layer_conv_cu_get_activations_uniform(NLibLayer *self)
{
    //Copy activations into host memory
    uint_fast32_t size = nlib_layer_get_neuron_count(self) * PRIVATE_DATA(self)->mini_batch_size;
    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->activations_host, NLIB_LAYER_DATA(self)->activations_device, size * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));

    //Allocate gsl_vector and copy vector
    gsl_vector *rt = gsl_vector_calloc(size);
    for(uint_fast32_t i = 0; i < size; i++)
        gsl_vector_set(rt, i, NLIB_LAYER_DATA(self)->activations_host[i]);

    return rt;
}

/** \brief  Returns an internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         Internal pointer to the vector containing the backpropagated partial derivatives with respect to the activations.
 */
static DATA_TYPE *nlib_layer_conv_cu_get_derivative_activations(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    return NLIB_LAYER_DATA(self)->derivative_activations_device;
}

/*
 *************************************Calculating functions*************************************
 */

/** \brief  Calculates the layer's activations.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_cu_feedforward(NLibLayer *self)
{
    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta = 0.0;

    //Calculate weighted sums/convolutions
    check_cudnn_error(cudnnConvolutionForward(NLIB_LAYER_DATA(self)->cudnn_handle,
                                              &alpha, NLIB_LAYER_DATA(self)->tensor_desc_src,
                                              self->prev_layer->get_activations(self->prev_layer),
                                              NLIB_LAYER_DATA(self)->filter_desc,
                                              NLIB_LAYER_DATA(self)->weights_device,
                                              NLIB_LAYER_DATA(self)->conv_desc, NLIB_LAYER_DATA(self)->conv_fwd_algo,
                                              NLIB_LAYER_DATA(self)->workspace,
                                              NLIB_LAYER_DATA(self)->workspace_size,
                                              &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                              NLIB_LAYER_DATA(self)->convolutions_device));

    //Add bias
    check_cudnn_error(cudnnAddTensor(NLIB_LAYER_DATA(self)->cudnn_handle,
                                     &alpha, NLIB_LAYER_DATA(self)->tensor_desc_bias,
                                     NLIB_LAYER_DATA(self)->biases_device, &alpha,
                                     NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                     NLIB_LAYER_DATA(self)->convolutions_device));

    //Apply activation function
    if(NLIB_LAYER_DATA(self)->override_activation_func)
    {
        check_cudnn_error(cudnnActivationForward(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                 NLIB_LAYER_DATA(self)->actv_desc, &alpha,
                                                 NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 NLIB_LAYER_DATA(self)->convolutions_device,
                                                 &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 NLIB_LAYER_DATA(self)->activations_device));
    }
    else
    {
        NLIB_LAYER_DATA(self)->activation_func(NLIB_LAYER_DATA(self)->cublas_handle, NLIB_LAYER_DATA(self)->convolutions_device, 
                                               NLIB_LAYER_DATA(self)->activations_device, PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
    }
}

/** \brief  Applies the gradients calculated through backpropagation to weights and biases.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_cu_apply_gradients(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    
    DATA_TYPE alpha = -PRIVATE_DATA(self)->learning_rate / PRIVATE_DATA(self)->mini_batch_size;

    //Calculate memory for weight matrix
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                                nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);

    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
    {
        //If L2 regularization is used: scale the weight matrix
        DATA_TYPE weight_scale = (1 - PRIVATE_DATA(self)->learning_rate * PRIVATE_DATA(self)->regularization_param /
                                  PRIVATE_DATA(self)->training_size);
        check_cublas_error(CUBLAS_FUNC(scal)(NLIB_LAYER_DATA(self)->cublas_handle,
                                             mem_weights,
                                             &weight_scale,
                                             NLIB_LAYER_DATA(self)->weights_device, 1));
    }

    //Apply weight gradient 
    check_cublas_error(CUBLAS_FUNC(axpy)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         mem_weights, &alpha,
                                         NLIB_LAYER_DATA(self)->gradient_weights_device, 1,
                                         NLIB_LAYER_DATA(self)->weights_device, 1));

    //Apply bias gradient 
    check_cublas_error(CUBLAS_FUNC(axpy)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         nlib_layer_get_sublayer_count(self), &alpha,
                                         NLIB_LAYER_DATA(self)->gradient_biases_device, 1,
                                         NLIB_LAYER_DATA(self)->biases_device, 1));

    //Scale 'old' gradients by momentum
    DATA_TYPE momentum = PRIVATE_DATA(self)->momentum;
    check_cublas_error(CUBLAS_FUNC(scal)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         mem_weights, &momentum,
                                         NLIB_LAYER_DATA(self)->gradient_weights_device, 1));
    check_cublas_error(CUBLAS_FUNC(scal)(NLIB_LAYER_DATA(self)->cublas_handle,
                                         nlib_layer_get_sublayer_count(self), &momentum,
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
static void nlib_layer_conv_cu_backpropagate(NLibLayer *self, uint_fast32_t *indices)
{
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        //Throw a critical error if the layers is used as an output layer
        char *err = NULL;
        sprintf_alloc(&err, "Critical: A convolutional layer cannot be used as an output layer "
                      "(layer %s).", PRIVATE_DATA(self)->name);
        on_nlib_layer_critical(err);
        return;
    }
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);

    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta = 0.0;

    //Backpropagate error
    if(NLIB_LAYER_DATA(self)->override_activation_func)
    {
        check_cudnn_error(cudnnActivationBackward(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                 NLIB_LAYER_DATA(self)->actv_desc, &alpha,
                                                 NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 NLIB_LAYER_DATA(self)->activations_device,
                                                 NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 self->next_layer->get_derivative_activations(self->next_layer),
                                                 NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 NLIB_LAYER_DATA(self)->convolutions_device,
                                                 &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 NLIB_LAYER_DATA(self)->error_device));
    }
    else
    {
        NLIB_LAYER_DATA(self)->activation_derivative(NLIB_LAYER_DATA(self)->cublas_handle, NLIB_LAYER_DATA(self)->convolutions_device, 
                                                     NLIB_LAYER_DATA(self)->activations_device, NLIB_LAYER_DATA(self)->error_device, 
                                                     PRIVATE_DATA(self)->mini_batch_size, PRIVATE_DATA(self)->neuron_count);
        vector_hadamard_product_cuda(NLIB_LAYER_DATA(self)->error_device, 
                                     (DATA_TYPE*) self->next_layer->get_derivative_activations(self->next_layer), 
                                     NLIB_LAYER_DATA(self)->error_device, PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self));
    }
    
    beta = 1.0;
    //Calculate gradient for bias vector
    check_cudnn_error(cudnnConvolutionBackwardBias(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                   &alpha, NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                   NLIB_LAYER_DATA(self)->error_device,
                                                   &beta, NLIB_LAYER_DATA(self)->tensor_desc_bias,
                                                   NLIB_LAYER_DATA(self)->gradient_biases_device));

    //Calculate gradient for filter/weight matrix
    check_cudnn_error(cudnnConvolutionBackwardFilter(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                     &alpha, NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                     self->prev_layer->get_activations(self->prev_layer),
                                                     NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                     NLIB_LAYER_DATA(self)->error_device,
                                                     NLIB_LAYER_DATA(self)->conv_desc,
                                                     NLIB_LAYER_DATA(self)->conv_bwd_filter_algo,
                                                     NLIB_LAYER_DATA(self)->workspace,
                                                     NLIB_LAYER_DATA(self)->workspace_size,
                                                     &beta, NLIB_LAYER_DATA(self)->filter_desc,
                                                     NLIB_LAYER_DATA(self)->gradient_weights_device));

    if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
    {
        beta = 0.0;
        //Calculate partial derivative with respect to the previous layer's activations
        check_cudnn_error(cudnnConvolutionBackwardData(NLIB_LAYER_DATA(self)->cudnn_handle, &alpha,
                                                       NLIB_LAYER_DATA(self)->filter_desc,
                                                       NLIB_LAYER_DATA(self)->weights_device,
                                                       NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                       NLIB_LAYER_DATA(self)->error_device,
                                                       NLIB_LAYER_DATA(self)->conv_desc,
                                                       NLIB_LAYER_DATA(self)->conv_bwd_data_algo,
                                                       NLIB_LAYER_DATA(self)->workspace,
                                                       NLIB_LAYER_DATA(self)->workspace_size,
                                                       &beta, NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                       NLIB_LAYER_DATA(self)->derivative_activations_device));
    }
    
    nlib_layer_conv_cu_apply_gradients(self);
}

/*
 *************************************I/O*************************************
 */

/** \brief  Writes the layer's metadata to an xml-node.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param writer   Pointer to the xmlTextWriter to use. A node for the layer must already have been created.
 *  \return void
 */
static void nlib_layer_conv_cu_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
{
    char temp[500];

    //name 
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "name", (const xmlChar*) PRIVATE_DATA(self)->name);

    //type 
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "layer_type", (const xmlChar*) "Convolutional");

    //feature maps
    g_snprintf(temp, 500, "%d", nlib_layer_get_sublayer_count(self));
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "feature_maps", (const xmlChar*) temp);

    //stride 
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
static void nlib_layer_conv_cu_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    //Calculate memory size for weights and biases
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                                nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);

    //Copy weights and biases into host memory
    DATA_TYPE *weights_host = g_new0(DATA_TYPE, mem_weights);
    DATA_TYPE *biases_host = g_new0(DATA_TYPE, mem_biases);
    nlib_layer_conv_cu_copy_from_device(self, weights_host, biases_host);

    //Convert used data type to double
    double *biases_host_d = g_new0(double, mem_biases);
    for(uint_fast32_t i = 0; i < mem_biases; i++)
        biases_host_d[i] = (double) biases_host[i];

    //Convert cuDNN memory layout for weight matrices to the NLIB-layout
    //cuDNN-layout: k-c-h-w, where k describes the previous layer's number of feature maps,
    //c the current layer's number of feature maps, and h/w the height and width of the receptive field
    //NLib-layout: 2-dimensional; first dimension (Row-Major): c-h, second dimension: k-w
    gsl_matrix *weight_mat = gsl_matrix_calloc(nlib_layer_get_sublayer_count(self) *
                                               NLIB_LAYER_DATA(self)->receptive_field,
                                               nlib_layer_get_sublayer_count(self->prev_layer) *
                                               NLIB_LAYER_DATA(self)->receptive_field);
    
    uint_fast32_t receptive_squared, base_offset;
    uint_fast32_t sublayer_offset, prev_sublayer_offset;
    uint_fast32_t receptive_offset;
    uint_fast32_t out_offset_y, out_offset_x, in_offset;
    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->receptive_field, NLIB_LAYER_DATA(self)->receptive_field, &receptive_squared) ||
       __builtin_mul_overflow(receptive_squared, nlib_layer_get_sublayer_count(self->prev_layer), &base_offset))
    {
        //TODO: throw error
        goto free_mem;
    }
    
    for(uint_fast32_t s = 0; s < nlib_layer_get_sublayer_count(self); s++)
    {
        if(__builtin_mul_overflow(base_offset, s, &sublayer_offset))
        {
            //TODO: throw error
            goto free_mem;
        }
        
        for(uint_fast32_t i = 0; i < NLIB_LAYER_DATA(self)->receptive_field; i++)
        {
            if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->receptive_field, i, &receptive_offset))
            {
                //TODO: throw error
                goto free_mem;
            }
                
            for(uint_fast32_t j = 0; j < nlib_layer_get_sublayer_count(self->prev_layer); j++)
            {
                if(__builtin_mul_overflow(receptive_squared, j, &prev_sublayer_offset))
                {
                    //TODO: throw error
                    goto free_mem;
                }
                
                for(uint_fast32_t k = 0; k < NLIB_LAYER_DATA(self)->receptive_field; k++)
                {
                    if(__builtin_add_overflow(sublayer_offset, prev_sublayer_offset, &in_offset) ||
                       __builtin_add_overflow(in_offset, receptive_offset, &in_offset) ||
                       __builtin_add_overflow(in_offset, k, &in_offset))
                    {
                        //TODO: throw error
                        goto free_mem;
                    }
                    
                    out_offset_y = s * NLIB_LAYER_DATA(self)->receptive_field + i;
                    out_offset_x = j * NLIB_LAYER_DATA(self)->receptive_field + k;
                    gsl_matrix_set(weight_mat, out_offset_y, out_offset_x, weights_host[in_offset]);
                }
            }
        }
    }

    //Write weight matrix
    if(gsl_matrix_fwrite(stream, weight_mat))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //Write bias vector 
    if(!fwrite(biases_host_d, mem_biases, sizeof(double), stream))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while writing the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    free_mem:
        gsl_matrix_free(weight_mat);
        g_free(weights_host);
        g_free(biases_host);
        g_free(biases_host_d);
}

/** \brief  Reads the layer's weights and biases from a binary stream.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
static void nlib_layer_conv_cu_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    //Calculate memory size for weights and biases
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                                nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);

    //Allocate memory
    double *biases_host_d = g_new0(double, mem_biases);
    gsl_matrix *weight_mat = gsl_matrix_calloc(nlib_layer_get_sublayer_count(self) *
                                               NLIB_LAYER_DATA(self)->receptive_field,
                                               nlib_layer_get_sublayer_count(self->prev_layer) *
                                               NLIB_LAYER_DATA(self)->receptive_field);
    //Read weight matrix 
    if(gsl_matrix_fread(stream, weight_mat))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //Read bias vector
    if(!fread(biases_host_d, mem_biases, sizeof(double), stream))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while reading the data of layer %s.", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
    }

    //Convert doubles to the actually used data type
    DATA_TYPE *weights_host = g_new0(DATA_TYPE, mem_weights);
    DATA_TYPE *biases_host = g_new0(DATA_TYPE, mem_biases);
    for(uint_fast32_t i = 0; i < mem_biases; i++)
        biases_host[i] = (DATA_TYPE) biases_host_d[i];

    //Convert NLIB-memory layout for weight matrices to the cuDNN-layout
    //cuDNN-layout: k-c-h-w, where k describes the previous layer's number of feature maps,
    //c the current layer's number of feature maps, and h/w the height and width of the receptive field
    //NLib-layout: 2-dimensional; first dimension (Row-Major): c-h, second dimension: k-w
    uint_fast32_t receptive_squared, base_offset;
    uint_fast32_t sublayer_offset, prev_sublayer_offset;
    uint_fast32_t receptive_offset;
    uint_fast32_t in_offset_y, in_offset_x, out_offset;
    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->receptive_field, NLIB_LAYER_DATA(self)->receptive_field, &receptive_squared) ||
       __builtin_mul_overflow(receptive_squared, nlib_layer_get_sublayer_count(self->prev_layer), &base_offset))
    {
        //TODO: throw error
        goto free_mem;
    }
    
    for(uint_fast32_t s = 0; s < nlib_layer_get_sublayer_count(self); s++)
    {
        if(__builtin_mul_overflow(base_offset, s, &sublayer_offset))
        {
            //TODO: throw error
            goto free_mem;
        }
        
        for(uint_fast32_t i = 0; i < NLIB_LAYER_DATA(self)->receptive_field; i++)
        {
            if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->receptive_field, i, &receptive_offset))
            {
                //TODO: throw error
                goto free_mem;
            }
                
            for(uint_fast32_t j = 0; j < nlib_layer_get_sublayer_count(self->prev_layer); j++)
            {
                if(__builtin_mul_overflow(receptive_squared, j, &prev_sublayer_offset))
                {
                    //TODO: throw error
                    goto free_mem;
                }
                
                for(uint_fast32_t k = 0; k < NLIB_LAYER_DATA(self)->receptive_field; k++)
                {
                    if(__builtin_add_overflow(sublayer_offset, prev_sublayer_offset, &out_offset) ||
                       __builtin_add_overflow(out_offset, receptive_offset, &out_offset) ||
                       __builtin_add_overflow(out_offset, k, &out_offset))
                    {
                        //TODO: throw error
                        goto free_mem;
                    }
                    
                    in_offset_y = s * NLIB_LAYER_DATA(self)->receptive_field + i;
                    in_offset_x = j * NLIB_LAYER_DATA(self)->receptive_field + k;
                    weights_host[out_offset] = gsl_matrix_get(weight_mat, in_offset_y, in_offset_x);
                }
            }
        }
    }

    //Copy to device memory
    nlib_layer_conv_cu_copy_to_device(self, weights_host, biases_host);
    free_mem:
        gsl_matrix_free(weight_mat);
        g_free(weights_host);
        g_free(biases_host);
        g_free(biases_host_d);
}

/** \brief Generates a human-readable string describing the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         A newly allocated string that should be freed with g_free() after usage.
 */
static char *nlib_layer_conv_cu_get_descriptive_string(NLibLayer *self)
{
    char *out = NULL;
    char actv_func_str[100];
    char reg_str[100];

    //activation function
    g_snprintf(actv_func_str, 100, "%s", nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id));

    //regularization method
    if(NLIB_LAYER_DATA(self)->regularization_method == NLIB_REGULARIZATION_L2)
        g_snprintf(reg_str, 100, "L2 regularization");
    else g_snprintf(reg_str, 100, "-");
    
    //generate output string
    sprintf_alloc(&out,
                  "Type: %s\n"
                  "Name: %s\n"
                  "Feature Maps: %d\n"
                  "Receptive Field: %d * %d\n"
                  "Stride: %d\n"
                  "Activation function: %s\n"
                  "Regularization method: %s\n",
                  "Convolutional", PRIVATE_DATA(self)->name, nlib_layer_get_sublayer_count(self),
                  NLIB_LAYER_DATA(self)->receptive_field, NLIB_LAYER_DATA(self)->receptive_field,
                  NLIB_LAYER_DATA(self)->stride, actv_func_str, reg_str);

    return out;
}

/*
 *************************************Constructor/Destructor*************************************
 */
/** \brief  Prepares the layer for training and allocates needed resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_cu_init_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    size_t size_bw_filter = 0;
    size_t size_bw_data = 0;
    
    //Get fastest convolution backward filter algorithm
    check_cudnn_error(cudnnGetConvolutionBackwardFilterAlgorithm(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                 NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                 NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                 NLIB_LAYER_DATA(self)->conv_desc,
                                                                 NLIB_LAYER_DATA(self)->filter_desc,
                                                                 CUDNN_CONVOLUTION_BWD_FILTER_PREFER_FASTEST,
                                                                 0, &NLIB_LAYER_DATA(self)->conv_bwd_filter_algo));
    //Calculate temporary device memory needed for backward filter convolution
    check_cudnn_error(cudnnGetConvolutionBackwardFilterWorkspaceSize(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                     NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                     NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                     NLIB_LAYER_DATA(self)->conv_desc,
                                                                     NLIB_LAYER_DATA(self)->filter_desc,
                                                                     NLIB_LAYER_DATA(self)->conv_bwd_filter_algo,
                                                                     &size_bw_filter));
    //Get fastest convolution backward activation algorithm
    check_cudnn_error(cudnnGetConvolutionBackwardDataAlgorithm(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                               NLIB_LAYER_DATA(self)->filter_desc,
                                                               NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                               NLIB_LAYER_DATA(self)->conv_desc,
                                                               NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                               CUDNN_CONVOLUTION_BWD_DATA_PREFER_FASTEST,
                                                               0, &NLIB_LAYER_DATA(self)->conv_bwd_data_algo));
    //Calculate temporary device memory needed for backward activation convolution
    check_cudnn_error(cudnnGetConvolutionBackwardDataWorkspaceSize(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                   NLIB_LAYER_DATA(self)->filter_desc,
                                                                   NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                   NLIB_LAYER_DATA(self)->conv_desc,
                                                                   NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                   NLIB_LAYER_DATA(self)->conv_bwd_data_algo,
                                                                   &size_bw_data));
    
    //Reallocate workspace
    if(size_bw_data > NLIB_LAYER_DATA(self)->workspace_size || size_bw_filter > NLIB_LAYER_DATA(self)->workspace_size)
    {
        size_t new_workspace_size = (size_bw_data > size_bw_filter ? size_bw_data : size_bw_filter);
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->workspace));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->workspace, new_workspace_size));
        NLIB_LAYER_DATA(self)->workspace_size = new_workspace_size;
    }
    
    //backpropagated error in device memory
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->error_device, 
                                PRIVATE_DATA(self)->mini_batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    
    //Calculate memory required for weights and biases
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                                nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);
    
    //allocate memory for gradients and set them to 0
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->gradient_weights_device, mem_weights * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->gradient_biases_device, mem_biases * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMemset(NLIB_LAYER_DATA(self)->gradient_weights_device, 0, mem_weights * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMemset(NLIB_LAYER_DATA(self)->gradient_biases_device, 0, mem_biases * sizeof(DATA_TYPE)));

    //If needed: allocate memory required for backpropagated derivative with respect to the previous layer's activations
    if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
    {
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->derivative_activations_device,
                                    PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self->prev_layer) * sizeof(DATA_TYPE)));
    }
    
    PRIVATE_DATA(self)->training_initialized = true;
}

/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_cu_exit_training(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = false;
    
    if(NLIB_LAYER_DATA(self)->derivative_activations_device != NULL)
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->derivative_activations_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->error_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->gradient_weights_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->gradient_biases_device));
}

/** \brief  Sets the layer's batch size for propagation.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  A positive number.
 *  \return void
 */
static void nlib_layer_conv_cu_set_batch_size(NLibLayer *self, uint_fast32_t batch_size)
{
    uint_fast32_t total_size = batch_size * PRIVATE_DATA(self)->neuron_count;
    uint_fast32_t total_size_prev = batch_size * nlib_layer_get_neuron_count(self->prev_layer);
    
    PRIVATE_DATA(self)->mini_batch_size = batch_size;
    size_t size_bw_filter = 0;
    size_t size_bw_data = 0;
    size_t size_fw = 0;
    
    //set tensor descriptor to match batch-propagation
    uint_fast32_t c, h, w;
    self->prev_layer->get_tensor_params(self->prev_layer, &c, &h, &w);
    if(NLIB_LAYER_DATA(self)->tensor_desc_src)
        check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                 CUDNN_TENSOR_NCHW, DATA_TYPE_CU,
                                                 batch_size, c, h, w));
    
    if(NLIB_LAYER_DATA(self)->tensor_desc_dst)
        check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                 CUDNN_TENSOR_NCHW, DATA_TYPE_CU, batch_size, PRIVATE_DATA(self)->sublayer_count, 
                                                 NLIB_LAYER_DATA(self)->height, NLIB_LAYER_DATA(self)->width));
    
    //Get fastest convolution forward algorithm
    check_cudnn_error(cudnnGetConvolutionForwardAlgorithm(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                          NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                          NLIB_LAYER_DATA(self)->filter_desc,
                                                          NLIB_LAYER_DATA(self)->conv_desc,
                                                          NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                          CUDNN_CONVOLUTION_FWD_PREFER_FASTEST,
                                                          0, &NLIB_LAYER_DATA(self)->conv_fwd_algo));
    //Calculate temporary device memory needed for forward convolution
    check_cudnn_error(cudnnGetConvolutionForwardWorkspaceSize(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                              NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                              NLIB_LAYER_DATA(self)->filter_desc,
                                                              NLIB_LAYER_DATA(self)->conv_desc,
                                                              NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                              NLIB_LAYER_DATA(self)->conv_fwd_algo,
                                                              &size_fw));
    
    if(PRIVATE_DATA(self)->training_initialized)
    {
        //Get fastest convolution backward filter algorithm
        check_cudnn_error(cudnnGetConvolutionBackwardFilterAlgorithm(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                     NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                     NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                     NLIB_LAYER_DATA(self)->conv_desc,
                                                                     NLIB_LAYER_DATA(self)->filter_desc,
                                                                     CUDNN_CONVOLUTION_BWD_FILTER_PREFER_FASTEST,
                                                                     0, &NLIB_LAYER_DATA(self)->conv_bwd_filter_algo));
        //Calculate temporary device memory needed for backward filter convolution
        check_cudnn_error(cudnnGetConvolutionBackwardFilterWorkspaceSize(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                         NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                         NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                         NLIB_LAYER_DATA(self)->conv_desc,
                                                                         NLIB_LAYER_DATA(self)->filter_desc,
                                                                         NLIB_LAYER_DATA(self)->conv_bwd_filter_algo,
                                                                         &size_bw_filter));
        //Get fastest convolution backward activation algorithm
        check_cudnn_error(cudnnGetConvolutionBackwardDataAlgorithm(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                   NLIB_LAYER_DATA(self)->filter_desc,
                                                                   NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                   NLIB_LAYER_DATA(self)->conv_desc,
                                                                   NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                   CUDNN_CONVOLUTION_BWD_DATA_PREFER_FASTEST,
                                                                   0, &NLIB_LAYER_DATA(self)->conv_bwd_data_algo));
        //Calculate temporary device memory needed for backward activation convolution
        check_cudnn_error(cudnnGetConvolutionBackwardDataWorkspaceSize(NLIB_LAYER_DATA(self)->cudnn_handle,
                                                                       NLIB_LAYER_DATA(self)->filter_desc,
                                                                       NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                                                       NLIB_LAYER_DATA(self)->conv_desc,
                                                                       NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                                       NLIB_LAYER_DATA(self)->conv_bwd_data_algo,
                                                                       &size_bw_data));
        
        //backpropagated error in device memory
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->error_device));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->error_device, total_size * sizeof(DATA_TYPE)));

        //If needed: reallocate memory required for backpropagated derivative with respect to the previous layer's activations
        if(nlib_layer_get_position(self->prev_layer) != NLIB_LAYER_POS_IN)
        {
            check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->derivative_activations_device));
            check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->derivative_activations_device, total_size_prev * sizeof(DATA_TYPE)));
        }
    }
    
    //Reallocate workspace
    if(size_bw_data > NLIB_LAYER_DATA(self)->workspace_size || size_bw_filter > NLIB_LAYER_DATA(self)->workspace_size || 
        size_fw > NLIB_LAYER_DATA(self)->workspace_size)
    {
        size_t new_workspace_size = (size_bw_data > size_bw_filter ? size_bw_data : size_bw_filter);
        new_workspace_size = (size_fw > new_workspace_size ? size_fw : new_workspace_size);
        
        if(NLIB_LAYER_DATA(self)->workspace)
            check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->workspace));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->workspace, new_workspace_size));
        NLIB_LAYER_DATA(self)->workspace_size = new_workspace_size;
    }
    
    //Reallocate memory for batch-propagation
    if(NLIB_LAYER_DATA(self)->convolutions_device)
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->convolutions_device));
    if(NLIB_LAYER_DATA(self)->activations_device)
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->activations_device));
    if(NLIB_LAYER_DATA(self)->activations_host)
        check_cuda_error(cudaFreeHost(NLIB_LAYER_DATA(self)->activations_host));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->convolutions_device, batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->activations_device, batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMallocHost((void**) &NLIB_LAYER_DATA(self)->activations_host, batch_size * PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
}

/** \brief Frees the memory used by a Convolutional CUDA layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_conv_cu_free(NLibLayer *self)
{
    check_cuda_error(cudaFreeHost(NLIB_LAYER_DATA(self)->activations_host));

    //Free cuDNN-descriptors
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_bias));
    check_cudnn_error(cudnnDestroyConvolutionDescriptor(NLIB_LAYER_DATA(self)->conv_desc));
    check_cudnn_error(cudnnDestroyFilterDescriptor(NLIB_LAYER_DATA(self)->filter_desc));
    check_cudnn_error(cudnnDestroyActivationDescriptor(NLIB_LAYER_DATA(self)->actv_desc));

    //Free device memory
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->activations_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->convolutions_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->weights_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->biases_device));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->workspace));
    nlib_layer_conv_cu_exit_training(self);
    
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
static void nlib_layer_conv_cu_init_values(NLibLayer *self)
{
    //Calculate memory used by biases and weights
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights = NLIB_LAYER_DATA(self)->receptive_field * NLIB_LAYER_DATA(self)->receptive_field *
                                nlib_layer_get_sublayer_count(self) * nlib_layer_get_sublayer_count(self->prev_layer);

    //Generate random numbers on CPU
    DATA_TYPE *weights_host = g_new0(DATA_TYPE, mem_weights);
    DATA_TYPE *biases_host = g_new0(DATA_TYPE, mem_biases);

    for(uint_fast32_t i = 0; i < mem_biases; i++)
    {
        biases_host[i] = (DATA_TYPE) g_random_double_range(-1.0, 1.0);

        for(uint_fast32_t j = 0; j < (mem_weights / mem_biases); j++)
        {
            uint_fast32_t idx = i * (mem_weights / mem_biases) + j;
            weights_host[idx] = (DATA_TYPE) g_random_double_range(-1.0, 1.0);
        }
    }

    //Copy to device
    nlib_layer_conv_cu_copy_to_device(self, weights_host, biases_host);
    g_free(weights_host);
    g_free(biases_host);
}

/** \brief Initializes the cuDNN tensor descriptors.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param n        Number of elements to propagate (batch size).
 *  \return void
 */
static void nlib_layer_conv_cu_init_tensors(NLibLayer *self, uint_fast32_t n)
{
    size_t workspace_forward_size;

    //create tensors
    check_cudnn_error(cudnnCreateActivationDescriptor(&NLIB_LAYER_DATA(self)->actv_desc));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_bias));
    check_cudnn_error(cudnnCreateFilterDescriptor(&NLIB_LAYER_DATA(self)->filter_desc));
    check_cudnn_error(cudnnCreateConvolutionDescriptor(&NLIB_LAYER_DATA(self)->conv_desc));
    
    //Get previous layer's tensor parameters
    int i_n, i_c, i_h, i_w;
    uint_fast32_t c, h, w;
    self->prev_layer->get_tensor_params(self->prev_layer, &c, &h, &w);

    //Create activation descriptor
    cudnnActivationMode_t mode;
    const char *activation_identifier = nlib_module_loader_activation_func_get_identifier_by_id(NLIB_LAYER_DATA(self)->activation_id);
    if(!strcmp(activation_identifier, "Sigmoid"))
    {
        mode = CUDNN_ACTIVATION_SIGMOID;
        #ifdef CUDNN_OVERRIDE
        NLIB_LAYER_DATA(self)->override_activation_func = true;
        #endif //CUDNN_OVERRIDE
    }
    else if(!strcmp(activation_identifier, "ReLu"))
    {
        mode = CUDNN_ACTIVATION_RELU;
        #ifdef CUDNN_OVERRIDE
        NLIB_LAYER_DATA(self)->override_activation_func = true;
        #endif //CUDNN_OVERRIDE
    }
    else mode = CUDNN_ACTIVATION_SIGMOID;
    check_cudnn_error(cudnnSetActivationDescriptor(NLIB_LAYER_DATA(self)->actv_desc, mode, CUDNN_PROPAGATE_NAN, 0));

    //create input tensor descriptor
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src, CUDNN_TENSOR_NCHW, DATA_TYPE_CU, n, c, h, w));
    //create convolution filter descriptor
    check_cudnn_error(cudnnSetFilter4dDescriptor(NLIB_LAYER_DATA(self)->filter_desc, DATA_TYPE_CU, CUDNN_TENSOR_NCHW, nlib_layer_get_sublayer_count(self), c,
                                                 NLIB_LAYER_DATA(self)->receptive_field, NLIB_LAYER_DATA(self)->receptive_field));
    //create convolution descriptor
    check_cudnn_error(cudnnSetConvolution2dDescriptor(NLIB_LAYER_DATA(self)->conv_desc, 0, 0, NLIB_LAYER_DATA(self)->stride, NLIB_LAYER_DATA(self)->stride,
                                                      1, 1, CUDNN_CROSS_CORRELATION));
    //Get output dimensions
    check_cudnn_error(cudnnGetConvolution2dForwardOutputDim(NLIB_LAYER_DATA(self)->conv_desc, NLIB_LAYER_DATA(self)->tensor_desc_src, 
                                                            NLIB_LAYER_DATA(self)->filter_desc, &i_n, &i_c, &i_h, &i_w));

    //Set output dimensions
    NLIB_LAYER_DATA(self)->width = i_w;
    NLIB_LAYER_DATA(self)->height = i_h;
    PRIVATE_DATA(self)->neuron_count = i_c * i_w * i_h;

    //create output tensor descriptor
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst, CUDNN_TENSOR_NCHW, DATA_TYPE_CU, i_n, i_c, i_h, i_w));
    //create bias tensor descriptor
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_bias, CUDNN_TENSOR_NCHW, DATA_TYPE_CU, 1, i_c, 1, 1));

    //Get fastest convolution forward algorithm
    check_cudnn_error(cudnnGetConvolutionForwardAlgorithm(NLIB_LAYER_DATA(self)->cudnn_handle, NLIB_LAYER_DATA(self)->tensor_desc_src, NLIB_LAYER_DATA(self)->filter_desc,
                                                          NLIB_LAYER_DATA(self)->conv_desc, NLIB_LAYER_DATA(self)->tensor_desc_dst, CUDNN_CONVOLUTION_FWD_PREFER_FASTEST,
                                                          0, &NLIB_LAYER_DATA(self)->conv_fwd_algo));
    
    //Calculate temporary device memory needed for forward convolution
    check_cudnn_error(cudnnGetConvolutionForwardWorkspaceSize(NLIB_LAYER_DATA(self)->cudnn_handle, NLIB_LAYER_DATA(self)->tensor_desc_src, NLIB_LAYER_DATA(self)->filter_desc,
                                                              NLIB_LAYER_DATA(self)->conv_desc, NLIB_LAYER_DATA(self)->tensor_desc_dst, NLIB_LAYER_DATA(self)->conv_fwd_algo,
                                                              &workspace_forward_size));

    NLIB_LAYER_DATA(self)->workspace_size = workspace_forward_size;
}

/** \brief  Creates a new Convolutional layer running on the GPU.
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
NLibLayer *nlib_layer_conv_cu_init(const char *name, uint_fast32_t feature_maps, uint_fast32_t receptive_field, uint_fast32_t stride, uint_fast32_t activation_id, 
                                   NLibRegularizationMethod reg_method, NLibLayer *prev_layer)
{
    //Check compatibility with surrounding layers
    if(prev_layer == NULL  || (prev_layer != NULL && !nlib_layer_get_uses_cuda(prev_layer)))
    {
        char *err = NULL;
        sprintf_alloc(&err, "Error: An error occurred while constructing layer %s: Surrounding layers do not fit.", name);
        on_nlib_layer_error(err);
        return NULL;
    }

    NLibLayer *self = nlib_layer_init();
    self->child_class = g_new0(NLibLayerConvCuSub, 1);
    PRIVATE_DATA(self)->position = NLIB_LAYER_POS_OUT;

    //Set attributes
    PRIVATE_DATA(self)->name = g_new0(char, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
    PRIVATE_DATA(self)->type = nlib_module_loader_layer_get_id_by_name("ConvolutionalCuda");
    nlib_layer_set_prev_layer(self, prev_layer);
    PRIVATE_DATA(self)->sublayer_count = feature_maps;
    PRIVATE_DATA(self)->uses_cuda = true;
    
    NLIB_LAYER_DATA(self)->activation_id = activation_id;
    NLIB_LAYER_DATA(self)->activation_func = nlib_module_loader_get_activation_func_by_id(activation_id)->cuda;
    NLIB_LAYER_DATA(self)->activation_derivative = nlib_module_loader_get_activation_derivative_by_id(activation_id)->cuda;
    
    //Calculate memory required for weights and biases
    uint_fast32_t mem_biases = nlib_layer_get_sublayer_count(self);
    uint_fast32_t mem_weights;
    if(__builtin_mul_overflow(receptive_field, receptive_field, &mem_weights) ||
       __builtin_mul_overflow(PRIVATE_DATA(self)->sublayer_count, mem_weights, &mem_weights) ||
       __builtin_mul_overflow(nlib_layer_get_sublayer_count(self->prev_layer), mem_weights, &mem_weights)) 
    {
        //TODO: throw error
        g_free(self->child_class);
        g_free(PRIVATE_DATA(self)->name);
        g_free(self);
        return NULL;
    }
    
    cudnnCreate(&NLIB_LAYER_DATA(self)->cudnn_handle);
    cublasCreate(&NLIB_LAYER_DATA(self)->cublas_handle);
    NLIB_LAYER_DATA(self)->stride = stride;
    NLIB_LAYER_DATA(self)->receptive_field = receptive_field;
    NLIB_LAYER_DATA(self)->regularization_method = reg_method;

    //Allocate memory
    //Create cuDNN descriptors, default to batch size 1
    nlib_layer_conv_cu_init_tensors(self, 1);

    //allocate workspace
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->workspace, NLIB_LAYER_DATA(self)->workspace_size));
    //activation vector in host memory
    check_cuda_error(cudaMallocHost((void**) &NLIB_LAYER_DATA(self)->activations_host, sizeof(DATA_TYPE) * PRIVATE_DATA(self)->neuron_count));
    //activation vector in device memory
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->activations_device, PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    //convolutions/weighted sums in device memory
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->convolutions_device, PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));

    //Allocate memory for weights and biases in device memory
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->weights_device, mem_weights * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->biases_device, mem_biases * sizeof(DATA_TYPE)));

    //Link functions
    self->free = &nlib_layer_conv_cu_free;
    self->init_training = &nlib_layer_conv_cu_init_training;
    self->exit_training = &nlib_layer_conv_cu_exit_training;
    self->set_batch_size = &nlib_layer_conv_cu_set_batch_size;

    self->get_activations = (void*(*)(NLibLayer*)) nlib_layer_conv_cu_get_activations;
    self->get_activations_uniform = &nlib_layer_conv_cu_get_activations_uniform;
    self->get_tensor_params = &nlib_layer_conv_cu_get_tensor_params;
    self->get_derivative_activations = (void*(*)(NLibLayer*)) &nlib_layer_conv_cu_get_derivative_activations;
    self->can_backpropagate = &nlib_layer_conv_cu_can_backpropagate;

    self->feedforward = &nlib_layer_conv_cu_feedforward;
    self->backpropagate = &nlib_layer_conv_cu_backpropagate;

    self->write_xml = &nlib_layer_conv_cu_write_xml;
    self->write_binary_to_stream = &nlib_layer_conv_cu_write_binary_to_stream;
    self->read_binary_from_stream = &nlib_layer_conv_cu_read_binary_from_stream;
    self->get_descriptive_string = &nlib_layer_conv_cu_get_descriptive_string;

    nlib_layer_conv_cu_init_values(self);

    return self;
}

/** \brief Creates a new Convolutional layer running on the GPU according to an xml-node.
 *
 *  \param doc              Pointer to an xml-document.
 *  \param layer_node       Pointer to the xml-node in which the layer is defined.
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \param error            Pointer to a NULL-initialized GError, or NULL.
 *  \return                 A pointer to the newly allocated NLibLayer, or NULL if an error occurred. 
 *                          The layer should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_conv_cu_new_from_xml(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
{
    //get attributes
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
        uint_fast32_t activation_id = nlib_module_loader_activation_func_get_id_by_identifier((char*) activation_func, true);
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
        self = nlib_layer_conv_cu_init((char*) name, strtol((char*) feature_maps, NULL, 10),strtol((char*) receptive_field, NULL, 10),
                                       strtol((char*) stride, NULL, 10), activation_id, reg_method, prev_layer);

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
        if(receptive_field != NULL)
            xmlFree(receptive_field);
        if(feature_maps != NULL)
            xmlFree(feature_maps);
        if(activation_func != NULL)
            xmlFree(activation_func);
        if(stride != NULL)
            xmlFree(stride);
        if(regularization != NULL)
            xmlFree(regularization);

        return self;
}

NLibLayerModuleMetaDef *nlib_layer_module_get_meta_def()
{
    static NLibLayerModuleMetaDef def;
    def.name = "ConvolutionalCuda";
    def.identifier = "Convolutional";
    def.supports_in = false;
    def.supports_out = false;
    def.uses_cuda = true;
    def.init = (NLibLayerModuleInitFunc) &nlib_layer_conv_cu_init;
    def.xml_init = &nlib_layer_conv_cu_new_from_xml;
    return &def;
}

#undef NLIB_LAYER_DATA
#undef PRIVATE_DATA

#ifdef __cplusplus
}
#endif 
#endif // USE_CUDNN
