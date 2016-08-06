/**
 *  \brief  Subclass of an NLibLayer. Implements a Pooling layer on the GPU.
 *  \file   NLibLayerPoolingCu.c
 *  \author Lennard Gaeher
 *  \date   18/04/2016
 *
 *  The layer is compatible with FullyConnected-, Convolutional- and Pooling-layers in both directions,
 *  but must not be used together with layers not using CUDA.
 *  A Pooling layer can only be used as a hidden layer.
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

/// Enum defining Pooling algorithms
typedef enum
{
    NLIB_LAYER_POOLING_TYPE_AVG = 1,        ///< Pooling: Calculates the average of all activations inside the receptive field
    NLIB_LAYER_POOLING_TYPE_MAX             ///< Pooling: Chooses the biggest activation inside the receptive field
} NLibLayerPoolingType;

/**
 *  \brief Data structure containing the specific data of a Pooling CUDA layer.
 */
typedef struct _NLibLayerPoolCuSub
{
    cudnnHandle_t cudnn_handle;     ///< cuDNN-handle
    cublasHandle_t cublas_handle;   ///< cuBLAS-handle

    cudnnTensorDescriptor_t tensor_desc_src;    ///< cuDNN tensor descriptor for the layer's input
    cudnnTensorDescriptor_t tensor_desc_dst;    ///< uDNN tensor descriptor for the layer's output
    cudnnPoolingDescriptor_t pool_desc;         ///< cuDNN pooling descriptor

    DATA_TYPE *activations_device;      ///< pointer to the activation vector in device memory
    DATA_TYPE *activations_host;        ///< pointer to the activation vector in host memory

    //backpropagation
    DATA_TYPE *derivative_activations_device;    ///< vector containing the backpropagated partial derivatives with respect to the input activations 

    uint_fast32_t width;            ///< width of each feature map
    uint_fast32_t height;           ///< height of each feature map
    uint_fast32_t stride;           ///< stride
    uint_fast32_t receptive_field;  ///< size of the receptive field in x- and y-direction

    cudnnPoolingMode_t pooling_mode;    ///< cuDNN pooling mode
} NLibLayerPoolCuSub;

/// Private macro to access the layer's specific private data
#define NLIB_LAYER_DATA(ptr) ((NLibLayerPoolCuSub*)(ptr->child_class))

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

/*
 *************************************Getter*************************************
 */

/** \brief  Returns whether the layer supports training via backpropagation.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return         true if backpropagation is supported
 */
static bool nlib_layer_pool_cu_can_backpropagate(NLibLayer *self)
{
    return true;
}

/** \brief  Returns an internal pointer to the activation vector.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Internal pointer to the activation vector.
 */
static DATA_TYPE *nlib_layer_pool_cu_get_activations(NLibLayer *self)
{
    return NLIB_LAYER_DATA(self)->activations_device;
}

/** \brief  Returns a newly allocated gsl_vector containing the activations.
 *
 *  \param self         Pointer to the NLibLayer.
 *  \return             Newly allocated gsl_vector containing the layer's activations. Should be freed with gsl_vector_free() after usage.
 */
static gsl_vector *nlib_layer_pool_cu_get_activations_uniform(NLibLayer *self)
{
    //Copy vector into host memory
    uint_fast32_t size = PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self);
    check_cuda_error(cudaMemcpy(NLIB_LAYER_DATA(self)->activations_host,
                                NLIB_LAYER_DATA(self)->activations_device,
                                size * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));

    //allocate gsl_vector and copy data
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
static DATA_TYPE *nlib_layer_pool_cu_get_derivative_activations(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);
    return NLIB_LAYER_DATA(self)->derivative_activations_device;
}

/** \brief  Writes the layer's dimensions to the pointers passed as parameters.
 * 
 *  \param self     Pointer to the NLibLayer.
 *  \param c        Pointer to a uint_fast32_t to which the number of feature maps will be written.
 *  \param h        Pointer to a uint_fast32_t to which the height of each feature map in 2D-space will be written.
 *  \param w        Pointer to a uint_fast32_t to which the width of each feature map in 2D-space will be written.
 *  \return void
 */
static void nlib_layer_pool_cu_get_tensor_params(NLibLayer *self, uint_fast32_t *c, uint_fast32_t *h, uint_fast32_t *w)
{
    *c = nlib_layer_get_sublayer_count(self);
    *h = NLIB_LAYER_DATA(self)->height;
    *w = NLIB_LAYER_DATA(self)->width;
}

/*
 *************************************Berechnende Funktionen*************************************
 */

/** \brief  Calculates the layer's activations.
 *
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_cu_feedforward(NLibLayer *self)
{
    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta = 0.0;

    //calculate activations
    check_cudnn_error(cudnnPoolingForward(NLIB_LAYER_DATA(self)->cudnn_handle,
                                          NLIB_LAYER_DATA(self)->pool_desc, &alpha,
                                          NLIB_LAYER_DATA(self)->tensor_desc_src,
                                          self->prev_layer->get_activations(self->prev_layer),
                                          &beta, NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                          NLIB_LAYER_DATA(self)->activations_device));
}

/** \brief  Propagates the error backwards through the layer and updates its gradients.
 *
 *          The calculated gradients have to be applied with _apply_gradients(), later.
 *
 *  \param  self            Pointer to the NLibLayer.
 *  \param  indices     Array containg mini_batch_size indices of the previously uploaded training data. Can be NULL on non-output layers.
 *  \return void
 */
static void nlib_layer_pool_cu_backpropagate(NLibLayer *self, uint_fast32_t *indices)
{
    if(nlib_layer_get_position(self) == NLIB_LAYER_POS_OUT)
    {
        char *err = NULL;
        sprintf_alloc(&err, "Critical: A pooling layer cannot be used as an output layer "
                      "(layer %s).", PRIVATE_DATA(self)->name);
        on_nlib_layer_error(err);
        return;
    }
    if(!PRIVATE_DATA(self)->training_initialized)
        self->init_training(self);

    DATA_TYPE alpha = 1.0;
    DATA_TYPE beta = 0.0;

    //Propagate the error backwards
    check_cudnn_error(cudnnPoolingBackward(NLIB_LAYER_DATA(self)->cudnn_handle,
                                           NLIB_LAYER_DATA(self)->pool_desc, &alpha,
                                           NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                           NLIB_LAYER_DATA(self)->activations_device,
                                           NLIB_LAYER_DATA(self)->tensor_desc_dst,
                                           self->next_layer->get_derivative_activations(self->next_layer),
                                           NLIB_LAYER_DATA(self)->tensor_desc_src,
                                           self->prev_layer->get_activations(self->prev_layer),
                                           &beta, NLIB_LAYER_DATA(self)->tensor_desc_src,
                                           NLIB_LAYER_DATA(self)->derivative_activations_device));
}

/*
 *************************************I/O*************************************
 */

/** \brief Generates a human-readable string describing the layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return         A newly allocated string that should be freed with g_free() after usage.
 */
static char *nlib_layer_pool_cu_get_descriptive_string(NLibLayer *self)
{
    char *out = NULL;

    //Pooling algorithm
    g_autofree char *pooling_str = NULL;
    if(NLIB_LAYER_DATA(self)->pooling_mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING)
        sprintf_alloc(&pooling_str, "Average Pooling");
    else if(NLIB_LAYER_DATA(self)->pooling_mode == CUDNN_POOLING_MAX)
        sprintf_alloc(&pooling_str, "Maximum Pooling");
    else sprintf_alloc(&pooling_str, "Average Pooling");

    //output string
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
static void nlib_layer_pool_cu_write_xml(NLibLayer *self, xmlTextWriterPtr writer)
{
    char temp[500];

    //Name
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "name", (const xmlChar*) PRIVATE_DATA(self)->name);

    //Type
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "layer_type", (const xmlChar*) "Pooling");

    //Stride
    g_snprintf(temp, 500, "%d", NLIB_LAYER_DATA(self)->stride);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "stride", (const xmlChar*) temp);

    //Size of receptive field
    g_snprintf(temp, 500, "%d", NLIB_LAYER_DATA(self)->receptive_field);
    xmlTextWriterWriteAttribute(writer, (const xmlChar*) "receptive_field", (const xmlChar*) temp);

    //Pooling algorithm
    if(NLIB_LAYER_DATA(self)->pooling_mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING)
        g_snprintf(temp, 500, "average");
    else if(NLIB_LAYER_DATA(self)->pooling_mode == CUDNN_POOLING_MAX)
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
static void nlib_layer_pool_cu_write_binary_to_stream(NLibLayer *self, FILE *stream)
{
    //Dummy-Funktion
}

/** \brief  Reads the layer's weights and biases from a binary stream. Does nothing since Pooling-layers do not have weights/biases.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param stream   Pointer to the binary stream to read from.
 *  \return void
 */
static void nlib_layer_pool_cu_read_binary_from_stream(NLibLayer *self, FILE *stream)
{
    //Dummy-Funktion
}

/*
 *************************************Constructor/Destructor*************************************
 */
/** \brief  Prepares the layer for training and allocates needed resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_cu_init_training(NLibLayer *self)
{
    if(PRIVATE_DATA(self)->training_initialized)
        return;
    
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->derivative_activations_device, 
                                PRIVATE_DATA(self)->mini_batch_size * nlib_layer_get_neuron_count(self->prev_layer) * sizeof(DATA_TYPE)));
    PRIVATE_DATA(self)->training_initialized = true;
}

/** \brief  Finishes training and deallocates training resources.
 * 
 *  \param  self    Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_cu_exit_training(NLibLayer *self)
{
    if(!PRIVATE_DATA(self)->training_initialized)
        return;
    PRIVATE_DATA(self)->training_initialized = false;
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->derivative_activations_device));
}

/** \brief  Sets the layer's batch size for propagation.
 * 
 *  \param  self        Pointer to the NLibLayer.
 *  \param  batch_size  A positive number.
 *  \return void
 */
static void nlib_layer_pool_cu_set_batch_size(NLibLayer *self, uint_fast32_t batch_size)
{
    PRIVATE_DATA(self)->mini_batch_size = batch_size;
    
    check_cuda_error(cudaFreeHost(NLIB_LAYER_DATA(self)->activations_host));
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->activations_device));
    check_cuda_error(cudaMallocHost((void**) &NLIB_LAYER_DATA(self)->activations_host, batch_size * 
                                    PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->activations_device, batch_size * 
                                PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    
    //set tensor descriptors
    uint_fast32_t w_prev, h_prev, c_prev;
    self->prev_layer->get_tensor_params(self->prev_layer, &c_prev, &h_prev, &w_prev);
    
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src, CUDNN_TENSOR_NCHW,
                                                 DATA_TYPE_CU, batch_size, c_prev, h_prev, w_prev));
    
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst, CUDNN_TENSOR_NCHW,
                                                 DATA_TYPE_CU, batch_size, PRIVATE_DATA(self)->sublayer_count, 
                                                 NLIB_LAYER_DATA(self)->height, NLIB_LAYER_DATA(self)->width));
    
    if(PRIVATE_DATA(self)->training_initialized)
    {
        check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->derivative_activations_device));
        check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->derivative_activations_device, 
                                    batch_size * nlib_layer_get_neuron_count(self->prev_layer) * sizeof(DATA_TYPE)));
    }
}

/** \brief Frees the memory used by a Convolutional CUDA layer.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \return void
 */
static void nlib_layer_pool_cu_free(NLibLayer *self)
{
    //Free cuDNN-descriptors
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnDestroyPoolingDescriptor(NLIB_LAYER_DATA(self)->pool_desc));

    //Free memory
    check_cuda_error(cudaFree(NLIB_LAYER_DATA(self)->activations_device));
    check_cuda_error(cudaFreeHost(NLIB_LAYER_DATA(self)->activations_host));
    nlib_layer_pool_cu_exit_training(self);

    cudnnDestroy(NLIB_LAYER_DATA(self)->cudnn_handle);
    cublasDestroy(NLIB_LAYER_DATA(self)->cublas_handle);
    g_free(PRIVATE_DATA(self)->name);
    g_free(self->private_data);
    g_free(self->child_class);
    g_free(self);
}

/** \brief Initializes the cuDNN tensor descriptors.
 *
 *  \param self     Pointer to the NLibLayer.
 *  \param n        Number of elements to propagate (batch size).
 *  \return void
 */
static void nlib_layer_pool_cu_init_tensors(NLibLayer *self, uint_fast32_t n)
{
    int i_n, i_w, i_h, i_c;
    uint_fast32_t c, h, w;
    self->prev_layer->get_tensor_params(self->prev_layer, &c, &h, &w);

    //Input tensor descriptor
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_src));
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src, CUDNN_TENSOR_NCHW,
                                                 DATA_TYPE_CU, n, c, h, w));

    //cuDNN pooling descriptor
    check_cudnn_error(cudnnCreatePoolingDescriptor(&NLIB_LAYER_DATA(self)->pool_desc));
    check_cudnn_error(cudnnSetPooling2dDescriptor(NLIB_LAYER_DATA(self)->pool_desc,
                                                  NLIB_LAYER_DATA(self)->pooling_mode,
                                                  CUDNN_PROPAGATE_NAN,
                                                  NLIB_LAYER_DATA(self)->receptive_field,
                                                  NLIB_LAYER_DATA(self)->receptive_field,
                                                  0, 0, NLIB_LAYER_DATA(self)->stride,
                                                  NLIB_LAYER_DATA(self)->stride));
    //Calculate output dimensions
    check_cudnn_error(cudnnGetPooling2dForwardOutputDim(NLIB_LAYER_DATA(self)->pool_desc,
                                                        NLIB_LAYER_DATA(self)->tensor_desc_src,
                                                        &i_n, &i_c, &i_h, &i_w));

    //Output tensor descriptor
    check_cudnn_error(cudnnCreateTensorDescriptor(&NLIB_LAYER_DATA(self)->tensor_desc_dst));
    check_cudnn_error(cudnnSetTensor4dDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst, CUDNN_TENSOR_NCHW,
                                                 DATA_TYPE_CU, i_n, i_c, i_h, i_w));

    //Set output dimensions
    NLIB_LAYER_DATA(self)->height = i_h;
    NLIB_LAYER_DATA(self)->width = i_w;
    PRIVATE_DATA(self)->neuron_count = c * h * w;
    if(__builtin_mul_overflow(NLIB_LAYER_DATA(self)->height, NLIB_LAYER_DATA(self)->width, &PRIVATE_DATA(self)->neuron_count) ||
       __builtin_mul_overflow(PRIVATE_DATA(self)->neuron_count, c, &PRIVATE_DATA(self)->neuron_count))
    {
        //TODO: throw error
        check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_src));
        check_cudnn_error(cudnnDestroyTensorDescriptor(NLIB_LAYER_DATA(self)->tensor_desc_dst));
        check_cudnn_error(cudnnDestroyPoolingDescriptor(NLIB_LAYER_DATA(self)->pool_desc));
    }
}

/** \brief  Creates a new Pooling layer running on the GPU.
 *
 *  \param name             String, der den Namen der Layer enthaelt.
 *  \param receptive_field  Size of each neuron's receptive field.
 *  \param stride           Stride 
 *  \param type             Pooling algorithm (either NLIB_LAYER_POOLING_TYPE_AVG or _MAX).
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \return                 A newly allocated Pooling layer that should be freed with nlib_layer_free() after usage, or NULL if an error occurred.
 */
NLibLayer *nlib_layer_pool_cu_init(const char *name, uint_fast32_t receptive_field, uint_fast32_t stride, NLibLayerPoolingType type, NLibLayer *prev_layer)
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
    self->child_class = g_new0(NLibLayerPoolCuSub, 1);
    PRIVATE_DATA(self)->position = NLIB_LAYER_POS_OUT;

    //Set attributes
    PRIVATE_DATA(self)->name = g_new0(char, strlen(name) + 1);
    strcpy(PRIVATE_DATA(self)->name, name);
    PRIVATE_DATA(self)->type = nlib_module_loader_layer_get_id_by_name("PoolingCuda");
    nlib_layer_set_prev_layer(self, prev_layer);
    PRIVATE_DATA(self)->sublayer_count = nlib_layer_get_sublayer_count(prev_layer);
    PRIVATE_DATA(self)->uses_cuda = true;
    cudnnCreate(&NLIB_LAYER_DATA(self)->cudnn_handle);
    cublasCreate(&NLIB_LAYER_DATA(self)->cublas_handle);
    NLIB_LAYER_DATA(self)->stride = stride;
    NLIB_LAYER_DATA(self)->receptive_field = receptive_field;

    if(type == NLIB_LAYER_POOLING_TYPE_AVG)
        NLIB_LAYER_DATA(self)->pooling_mode = CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
    else if(type == NLIB_LAYER_POOLING_TYPE_MAX)
        NLIB_LAYER_DATA(self)->pooling_mode = CUDNN_POOLING_MAX;
    else NLIB_LAYER_DATA(self)->pooling_mode = CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;

    //init tensor descriptors, default to batch size 1
    nlib_layer_pool_cu_init_tensors(self, 1);

    //Allocate memory
    check_cuda_error(cudaMallocHost((void**) &NLIB_LAYER_DATA(self)->activations_host, PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));
    check_cuda_error(cudaMalloc((void**) &NLIB_LAYER_DATA(self)->activations_device, PRIVATE_DATA(self)->neuron_count * sizeof(DATA_TYPE)));

    //Link functions
    self->free = &nlib_layer_pool_cu_free;
    self->init_training = &nlib_layer_pool_cu_init_training;
    self->exit_training = &nlib_layer_pool_cu_exit_training;
    self->set_batch_size = &nlib_layer_pool_cu_set_batch_size;
    
    self->get_activations = (void*(*)(NLibLayer*)) nlib_layer_pool_cu_get_activations;
    self->get_activations_uniform = &nlib_layer_pool_cu_get_activations_uniform;
    self->get_tensor_params = &nlib_layer_pool_cu_get_tensor_params;
    self->get_derivative_activations = (void*(*)(NLibLayer*)) &nlib_layer_pool_cu_get_derivative_activations;
    self->can_backpropagate = &nlib_layer_pool_cu_can_backpropagate;

    self->feedforward = &nlib_layer_pool_cu_feedforward;
    self->backpropagate = &nlib_layer_pool_cu_backpropagate;

    self->write_xml = &nlib_layer_pool_cu_write_xml;
    self->read_binary_from_stream = &nlib_layer_pool_cu_read_binary_from_stream;
    self->write_binary_to_stream = &nlib_layer_pool_cu_write_binary_to_stream;
    self->get_descriptive_string = &nlib_layer_pool_cu_get_descriptive_string;

    return self;
}

/** \brief Creates a new Pooling layer running on the GPU according to an xml-node.
 *
 *  \param doc              Pointer to an xml-document.
 *  \param layer_node       Pointer to the xml-node in which the layer is defined.
 *  \param prev_layer       Pointer to the new layer's previous layer.
 *  \param error            Pointer to a NULL-initialized GError, or NULL.
 *  \return                 A pointer to the newly allocated NLibLayer, or NULL if an error occurred. 
 *                          The layer should be freed with nlib_layer_free() after usage.
 */
NLibLayer *nlib_layer_pool_cu_new_from_xml(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error)
{
    //Get attributes
    xmlChar *name = xmlGetProp(layer_node, (const xmlChar*) "name");
    xmlChar *receptive_field = xmlGetProp(layer_node, (const xmlChar*) "receptive_field");
    xmlChar *stride = xmlGetProp(layer_node, (const xmlChar*) "stride");
    xmlChar *type = xmlGetProp(layer_node, (const xmlChar*) "type");

    NLibLayer *self = NULL;

    if(name && receptive_field && stride)
    {
        //Pooling algorithm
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
        self = nlib_layer_pool_cu_init((char*) name, strtol((char*) receptive_field, NULL, 10), strtol((char*) stride, NULL, 10), 
                                       pooling_type, prev_layer);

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
        if(stride != NULL)
            xmlFree(stride);
        if(type!= NULL)
            xmlFree(type);

        return self;
}

NLibLayerModuleMetaDef *nlib_layer_module_get_meta_def()
{
    static NLibLayerModuleMetaDef def;
    def.name = "PoolingCuda";
    def.identifier = "Pooling";
    def.supports_in = false;
    def.supports_out = false;
    def.uses_cuda = true;
    def.init = (NLibLayerModuleInitFunc) &nlib_layer_pool_cu_init;
    def.xml_init = &nlib_layer_pool_cu_new_from_xml;
    return &def;
}

#undef NLIB_LAYER_DATA
#undef PRIVATE_DATA

#ifdef __cplusplus
}
#endif 
#endif // USE_CUDNN
