/**
 *  \brief  An NLibDataset stores training data needed for supervised learning.
 *  \file   NLibDataset.h
 *  \author Lennard Gaeher
 *  \date   13/05/2016
 *
 *  An NLibDataset stores multiple Datasets consisting of input and desired output. 
 *  Data is stored in 1-dimensional vectors, but input can be mapped to 2D-space (virtual_width and virtual_height).
 *  NLibDataset was originally designed to store grayscale images (i.e. MNIST-database), but it can be used for other forms of data, too.
 */

#ifndef NLIBDATASET_H_INCLUDED
#define NLIBDATASET_H_INCLUDED

#include "IDXInterface.h"
#include <gsl/gsl_blas.h>

#ifdef __cplusplus
extern "C" {
#endif 

#define ERR_DATASET_LOAD 1      ///< Error that can occur while loading an NLibDataset.
#define ERR_DATASET_WRITE 2     ///< Error that can occur while writing an NLibDataset.

/**
 *  \brief Data structure of an NLibDataset.
 */
typedef struct _NLibDataset
{
    gsl_vector **input;            ///< Array of pointers to input vectors
    gsl_vector **desired_output;   ///< Array of pointers to desired output vectors

    void *private_data;            ///< Pointer to private data
} NLibDataset;

/**
 *  \brief Data structure containing the NLibDataset's private data.
 */
typedef struct _NLibDatasetPrivate
{
    uint_fast32_t element_number;    ///< Number of elements in the dataset
    uint_fast32_t label_number;      ///< Number of classes
    uint_fast32_t in_vector_size;    ///< Size of an input vector
    uint_fast32_t virtual_width;     ///< Virtual width of the dataset if projected in 2D-space
    uint_fast32_t virtual_height;    ///< Virtual height of the dataset if projected in 2D-space
} NLibDatasetPrivate;

/// Private macro to access the NLibDataset's private data
#define PRIVATE_DATA(ptr) ((NLibDatasetPrivate*) (ptr->private_data))

/** \brief Loads an NLibDataset from a pair of IDX-files.
 *
 * \param image_filename        NULL-terminated string containing the path to the image file.
 * \param label_filename        NULL-terminated string containing the path to the label file.
 * \param error                 Pointer to a NULL-initialized GError, or NULL.
 * \return                      A newly allocated NLibDataset that should be freed with nlib_dataset_free() after usage.
 */
__attribute_warn_unused_result__
NLibDataset *nlib_dataset_new_from_idx_files(const char *image_filename, const char *label_filename, GError **error);

/** \brief  Writes an NLibDataset to a pair of IDX-files (i.e. MNIST-database). 
 *
 * \param data              Pointer to the NLibDataset.
 * \param image_filename    NULL-terminated string containing the path to the image file.
 * \param label_filename    NULL-terminated string containing the path to the label file.
 * \param error             Pointer to a NULL-initialized GError, or NULL.
 * \return                  true on success, false otherwise.
 */
bool nlib_dataset_write_to_idx_files(NLibDataset *self, const char *image_filename, const char *label_filename, GError **error);

/** \brief  Returns the number of elements.
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Number of elements
 */
inline uint_fast32_t nlib_dataset_get_element_number(NLibDataset *self)
{
    return PRIVATE_DATA(self)->element_number;
}

/** \brief  Returns the number of labels (output vector size).
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Number of Labels (output vector size).
 */
inline uint_fast32_t nlib_dataset_get_label_number(NLibDataset *self)
{
    return PRIVATE_DATA(self)->label_number;
}

/** \brief  Returns the size of the input vectors.
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Size of the input vectors.
 */
inline uint_fast32_t nlib_dataset_get_input_size(NLibDataset *self)
{
    return PRIVATE_DATA(self)->in_vector_size;
}

/** \brief  Returns the virtual width of the dataset's inputs if projected in 2D-space.
 *
 *  \param self     A pointer to the NLibDataset.
 *  \return         Virtual width of the dataset's input.
 */
inline uint_fast32_t nlib_dataset_get_virtual_width(NLibDataset *self)
{
    return PRIVATE_DATA(self)->virtual_width;
}

/** \brief  Returns the virtual height of the dataset's inputs if projected in 2D-space.
 *
 *  \param self     A pointer to the NLibDataset.
 *  \return         Virtual height of the dataset's input.
 */
inline uint_fast32_t nlib_dataset_get_virtual_height(NLibDataset *self)
{
    return PRIVATE_DATA(self)->virtual_height;
}

/** \brief Frees the memory taken up by an NLibDataset.
 *
 * \param self      Pointer to the NLibDataset.
 * \return void
 */
void nlib_dataset_free(NLibDataset *self);

/** \brief Creates a new and empty NLibDataset.
 *
 * \param label_number  Number of possible output labels
 * \param vwidth        Number of input values in x-direction (2D-space).
 * \param vheight       Number of input values in y-direction (2D-space).
 * \return              A newly allocated NLibDataset which should be freed with nlib_dataset_free().
 */
__attribute_warn_unused_result__
NLibDataset *nlib_dataset_new(uint_fast32_t label_number, uint_fast32_t vwidth, uint_fast32_t vheight);

/** \brief  Appends a pair of input- and desired output-vectors to the dataset.
 *
 *  \param self         Pointer to the NLibDataset.
 *  \param in           Input vector, will be copied internally.
 *  \param desired_out  Desired output vector, will be copied internally.
 *  \return void
 */
void nlib_dataset_append(NLibDataset *self, gsl_vector *in, gsl_vector *desired_out);

/** \brief Appends an array of labeled vectors to the dataset.
 *
 * \param self                  A pointer to the NLibDataset.
 * \param number_of_elements    Number of elements to append.
 * \param data                  An array of pointers to gsl_vectors. The vectors will be copied internally.
 * \param labels                An array of unsigned char-labels for the vectors.
 * \return void
 *
 */
void nlib_dataset_append_array(NLibDataset *self, uint_fast32_t number_of_elements, gsl_vector **data, uint_fast32_t *labels);

#undef PRIVATE_DATA
#ifdef __cplusplus
}
#endif 
#endif // NLIBDATASET_H_INCLUDED
