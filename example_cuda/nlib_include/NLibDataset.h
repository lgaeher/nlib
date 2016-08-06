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

/** \brief Loads an NLibDataset from a pair of IDX-files.
 *
 * \param image_filename        Path to image-file.
 * \param label_filename        Path to label-file.
 * \param error                 Pointer to a NULL-initialized GError, or NULL.
 * \return                      A newly allocated NLibDataset that should be freed with nlib_dataset_free() after usage.
 */
__attribute_warn_unused_result__
NLibDataset *nlib_dataset_new_from_idx_files(const char *image_filename, const char *label_filename, GError **error);

/** \brief  Writes an NLibDataset to a pair of IDX-files (i.e. MNIST-database). 
 *
 * \param data              Pointer to the NLibDataset.
 * \param image_filename    File path for image-file.
 * \param label_filename    File path for label-file.
 * \param error             Pointer to a NULL-initialized GError, or NULL.
 * \return                  true on success, false otherwise.
 */
bool nlib_dataset_write_to_idx_files(NLibDataset *self, const char *image_filename, const char *label_filename, GError **error);

/** \brief  Returns the number of elements.
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Number of elements
 */
unsigned int nlib_dataset_get_element_number(NLibDataset *self);

/** \brief  Returns the number of labels (output vector size).
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Number of Labels (output vector size).
 */
unsigned int nlib_dataset_get_label_number(NLibDataset *self);

/** \brief  Returns the size of the input vectors.
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Size of the input vectors.
 */
unsigned int nlib_dataset_get_input_size(NLibDataset *self);

/** \brief  Returns the virtual width of the dataset's inputs if projected in 2D-space.
 *
 *  \param self     A pointer to the NLibDataset.
 *  \return         Virtual width of the dataset's input.
 */
unsigned int nlib_dataset_get_virtual_width(NLibDataset *self);

/** \brief  Returns the virtual height of the dataset's inputs if projected in 2D-space.
 *
 *  \param self     A pointer to the NLibDataset.
 *  \return         Virtual height of the dataset's input.
 */
unsigned int nlib_dataset_get_virtual_height(NLibDataset *self);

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
NLibDataset *nlib_dataset_new(int label_number, int vwidth, int vheight);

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
 */
void nlib_dataset_append_array(NLibDataset *self, unsigned int number_of_elements, gsl_vector **data, unsigned char *labels);

#ifdef __cplusplus
}
#endif 
#endif // NLIBDATASET_H_INCLUDED
