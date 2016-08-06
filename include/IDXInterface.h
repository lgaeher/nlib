/**
 *  \brief  Provides an interface to read and write from IDX-files (i.e. MNIST-database).
 *  \file   IDXInterface.h
 *  \author Lennard Gaeher
 *  \date   29/03/2016
 *
 *  Grayscale images can be processed as vectors. Each image has a label in range [0, 255].
 *  Currently, unsigned byte matrices are supported for image files and single unsigned bytes are supported for label files.
 */
    
#ifndef IDX_INTERFACE_H_INCLUDED
#define IDX_INTERFACE_H_INCLUDED

#include <glib.h>
#include <gsl/gsl_vector.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif 

#define IDX_LABEL_MAGIC 0x00000801        ///< Magic number for IDX-label-files (unsigned byte-vector)
#define IDX_IMAGE_MAGIC 0x00000803        ///< Magic number for IDX-image-files (unsigned byte-matrix)


/** \brief Writes an array of gsl_vectors with an array of labels to a pair of IDX-files (i.e. MNIST database).
 *
 * \param image_filename    A null-terminated string describing the path to the image file.
 * \param label_filename    A null-terminated string describing the path to the label file.
 * \param data              An array of gsl_vectors that contain the images.
 * \param labels            An array of uint_fast8_t that serve as labels for the images.
 * \param number            Number of elements to write.
 * \param vwidth            Virtual width of each image.
 * \param vheight           Virtual height of each image.
 * \return                  true on success, false otherwise.
 */
bool write_idx_file(const char *image_filename, const char *label_filename, gsl_vector **data, uint_fast8_t *labels, uint_fast32_t number, 
                    uint_fast32_t vwidth, uint_fast32_t vheight);

/** \brief Reads images and labels from a pair of files (i.e. MNIST database).
 *
 * \param image_filename    Image file path.
 * \param label_filename    Label file path.
 * \param label_number      Pointer to an uint_fast8_t which the number of labels will be written to.
 * \param number            Pointer to an uint_fast32_t which the total number of elements will be written to.
 * \param data              Pointer to an array containing pointers to gsl_vectors which will contain the image data. The array and the gsl_vectors will automatically get allocated.
 * \param labels            Pointer to an array containing the labels as uint_fast8_t. The array will get automatically allocated. 
 * \param vwidth            Pointer to an uint_fast32_t which the width of each image will be written to.
 * \param vheight           Pointer to an uint_fast32_t which the height of each image will be written to.
 * \return                  true on success, otherwise false.
 *
 */
bool read_idx_file(const char *image_filename, const char *label_filename, uint_fast8_t *label_number, uint_fast32_t *number, gsl_vector ***data, uint_fast8_t **labels, 
                   uint_fast32_t *vwidth, uint_fast32_t *vheight);

#ifdef __cplusplus
}
#endif 
#endif // IDX_INTERFACE_H_INCLUDED
