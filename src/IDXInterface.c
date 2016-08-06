#include "IDXInterface.h"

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
                    uint_fast32_t vwidth, uint_fast32_t vheight)
{
    bool ret_val = false;
    uint_fast32_t row_count;
    uint_fast32_t col_count;
    uint_fast32_t image_element_count;
    uint_fast32_t label_element_count;
    uint_fast8_t buff_temp;
    
    FILE *label_file = fopen(label_filename, "wb");
    if(!label_file)
        return false;

    FILE *image_file = fopen(image_filename, "wb");
    if(!image_file)
    {
        fclose(label_file);
        return false;
    }

    uint32_t tmp;

    //Write magic number for unsigned char labels
    tmp = GUINT32_TO_BE(IDX_LABEL_MAGIC);
    if(!fwrite(&tmp, 1, 4, label_file))
        goto on_exit;

    //Write magic number for unsigned char matrix
    tmp = GUINT32_TO_BE(IDX_IMAGE_MAGIC);
    if(!fwrite(&tmp, 1, 4, image_file))
        goto on_exit;

    row_count = GUINT32_TO_BE((guint32)vheight);
    col_count = GUINT32_TO_BE((guint32)vwidth);
    image_element_count = GUINT32_TO_BE((guint32)number);
    label_element_count = GUINT32_TO_BE((guint32)number);

    //Write number of images/labels
    if(!fwrite(&image_element_count, 1, 4, image_file))
        goto on_exit;

    if(!fwrite(&label_element_count, 1, 4, label_file))
        goto on_exit;

    //Write number of rows for images
    if(!fwrite(&row_count, 1, 4, image_file))
        goto on_exit;

    //Write number of columns for images
    if(!fwrite(&col_count, 1, 4, image_file))
        goto on_exit;

    //Write image data and labels
    for(uint_fast32_t i = 0; i < number; i++)
    {
        //Convert values in range [0, 1] to values in range [0, 255]
        for(uint_fast32_t j = 0; j < data[i]->size; j++)
        {
            double val = gsl_vector_get(data[i], j);
            if(val <= 1 && val >= 0)
                buff_temp = (uint_fast8_t) gsl_vector_get(data[i], j) * 255;
            else buff_temp = 0;

            if(!fwrite(&buff_temp, 1, 1, image_file))
                goto on_exit;
        }

        if(!fwrite(&labels[i], 1, 1, label_file))
            goto on_exit;
    }
    ret_val = true;
    
    on_exit:
        fclose(label_file);
        fclose(image_file);
        return ret_val;
}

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
                   uint_fast32_t *vwidth, uint_fast32_t *vheight)
{
    bool ret_val = false;
    uint_fast32_t row_count = 0;
    uint_fast32_t col_count = 0;
    uint_fast32_t image_element_count = 0;
    uint_fast32_t label_element_count = 0;
    bool labels_used[256] = {false};
    uint_fast8_t *buff_temp;
    
    FILE *label_file = fopen(label_filename, "rb");
    if(!label_file)
        return false;

    FILE *image_file = fopen(image_filename, "rb");
    if(!image_file)
    {
        fclose(label_file);
        return false;
    }

    uint32_t tmp;

    //Check magic number for label
    if(!fread(&tmp, 1, 4, label_file))
        goto on_exit;

    if(GUINT32_FROM_BE(tmp) != IDX_LABEL_MAGIC)
        goto on_exit;

    //Check magic number for matrix
    if(!fread(&tmp, 1, 4, image_file))
        goto on_exit;

    if(GUINT32_FROM_BE(tmp) != IDX_IMAGE_MAGIC)
        goto on_exit;

    //Assert that the number of images and labels matches
    if(!fread(&tmp, 1, 4, image_file))
        goto on_exit;
    image_element_count = GUINT32_FROM_BE(tmp);

    if(!fread(&tmp, 1, 4, label_file))
        goto on_exit;
    label_element_count = GUINT32_FROM_BE(tmp);

    if(image_element_count != label_element_count)
        goto on_exit;

    //Read image size
    if(!fread(&tmp, 1, 4, image_file))
        goto on_exit;
    row_count = GUINT32_FROM_BE(tmp);

    if(!fread(&tmp, 1, 4, image_file))
        goto on_exit;
    col_count = GUINT32_FROM_BE(tmp);

    *vwidth = col_count;
    *vheight = row_count; 
    *number = image_element_count;
    *data = g_new0(gsl_vector*, image_element_count);
    *labels = g_new0(uint_fast8_t, image_element_count);

    //Read image data and labels
    buff_temp = g_new(uint_fast8_t, row_count * col_count);
    for(uint_fast32_t i = 0; i < image_element_count; i++)
    {
        uint_fast32_t size;
        if(__builtin_mul_overflow(*vwidth, *vheight, &size))
        {
            for(uint_fast32_t j = 0; j < i; j++)
                 gsl_vector_free((*data)[j]);
            g_free(*data);
            g_free(*labels);
            g_free(buff_temp);
            goto on_exit;
        }

        if(!fread(buff_temp, size, 1, image_file))
        {
            for(uint_fast32_t j = 0; j < i; j++)
                 gsl_vector_free((*data)[j]);
            g_free(*data);
            g_free(*labels);
            g_free(buff_temp);
            goto on_exit;
        }
        
        (*data)[i] = gsl_vector_calloc(size);
        for(uint_fast32_t j = 0; j < size; j++)
            gsl_vector_set((*data)[i], j, buff_temp[j] / 255.0);

        if(!fread(&(*labels)[i], 1, 1, label_file))
        {
            for(uint_fast32_t j = 0; j <= i; j++)
                 gsl_vector_free((*data)[j]);
            g_free(*data);
            g_free(*labels);
            g_free(buff_temp);
            goto on_exit;
        }

        labels_used[(*labels)[i]] = true;
    }

    for(uint_fast8_t i = 0; i < 255; i++)
    {
        if(labels_used[i])
            *label_number = i + 1;
    }
    ret_val = true;
    g_free(buff_temp);
    
    on_exit: 
        fclose(label_file);
        fclose(image_file);
        return ret_val;
}
