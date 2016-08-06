#include "NLibDataset.h"

/// Private macro to access the NLibDataset's private data
#define PRIVATE_DATA(ptr) ((NLibDatasetPrivate*) (ptr->private_data))

/** \brief Loads an NLibDataset from a pair of IDX-files.
 *
 * \param image_filename        NULL-terminated string containing the path to the image file.
 * \param label_filename        NULL-terminated string containing the path to the label file.
 * \param error                 Pointer to a NULL-initialized GError, or NULL.
 * \return                      A newly allocated NLibDataset that should be freed with nlib_dataset_free() after usage.
 */
NLibDataset *nlib_dataset_new_from_idx_files(const char *image_filename, const char *label_filename, GError **error)
{
    uint_fast32_t number_of_elements = 0;
    uint_fast8_t label_number = 0;
    gsl_vector **data = NULL;
    uint_fast8_t *labels = NULL;
    uint_fast32_t vwidth;
    uint_fast32_t vheight;
    uint_fast32_t *labels_big;

    //Read IDX-files
    if(!read_idx_file(image_filename, label_filename, &label_number, &number_of_elements, &data, &labels, &vwidth, &vheight))
    {
        if(error != NULL)
        {
            *error = g_error_new(1, ERR_DATASET_LOAD, "An error occured while loading the dataset from %s/%s.\n", image_filename, label_filename);
        }
        return NULL;
    }

    //Create NLibDataset
    NLibDataset *self = nlib_dataset_new(label_number, vwidth, vheight);
    if(self == NULL)
    {
        if(error != NULL)
        {
            *error = g_error_new(1, ERR_DATASET_LOAD, "An error occurred while allocating an NLibDataset.\n");
        }
        
        goto on_exit;
    }
    
    labels_big = g_new0(uint_fast32_t, number_of_elements);
    for(uint_fast32_t i = 0; i < number_of_elements; i++)
        labels_big[i] = labels[i];
    
    nlib_dataset_append_array(self, number_of_elements, data, labels_big);
    g_free(labels_big);
    
    on_exit:
        for(uint_fast32_t i = 0; i < number_of_elements; i++)
            gsl_vector_free(data[i]);
        g_free(data);
        g_free(labels);
        return self;
}

/** \brief  Writes an NLibDataset to a pair of IDX-files (i.e. MNIST-database). 
 *
 * \param data              Pointer to the NLibDataset.
 * \param image_filename    NULL-terminated string containing the path to the image file.
 * \param label_filename    NULL-terminated string containing the path to the label file.
 * \param error             Pointer to a NULL-initialized GError, or NULL.
 * \return                  true on success, false otherwise.
 */
bool nlib_dataset_write_to_idx_files(NLibDataset *self, const char *image_filename, const char *label_filename, GError **error)
{
    if(PRIVATE_DATA(self)->label_number > 255)
    {
        if(error != NULL && *error == NULL)
        {
            *error = g_error_new(1, ERR_DATASET_WRITE, "An error occurred while writing the dataset to an IDX file: IDX format is incompatible "
                                                        "with label numbers taller than 255.\n", image_filename, label_filename);
        }
        return false;
    }
    
    //Generate label array
    uint_fast8_t *labels = g_new(uint_fast8_t, nlib_dataset_get_element_number(self));
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(self); i++)
        labels[i] = gsl_blas_idamax(self->desired_output[i]);

    //Write to IDX-files
    bool success = write_idx_file(image_filename, label_filename, self->input, labels, nlib_dataset_get_element_number(self), 
                              nlib_dataset_get_virtual_width(self), nlib_dataset_get_virtual_height(self));
    if(!success && error != NULL && *error == NULL)
    {
        *error = g_error_new(1, ERR_DATASET_WRITE, "An error occurred while writing the dataset to %s/%s.\n", image_filename, label_filename);
    }

    g_free(labels);
    return success;
}

/** \brief  Returns the number of elements.
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Number of elements
 */
extern inline uint_fast32_t nlib_dataset_get_element_number(NLibDataset *self);

/** \brief  Returns the number of labels (output vector size).
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Number of Labels (output vector size).
 */
extern inline uint_fast32_t nlib_dataset_get_label_number(NLibDataset *self);

/** \brief  Returns the size of the input vectors.
 *
 *  \param self     Pointer to the NLibDataset.
 *  \return         Size of the input vectors.
 */
extern inline uint_fast32_t nlib_dataset_get_input_size(NLibDataset *self);

/** \brief  Returns the virtual width of the dataset's inputs if projected in 2D-space.
 *
 *  \param self     A pointer to the NLibDataset.
 *  \return         Virtual width of the dataset's input.
 */
extern inline uint_fast32_t nlib_dataset_get_virtual_width(NLibDataset *self);

/** \brief  Returns the virtual height of the dataset's inputs if projected in 2D-space.
 *
 *  \param self     A pointer to the NLibDataset.
 *  \return         Virtual height of the dataset's input.
 */
extern inline uint_fast32_t nlib_dataset_get_virtual_height(NLibDataset *self);

/** \brief Frees the memory taken up by an NLibDataset.
 *
 * \param self      Pointer to the NLibDataset.
 * \return void
 */
void nlib_dataset_free(NLibDataset *self)
{
    g_return_if_fail(self != NULL);

    //Free all vectors
    for(uint_fast32_t i = 0; i < nlib_dataset_get_element_number(self); i++)
    {
        gsl_vector_free(self->input[i]);
        gsl_vector_free(self->desired_output[i]);
    }

    g_free(self->input);
    g_free(self->desired_output);
    g_free(self->private_data);
    g_free(self);
}

/** \brief Creates a new and empty NLibDataset.
 *
 * \param label_number  Number of possible output labels
 * \param vwidth        Number of input values in x-direction (2D-space).
 * \param vheight       Number of input values in y-direction (2D-space).
 * \return              A newly allocated NLibDataset which should be freed with nlib_dataset_free().
 */
NLibDataset *nlib_dataset_new(uint_fast32_t label_number, uint_fast32_t vwidth, uint_fast32_t vheight)
{
    NLibDataset *self = g_new0(NLibDataset, 1);
    self->private_data = g_new0(NLibDatasetPrivate, 1);
    self->desired_output = NULL;
    self->input = NULL;
    PRIVATE_DATA(self)->element_number = 0;
    PRIVATE_DATA(self)->label_number = label_number;
    PRIVATE_DATA(self)->in_vector_size = vwidth * vheight;
    PRIVATE_DATA(self)->virtual_width = vwidth;
    PRIVATE_DATA(self)->virtual_height = vheight;

    return self;
}

/** \brief  Appends a pair of input- and desired output-vectors to the dataset.
 *
 *  \param self         Pointer to the NLibDataset.
 *  \param in           Input vector, will be copied internally.
 *  \param desired_out  Desired output vector, will be copied internally.
 *  \return void
 */
void nlib_dataset_append(NLibDataset *self, gsl_vector *in, gsl_vector *desired_out)
{
    //Reallocate dataset
    if(__builtin_add_overflow(PRIVATE_DATA(self)->element_number, 1, &PRIVATE_DATA(self)->element_number))
    {
        //TODO: throw error
    }
    self->desired_output = g_renew(gsl_vector*, self->desired_output, nlib_dataset_get_element_number(self));
    self->input = g_renew(gsl_vector*, self->input, nlib_dataset_get_element_number(self));

    //Copy vectors
    gsl_vector *new_in = gsl_vector_alloc(in->size);
    gsl_vector_memcpy(new_in, in);
    gsl_vector *new_out = gsl_vector_alloc(desired_out->size);
    gsl_vector_memcpy(new_out, desired_out);

    self->input[nlib_dataset_get_element_number(self) - 1] = new_in;
    self->desired_output[nlib_dataset_get_element_number(self) - 1] = new_out;
}

/** \brief Appends an array of labeled vectors to the dataset.
 *
 * \param self                  A pointer to the NLibDataset.
 * \param number_of_elements    Number of elements to append.
 * \param data                  An array of pointers to gsl_vectors. The vectors will be copied internally.
 * \param labels                An array of unsigned char-labels for the vectors.
 * \return void
 *
 */
void nlib_dataset_append_array(NLibDataset *self, uint_fast32_t number_of_elements, gsl_vector **data, uint_fast32_t *labels)
{
    //Reallocate dataset
    uint_fast32_t new_size;
    if(__builtin_add_overflow(PRIVATE_DATA(self)->element_number, number_of_elements, &new_size))
    {
        //TODO: throw error
        return;
    }
    self->desired_output = g_renew(gsl_vector*, self->desired_output, new_size);
    self->input = g_renew(gsl_vector*, self->input, nlib_dataset_get_element_number(self) + number_of_elements);

    for(uint_fast32_t i = 0; i < number_of_elements; i++)
    {
        //Ignore invalid elements
        if(data[i] == NULL || labels[i] >= nlib_dataset_get_label_number(self))
            continue;

        //Allocate memory for vectors
        uint_fast32_t element_num = nlib_dataset_get_element_number(self);
        self->input[element_num] = gsl_vector_calloc(nlib_dataset_get_input_size(self));
        self->desired_output[element_num] = gsl_vector_calloc(nlib_dataset_get_label_number(self));

        //Set input vector
        gsl_vector_memcpy(self->input[element_num], data[i]);

        //Set output vector
        for(uint_fast32_t j = 0; j < nlib_dataset_get_label_number(self); j++)
            gsl_vector_set(self->desired_output[element_num], j, (j == labels[i] ? 1.0 : 0.0));

        PRIVATE_DATA(self)->element_number++;
    }
}

#undef PRIVATE_DATA
