#include "Util.h"

/** \brief  Writes a formated string (like sprintf) to a char pointer, but automatically allocates enough memory to hold the string.
 *
 * \param str       Pointer to the char pointer. The allocated memory has to be freed with g_free().
 * \param format    Format string.
 * \param ...       Format argument list.
 * \return          Number of bytes written.
 */
size_t sprintf_alloc(char **str, const char *format, ...)
{
    //Fetch argument list
    va_list args;
    va_start(args, format);
    //Write formatted string
    size_t num_bytes = g_vasprintf(str, format, args);
    va_end(args);
    return num_bytes;
}

/** \brief  Shuffles an array.
 *
 * \param array1    Pointer to an array to get shuffled.
 * \param n         The number of elements of both arrays.
 * \param size      The size of each element in bytes.
 * \return void
 */
void shuffle_array(void *array, size_t n, size_t size)
{
    char temp[size];        //temporary buffer
    char *arr = (char*) array;    //char-pointer to array
    size_t stride = size * sizeof(char);    //Stride between two consecutive elements

    if(n > 1)
    {
        //Shuffle all elements
        for(size_t i = 0; i < n - 1; i++)
        {
            size_t random = rand();               //generate random number
            size_t j = i + random / (RAND_MAX / (n - i) + 1);   //calculate second index 

            //swap elements j and i of array 1
            //copy element j to temp
            memcpy(temp, arr + j * stride, size);
            //overwrite element j with element i
            memcpy(arr + j * stride, arr + i * stride, size);
            //overwrite element i with temp
            memcpy(arr + i * stride, temp, size);
        }
    }
}
