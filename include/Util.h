/**
 *  \brief  Provides several different non-related utility functions.
 *  \file   Util.h
 *  \author Lennard Gaeher
 *  \date   10/04/2016
 *
 */

#ifndef UTIL_H_INCLUDED
#define UTIL_H_INCLUDED

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <glib/gprintf.h>
#include <gsl/gsl_vector.h>
#include <stdarg.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif 

/** \brief  Writes a formated string (like sprintf) to a char pointer, but automatically allocates enough memory to hold the string.
 *
 * \param str       Pointer to the char pointer. The allocated memory has to be freed with g_free().
 * \param format    Format string.
 * \param ...       Format argument list.
 * \return          Number of bytes written.
 */
size_t sprintf_alloc(char **str, const char *format, ...);

/** \brief  Shuffles an array.
 *
 * \param array1    Pointer to an array to get shuffled.
 * \param n         The number of elements of both arrays.
 * \param size      The size of each element in bytes.
 * \return void
 */
void shuffle_array(void *array, size_t n, size_t size);

#ifdef __cplusplus
}
#endif 
#endif // UTIL_H_INCLUDED
